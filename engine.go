package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	pi "github.com/dev-resolute/resolute-agent-core-go"
	llm "github.com/dev-resolute/resolute-llm-go"
)

// Engine timing defaults; Config overrides them. The delta-flush defaults
// are the measured pick for "few records, low latency" on the SQLite store
// (architecture.md §12).
const (
	defaultClaimInterval      = 250 * time.Millisecond
	defaultLeaseDuration      = 30 * time.Second
	defaultDeltaFlushBytes    = 1024
	defaultDeltaFlushInterval = 200 * time.Millisecond
)

// errLeaseLost cancels a run whose heartbeat discovered another attempt owns
// the submission.
var errLeaseLost = errors.New("lease lost to another attempt")

// errDeadlineHalted stops a run whose durability timeout passed mid-flight
// (cooperative halt at a turn boundary).
var errDeadlineHalted = errors.New("durability timeout reached mid-run")

// errOperatorCancelled interrupts an active attempt after Runtime.Cancel.
var errOperatorCancelled = errors.New("operator cancellation requested")

const operatorCancelMessage = "cancelled by operator"

// errParentCancelled cancels a run whose parent settled terminally — the
// orphan cascade (HARNESS-15) interrupts the orphaned child's attempt.
var errParentCancelled = errors.New("parent settled; orphaned run cancelled")

// errWaitExpired cancels a run whose parent's bounded wait lapsed — the
// wait-expiry scan (HARNESS-15) interrupts the running child.
var errWaitExpired = errors.New("parent wait expired; run cancelled")

// danglingToolCallMessage is the harness-owned synthesized tool_outcome
// content for a tool call recovered with no result: the process crashed
// between the durable assistant_tool_call record and its tool_outcome, so
// the outcome is genuinely unknown. Byte-exact (HARNESS-14; harness half of
// upstream #6285) — this string is not an upstream port.
const danglingToolCallMessage = "Tool call was interrupted before a result was recorded (the run was recovered). Re-issue the tool call if it is still needed."

// waitExpiredMessage is the harness-owned error tool_outcome content for a
// spawned task call whose parent's bounded wait lapsed before the child
// settled (HARNESS-15 wait expiry).
const waitExpiredMessage = "task wait expired"

// overflowCompactRetries bounds the in-attempt overflow ladder: each
// overflow triggers one compact-and-retry, at most this many times.
const overflowCompactRetries = 2

// transientRunError marks a model error worth a budgeted backoff retry (a
// fresh attempt) instead of terminal failure. code, when set, is what an
// exhausted attempt budget settles as if this was the last attempt's error.
type transientRunError struct {
	err  error
	code SettledErrorCode
}

func (e *transientRunError) Error() string { return "transient model error: " + e.err.Error() }
func (e *transientRunError) Unwrap() error { return e.err }

// modelRefusedError marks a model error whose cause is known and that no
// retry can fix; it settles at once with code.
type modelRefusedError struct {
	err  error
	code SettledErrorCode
}

func (e *modelRefusedError) Error() string { return e.err.Error() }
func (e *modelRefusedError) Unwrap() error { return e.err }

type budgetError struct {
	code     SettledErrorCode
	metadata BudgetMetadata
}

func (e *budgetError) Error() string {
	if e.metadata.Observed == nil {
		return fmt.Sprintf("%s: trustworthy token usage is unavailable", e.code)
	}
	return fmt.Sprintf("%s: %s limit %d, observed %d",
		e.code, e.metadata.Field, e.metadata.Limit, *e.metadata.Observed)
}

func (e *budgetError) payload() SettledPayload {
	metadata := e.metadata
	return SettledPayload{Status: SettledFailed, Error: e.Error(), ErrorCode: e.code, Metadata: &metadata}
}

func newBudgetError(code SettledErrorCode, field string, limit int, observed int) *budgetError {
	return &budgetError{code: code, metadata: BudgetMetadata{Field: field, Limit: limit, Observed: &observed}}
}

func unavailableTokensError(limit int) *budgetError {
	return &budgetError{
		code:     SettledErrBudgetUnavailableTokens,
		metadata: BudgetMetadata{Field: "maxTokens", Limit: limit},
	}
}

// coordinator runs the claim loop: it reconciles interrupted work, leases
// runnable submissions, and drives their sessions. One per Runtime process
// (v1; multi-node is a store adapter concern, ADR-0010).
type coordinator struct {
	rt      *Runtime
	ownerID string

	mu     sync.Mutex
	active map[string]bool // session keys with a run in flight in this process

	// runs maps a live attempt's submission ID to its run-context cancel,
	// so the orphan cascade can interrupt a running child of this process
	// (v1 single-process; multi-node fencing is deferred, ADR-0010).
	runsMu sync.Mutex
	runs   map[string]context.CancelCauseFunc

	// outcomeMu serializes the check-then-append of a spawned call's
	// tool_outcome between the settlement wake and wait expiry, so one call
	// never gets two outcomes. In-process only: multi-node fencing is
	// deferred (ADR-0010).
	outcomeMu sync.Mutex

	// unfinished holds settlements this process reserved but could not
	// complete, keyed by submission ID and guarded by mu. The loop retries
	// them with the run's real outcome; a restart would settle them
	// indeterminate instead.
	unfinished map[string]reservedSettlement
}

type reservedSettlement struct {
	sub     Submission
	payload SettledPayload
}

func operatorCancelPayload() SettledPayload {
	return SettledPayload{Status: SettledFailed, Error: operatorCancelMessage, ErrorCode: SettledErrCancelledByOperator}
}

func cancelRequestedPayload(reason string) SettledPayload {
	if reason == operatorCancelMessage {
		return operatorCancelPayload()
	}
	if reason == "parent wait expired" {
		return SettledPayload{Status: SettledFailed, Error: "cancelled: parent wait expired", ErrorCode: SettledErrCancelled}
	}
	return SettledPayload{Status: SettledFailed, Error: "cancelled: parent settled", ErrorCode: SettledErrCancelled}
}

func newCoordinator(rt *Runtime) *coordinator {
	return &coordinator{
		rt:      rt,
		ownerID: newULID(),
		active:  make(map[string]bool),
		runs:    make(map[string]context.CancelCauseFunc),

		unfinished: make(map[string]reservedSettlement),
	}
}

// loop reconciles once at startup, then claims and reclaims until ctx is
// cancelled. It wakes on admission nudges and on a steady tick.
func (c *coordinator) loop(ctx context.Context) {
	c.reconcile(ctx)
	// One startup pass at reconcile cadence: a wait that lapsed while the
	// process was down must cancel its still-queued children before the
	// first claimRunnable can pick them up. Inside the loop the scans are
	// gated to ticker iterations (see below).
	c.expireWaits(ctx)
	ticker := time.NewTicker(c.rt.claimInterval)
	defer ticker.Stop()
	for {
		c.reclaimExpired(ctx)
		c.claimRunnable(ctx)
		select {
		case <-ctx.Done():
			return
		case <-c.rt.wake:
		case <-ticker.C:
			c.retrySettlements(ctx)
			// The wait scans are O(waiting-parents × log-size) per run, so
			// they fire on ticker cadence only — on every nudge they would
			// serialize against run goroutines on single-connection stores
			// (sqlite SetMaxOpenConns(1)). reclaimExpired stays on nudges:
			// its queries are O(1).
			c.expireWaits(ctx)
		}
	}
}

// reconcile hands interrupted work to fresh attempts at startup: submissions
// stuck terminalizing are finalized (their outcome record either exists or
// is durably unknowable), and expired running leases are reclaimed by the
// regular loop.
func (c *coordinator) reconcile(ctx context.Context) {
	stuck, err := c.rt.store.ListByStatus(ctx, StatusTerminalizing)
	if err != nil {
		if ctx.Err() == nil {
			c.rt.logger.Error("reconcile: list terminalizing", "error", err)
		}
		return
	}
	for _, sub := range stuck {
		if err := c.finalizeInterrupted(ctx, sub); err != nil {
			c.rt.logger.Error("reconcile terminalizing submission", "submission", sub.ID, "error", err)
		}
	}

	// Out-of-band cancellation (operator, orphan cascade, wait expiry)
	// settles queued/waiting rows before their canonical append. Repair a crash or store failure in that window
	// during startup, without requiring another Cancel call.
	settled, err := c.rt.store.ListByStatus(ctx, StatusSettled)
	if err != nil {
		if ctx.Err() == nil {
			c.rt.logger.Error("reconcile: list settled", "error", err)
		}
		return
	}
	for _, sub := range settled {
		if !hasDurableCancellationReason(sub) {
			continue
		}
		if err := c.settleCancelledSubmission(ctx, sub, cancelRequestedPayload(sub.LastError)); err != nil {
			c.rt.logger.Error("reconcile cancelled settled submission", "submission", sub.ID, "error", err)
		}
	}
}

// finalizeInterrupted completes settlement for a submission that crashed
// between the two phases. If the terminal record landed before the crash it
// is honored; otherwise the outcome is unknowable and the submission settles
// failed with the indeterminate code.
func (c *coordinator) finalizeInterrupted(ctx context.Context, sub Submission) error {
	if err := c.reconcileSubmissionTurns(ctx, sub); err != nil {
		return err
	}
	err := c.completeSettlement(ctx, sub, SettledPayload{
		Status:    SettledFailed,
		Error:     "process crashed during settlement; run outcome unknown",
		ErrorCode: SettledErrIndeterminate,
	})
	if err != nil {
		return err
	}
	c.rt.notifySettled()
	return nil
}

// reclaimExpired releases running submissions whose lease expired — a
// crashed or wedged owner — so the normal claim path re-attempts them. A
// flagged (CancelRequested) row is instead settled cancelled: the dead
// owner's run cancel never landed, and re-queueing the row would defeat
// the cancel.
func (c *coordinator) reclaimExpired(ctx context.Context) {
	expired, err := c.rt.store.ListExpiredLeases(ctx, time.Now())
	if err != nil {
		if ctx.Err() == nil {
			c.rt.logger.Error("list expired leases", "error", err)
		}
		return
	}
	for _, sub := range expired {
		key := sub.SessionKey.String()
		c.mu.Lock()
		ownLive := c.active[key]
		c.mu.Unlock()
		if ownLive {
			// Our own run holds the session; its heartbeat owns the lease
			// question.
			continue
		}
		err := c.rt.store.ReleaseSubmission(ctx, SubmissionRelease{SubmissionID: sub.ID, AttemptID: sub.AttemptID})
		if err != nil && !errors.Is(err, ErrClaimLost) {
			c.rt.logger.Error("release expired lease", "submission", sub.ID, "error", err)
			continue
		}
		if err == nil {
			if sub.CancelRequested {
				// Flagged for cancel but the owner's run cancel never landed.
				// Release moved the row to queued; cancel settles it outright.
				// Preserve the durable first-cancel reason across this transition.
				reason := sub.LastError
				if reason == "" {
					reason = "parent settled"
				}
				if _, cerr := c.rt.store.CancelSubmission(ctx, sub.ID, reason); cerr != nil {
					// The row stays queued and flagged; the claim path
					// (runSubmission) settles it instead.
					c.rt.logger.Error("cancel reclaimed flagged submission", "submission", sub.ID, "error", cerr)
					continue
				}
				if err := c.settleCancelledSubmission(ctx, sub, cancelRequestedPayload(reason)); err != nil {
					c.rt.logger.Error("settle cancelled reclaimed submission", "submission", sub.ID, "error", err)
				}
				continue
			}
			c.rt.logger.Info("reclaimed expired lease", "submission", sub.ID, "deadOwner", sub.OwnerID)
		}
	}
}

// expireWaits is the wait scan (HARNESS-15), gated to ticker iterations in
// the claim loop — never to nudges — because its per-parent log reads are
// O(waiting-parents × log-size). Two passes over parked parents:
//
//   - Expiry: a waiting submission whose WaitUntil lapsed can no longer pay
//     off — its live children are cancelled, an error tool_outcome lands
//     per outstanding spawned call, and it is requeued so the re-drive sees
//     the failure.
//   - Backstop: a waiting submission whose children ALL settled but which
//     still lacks an outcome for a spawned call lost its wake to a crash
//     window — the wake is re-run (wakeParent is idempotent; it no-ops
//     when the outcome exists).
func (c *coordinator) expireWaits(ctx context.Context) {
	expired, err := c.rt.store.ListExpiredWaits(ctx, time.Now())
	if err != nil {
		if ctx.Err() == nil {
			c.rt.logger.Error("list expired waits", "error", err)
		}
		return
	}
	for _, sub := range expired {
		if err := c.expireWait(ctx, sub); err != nil {
			c.rt.logger.Error("expire wait", "submission", sub.ID, "error", err)
		}
	}

	waiting, err := c.rt.store.ListByStatus(ctx, StatusWaiting)
	if err != nil {
		if ctx.Err() == nil {
			c.rt.logger.Error("list waiting submissions", "error", err)
		}
		return
	}
	for _, sub := range waiting {
		if err := c.backstopWake(ctx, sub); err != nil {
			c.rt.logger.Error("backstop wake", "submission", sub.ID, "error", err)
		}
	}
}

// expireWait ends one lapsed wait: the children still in flight are
// cancelled, each spawned call still lacking an outcome gets the
// wait-expired error outcome, and the parent is requeued so its re-drive
// sees the failure as the call's result. A running child is flagged via
// CancelSubmission AND its in-process run context cancelled (same
// mechanics as the orphan cascade) — the flag alone would let the
// in-flight run finish to completion.
func (c *coordinator) expireWait(ctx context.Context, sub Submission) error {
	children, err := c.rt.store.ListChildSubmissions(ctx, sub.ID)
	if err != nil {
		return fmt.Errorf("list children for wait expiry: %w", err)
	}
	// Queued and waiting children: CancelSubmission settles the row outright,
	// so no attempt will land their settled record.
	var settledOutOfBand []Submission
	for _, ch := range children {
		if ch.Status == StatusSettled {
			continue
		}
		wasRunning, err := c.rt.store.CancelSubmission(ctx, ch.ID, "parent wait expired")
		if err != nil && !errors.Is(err, ErrClaimLost) {
			return fmt.Errorf("cancel child %s for wait expiry: %w", ch.ID, err)
		}
		if err != nil {
			continue
		}
		if wasRunning {
			c.cancelLiveRun(ch.ID, errWaitExpired)
			continue
		}
		settledOutOfBand = append(settledOutOfBand, ch)
	}

	if err := c.appendWaitExpiredOutcomes(ctx, sub); err != nil {
		return err
	}
	// After the wait-expired outcomes, so the wake inside each settlement
	// finds its call answered and the parent is told the wait expired.
	for _, ch := range settledOutOfBand {
		if err := c.settleCancelledSubmission(ctx, ch, cancelRequestedPayload("parent wait expired")); err != nil {
			c.rt.logger.Error("settle child cancelled by wait expiry", "child", ch.ID, "error", err)
		}
	}

	if err := c.rt.store.ResumeSubmission(ctx, sub.ID); err != nil {
		if errors.Is(err, ErrClaimLost) {
			return nil // a wake already requeued it
		}
		return fmt.Errorf("requeue expired parent %s: %w", sub.ID, err)
	}
	// Nudge the claim loop without blocking (same as the wake).
	select {
	case c.rt.wake <- struct{}{}:
	default:
	}
	return nil
}

// appendWaitExpiredOutcomes answers every spawned call of sub that has no
// tool_outcome yet with the wait-expired error.
func (c *coordinator) appendWaitExpiredOutcomes(ctx context.Context, sub Submission) error {
	c.outcomeMu.Lock()
	defer c.outcomeMu.Unlock()
	pending, err := c.pendingSpawnedCalls(ctx, sub)
	if err != nil {
		return err
	}
	if len(pending) == 0 {
		return nil
	}
	outcomes := make([]Record, 0, len(pending))
	for _, callID := range pending {
		outcomes = append(outcomes, Record{
			RecordEnvelope: RecordEnvelope{
				ID:             newULID(),
				Kind:           KindToolOutcome,
				ConversationID: sub.ConversationID,
				Session:        sub.SessionKey.Session,
				SubmissionID:   sub.ID,
				Time:           time.Now(),
			},
			Payload: mustPayload(&ToolOutcomePayload{
				CallID:   callID,
				ToolName: "task",
				IsError:  true,
				Content:  waitExpiredMessage,
			}),
		})
	}
	if err := c.rt.store.AppendRecords(ctx, sub.ConversationID, outcomes); err != nil {
		return fmt.Errorf("append wait-expiry outcomes: %w", err)
	}
	c.rt.notifyAppend()
	return nil
}

// backstopWake re-runs the settlement wake for a waiting submission whose
// children all settled — covering two lost-wake windows: the outcome for a
// spawned call never landed (crash mid-wake), or the outcome landed but the
// parent's ResumeSubmission was lost (the wake's requeue CAS repairs it).
// wakeParent is idempotent — an existing outcome wins, a duplicate requeue
// loses its CAS — so a submission whose wake fully landed costs only the
// reads.
func (c *coordinator) backstopWake(ctx context.Context, sub Submission) error {
	children, err := c.rt.store.ListChildSubmissions(ctx, sub.ID)
	if err != nil {
		return fmt.Errorf("list children for wake backstop: %w", err)
	}
	if len(children) == 0 {
		return nil
	}
	for _, ch := range children {
		if ch.Status != StatusSettled {
			return nil // still in flight — the wake fires at settlement
		}
	}
	pending, err := c.pendingSpawnedCalls(ctx, sub)
	if err != nil {
		return err
	}
	for _, ch := range children {
		// Wake unconditionally once all children are settled — the
		// ResumeSubmission CAS is what repairs a lost requeue even when the
		// outcome already landed. The payload (and its log read) is only
		// needed while the outcome work for this call is still pending.
		var payload SettledPayload
		if slices.Contains(pending, ch.ParentCallID) {
			var err error
			payload, err = c.settledPayload(ctx, ch)
			if err != nil {
				return err
			}
		}
		if err := c.wakeParent(ctx, ch, payload); err != nil {
			return fmt.Errorf("backstop wake for child %s: %w", ch.ID, err)
		}
	}
	return nil
}

// pendingSpawnedCalls returns, in spawn-record order, the call IDs of the
// conversation's task_spawned records that have no tool_outcome yet.
func (c *coordinator) pendingSpawnedCalls(ctx context.Context, sub Submission) ([]string, error) {
	recs, err := c.rt.store.ReadRecords(ctx, sub.ConversationID, "")
	if err != nil {
		return nil, fmt.Errorf("read records for wait scan: %w", err)
	}
	answered := make(map[string]bool)
	for _, rec := range recs {
		if rec.Kind != KindToolOutcome {
			continue
		}
		var p ToolOutcomePayload
		if err := rec.DecodePayload(&p); err != nil {
			return nil, fmt.Errorf("decode tool_outcome for wait scan: %w", err)
		}
		answered[p.CallID] = true
	}
	var pending []string
	seen := make(map[string]bool)
	for _, rec := range recs {
		if rec.Kind != KindTaskSpawned {
			continue
		}
		var sp TaskSpawnedPayload
		if err := rec.DecodePayload(&sp); err != nil {
			return nil, fmt.Errorf("decode task_spawned for wait scan: %w", err)
		}
		if answered[sp.CallID] || seen[sp.CallID] {
			continue
		}
		seen[sp.CallID] = true
		pending = append(pending, sp.CallID)
	}
	return pending, nil
}

// settledPayload reads back the submission_settled record of an
// already-settled submission — the payload a backstop wake replays.
func (c *coordinator) settledPayload(ctx context.Context, sub Submission) (SettledPayload, error) {
	recs, err := c.rt.store.ReadRecords(ctx, sub.ConversationID, "")
	if err != nil {
		return SettledPayload{}, fmt.Errorf("read records for settled payload: %w", err)
	}
	for _, rec := range recs {
		if rec.Kind != KindSubmissionSettled || rec.SubmissionID != sub.ID {
			continue
		}
		var p SettledPayload
		if err := rec.DecodePayload(&p); err != nil {
			return SettledPayload{}, fmt.Errorf("decode settled record: %w", err)
		}
		return p, nil
	}
	return SettledPayload{}, fmt.Errorf("settled submission %s has no settled record", sub.ID)
}

// claimRunnable claims every runnable submission whose session is not
// already active in this process and starts a run goroutine per claim.
func (c *coordinator) claimRunnable(ctx context.Context) {
	subs, err := c.rt.store.ListRunnable(ctx)
	if err != nil {
		if ctx.Err() == nil {
			c.rt.logger.Error("list runnable submissions", "error", err)
		}
		return
	}
	for _, sub := range subs {
		key := sub.SessionKey.String()
		c.mu.Lock()
		if c.active[key] {
			c.mu.Unlock()
			continue
		}
		c.active[key] = true
		c.mu.Unlock()

		claimed, err := c.rt.store.ClaimSubmission(ctx, SubmissionClaim{
			SubmissionID:   sub.ID,
			AttemptID:      newULID(),
			OwnerID:        c.ownerID,
			LeaseExpiresAt: time.Now().Add(c.rt.leaseDuration),
		})
		if err != nil {
			c.release(key)
			if ctx.Err() == nil && !errors.Is(err, ErrClaimLost) {
				c.rt.logger.Error("claim submission", "submission", sub.ID, "error", err)
			}
			continue
		}

		c.rt.observe(SubmissionClaimedEvent{
			Correlation:  claimed.correlation(),
			OwnerID:      c.ownerID,
			AttemptCount: claimed.AttemptCount,
		})

		// The attempt marker lands before any work so reconciliation can
		// distinguish "started then died" from "never started".
		if err := c.rt.store.StartAttempt(ctx, Attempt{
			ID:           claimed.AttemptID,
			SubmissionID: claimed.ID,
			OwnerID:      c.ownerID,
			StartedAt:    time.Now(),
		}); err != nil {
			c.release(key)
			if ctx.Err() == nil {
				c.rt.logger.Error("start attempt", "submission", claimed.ID, "error", err)
			}
			continue
		}
		c.rt.observe(AttemptStartedEvent{Correlation: claimed.correlation()})

		c.rt.running.Add(1)
		go func() {
			defer c.rt.running.Done()
			defer c.release(key)
			c.runSubmission(ctx, claimed)
		}()
	}
}

func (c *coordinator) release(sessionKey string) {
	c.mu.Lock()
	delete(c.active, sessionKey)
	c.mu.Unlock()
}

// runSubmission drives one claimed submission through one attempt:
// budgets, heartbeat, agent run, settlement or release.
func (c *coordinator) runSubmission(ctx context.Context, sub Submission) {
	logger := c.rt.logger.With("submission", sub.ID, "session", sub.SessionKey.String(), "attempt", sub.AttemptID)
	runCtx, cancelRun := context.WithCancelCause(ctx)
	defer cancelRun(nil)
	settleEarlyFailure := func(err error) {
		payload := SettledPayload{Status: SettledFailed, Error: err.Error(), ErrorCode: SettledErrRunFailed}
		var budgetErr *budgetError
		if errors.As(err, &budgetErr) || errors.As(context.Cause(runCtx), &budgetErr) {
			payload = budgetErr.payload()
		}
		c.settleAndNotify(ctx, sub, payload, logger)
	}

	var executionDeadline time.Time
	var executionStarted time.Time
	if maxSeconds := sub.ExecutionBudget.MaxDurationSeconds; maxSeconds != nil {
		attempts, err := c.rt.store.ListAttempts(ctx, sub.ID)
		if err != nil {
			settleEarlyFailure(fmt.Errorf("list attempts for execution duration: %w", err))
			return
		}
		if len(attempts) > 0 {
			executionStarted = attempts[0].StartedAt
			for _, attempt := range attempts[1:] {
				if attempt.StartedAt.Before(executionStarted) {
					executionStarted = attempt.StartedAt
				}
			}
		} else {
			executionStarted = time.Now()
		}
		executionDeadline = executionStarted.Add(time.Duration(*maxSeconds) * time.Second)
		timer := time.AfterFunc(time.Until(executionDeadline), func() {
			observed := int(time.Since(executionStarted) / time.Second)
			cancelRun(newBudgetError(SettledErrBudgetDuration, "maxDurationSeconds", *maxSeconds, observed))
		})
		defer timer.Stop()
	}

	if err := c.reconcileSubmissionTurns(runCtx, sub); err != nil {
		settleEarlyFailure(err)
		return
	}

	// A row claimed with CancelRequested was flagged but its run cancel never
	// landed. Honor the durable first-cancel reason and never drive the attempt.
	if sub.CancelRequested {
		c.settleAndNotify(ctx, sub, cancelRequestedPayload(sub.LastError), logger)
		return
	}

	// Admission checks the agent name, but the row outlives the deployment
	// that admitted it: the agent may have been removed or renamed since.
	def, ok := c.rt.agents[sub.SessionKey.Agent]
	if !ok {
		settleEarlyFailure(fmt.Errorf("%w: %q", ErrUnknownAgent, sub.SessionKey.Agent))
		return
	}
	cfg, err := def.Initialize(runCtx, sub.SessionKey.Instance, c.rt.env)
	if err == nil {
		err = cfg.validate()
	}
	if err != nil {
		settleEarlyFailure(err)
		return
	}

	// Durability budgets are evaluated from durable state on every attempt,
	// so a crash-restart loop exhausts them instead of retrying forever.
	maxAttempts := cfg.MaxAttempts
	if maxAttempts <= 0 {
		maxAttempts = DefaultMaxAttempts
	}
	timeout := cfg.SubmissionTimeout
	if timeout <= 0 {
		timeout = DefaultSubmissionTimeout
	}
	if sub.AttemptCount > maxAttempts {
		budgetErr := fmt.Sprintf("attempt budget exhausted: attempt %d exceeds max %d", sub.AttemptCount, maxAttempts)
		if sub.LastError != "" {
			budgetErr += "; last error: " + sub.LastError
		}
		code := SettledErrAttemptBudget
		if sub.LastErrorCode != "" {
			code = sub.LastErrorCode
		}
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status:    SettledFailed,
			Error:     budgetErr,
			ErrorCode: code,
		}, logger)
		return
	}
	deadline := sub.CreatedAt.Add(timeout)
	if time.Now().After(deadline) {
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status:    SettledFailed,
			Error:     fmt.Sprintf("durability timeout exceeded: admitted %s ago (budget %s)", time.Since(sub.CreatedAt).Round(time.Second), timeout),
			ErrorCode: SettledErrTimeout,
		}, logger)
		return
	}

	if !executionDeadline.IsZero() && !time.Now().Before(executionDeadline) {
		observed := int(time.Since(executionStarted) / time.Second)
		c.settleAndNotify(ctx, sub, newBudgetError(
			SettledErrBudgetDuration, "maxDurationSeconds", *sub.ExecutionBudget.MaxDurationSeconds, observed,
		).payload(), logger)
		return
	}

	// Register the run's cancel so the orphan cascade can interrupt it when
	// this submission's parent settles; deleted on exit.
	c.runsMu.Lock()
	c.runs[sub.ID] = cancelRun
	c.runsMu.Unlock()
	defer func() {
		c.runsMu.Lock()
		delete(c.runs, sub.ID)
		c.runsMu.Unlock()
	}()

	// Close the claim→register window: a flag set after the claim-time
	// snapshot but before this registry insert missed both the check
	// above and the cascade's registry lookup. Re-read the row now that
	// the registry covers us; if the flag landed in the gap, settle
	// cancelled without driving.
	fresh, err := c.rt.store.GetSubmission(runCtx, sub.ID)
	if err != nil {
		// The heartbeat's lease renewal and the reclaim remain as
		// backstops if this read fails.
		logger.Warn("post-register cancel re-check", "error", err)
	} else if fresh.CancelRequested {
		c.settleAndNotify(ctx, sub, cancelRequestedPayload(fresh.LastError), logger)
		return
	}
	heartbeatDone := c.startHeartbeat(runCtx, sub, cancelRun, logger)

	var result json.RawMessage
	var suspended bool
	runErr := c.rt.intercept(runCtx, OpInfo{Kind: OpAttempt, Correlation: sub.correlation()}, func(cctx context.Context) error {
		var derr error
		result, suspended, derr = c.driveAttempt(cctx, sub, cfg, deadline)
		return derr
	})
	cancelRun(nil)
	<-heartbeatDone

	// cancelRun(nil) cannot be replaced by a later cancellation cause. Re-read
	// the durable flag after completion so a cancellation that won the store
	// race still owns the outcome. Lease loss and an earlier execution-budget
	// cause or returned outcome retain their existing precedence below.
	afterAttempt, afterAttemptErr := c.rt.store.GetSubmission(context.WithoutCancel(runCtx), sub.ID)
	if afterAttemptErr != nil {
		logger.Warn("post-attempt cancel re-check", "error", afterAttemptErr)
	}

	var invalid *resultInvalidError
	var transient *transientRunError
	var refused *modelRefusedError
	var budgetErr *budgetError
	switch {
	case errors.Is(context.Cause(runCtx), errLeaseLost):
		// Another attempt owns the submission now; ours must not settle or
		// release.
		logger.Warn("lease lost mid-run; abandoning attempt")
	case afterAttempt.CancelRequested &&
		!errors.As(context.Cause(runCtx), &budgetErr) && !errors.As(runErr, &budgetErr):
		c.settleAndNotify(ctx, sub, cancelRequestedPayload(afterAttempt.LastError), logger)
	case errors.Is(context.Cause(runCtx), errOperatorCancelled):
		c.settleAndNotify(ctx, sub, operatorCancelPayload(), logger)
	case errors.Is(context.Cause(runCtx), errParentCancelled):
		// The orphan cascade cancelled the run (the parent settled
		// terminally): settle cancelled — distinct from the shutdown arm
		// below, which RELEASES for retry; an orphan has nothing to retry
		// for. A result that raced the cancel is deliberately discarded:
		// the parent is terminal, so the orphan's outcome is moot.
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status:    SettledFailed,
			Error:     "cancelled: parent settled",
			ErrorCode: SettledErrCancelled,
		}, logger)
	case errors.Is(context.Cause(runCtx), errWaitExpired):
		// The wait-expiry scan cancelled the run (the parent's bounded wait
		// lapsed): settle cancelled — the same path as the orphan cascade
		// above, carrying the expiry reason.
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status:    SettledFailed,
			Error:     "cancelled: parent wait expired",
			ErrorCode: SettledErrCancelled,
		}, logger)
	case runErr != nil && ctx.Err() != nil:
		// Shutdown interrupted the attempt: release the claim so a fresh
		// Runtime (or this store's next owner) re-attempts immediately.
		releaseCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		if err := c.rt.store.ReleaseSubmission(releaseCtx, SubmissionRelease{SubmissionID: sub.ID, AttemptID: sub.AttemptID}); err != nil && !errors.Is(err, ErrClaimLost) {
			logger.Error("release on shutdown", "error", err)
		} else {
			logger.Info("released in-flight submission on shutdown")
		}
	case errors.Is(runErr, errDeadlineHalted):
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status:    SettledFailed,
			Error:     fmt.Sprintf("durability timeout exceeded mid-run (budget %s)", timeout),
			ErrorCode: SettledErrTimeout,
		}, logger)
	case errors.As(runErr, &budgetErr) || errors.As(context.Cause(runCtx), &budgetErr):
		c.settleAndNotify(ctx, sub, budgetErr.payload(), logger)
	case errors.As(runErr, &transient):
		// Budgeted backoff retry: sleep, release, and let the claim path
		// re-attempt. The consecutive-failure count is the durable
		// AttemptCount, so a crash mid-backoff does not reset the budget.
		backoff := transientBackoff(c.rt.claimInterval, sub.AttemptCount)
		logger.Warn("transient model error; backing off before re-attempt", "error", runErr, "backoff", backoff, "attempt", sub.AttemptCount)
		c.rt.observe(RecoveryEvent{Correlation: sub.correlation(), Decision: "transient_backoff", Detail: runErr.Error()})
		select {
		case <-time.After(backoff):
		case <-ctx.Done():
		}
		releaseCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		if err := c.rt.store.ReleaseSubmission(releaseCtx, SubmissionRelease{
			SubmissionID:  sub.ID,
			AttemptID:     sub.AttemptID,
			LastError:     runErr.Error(),
			LastErrorCode: transient.code,
		}); err != nil && !errors.Is(err, ErrClaimLost) {
			logger.Error("release after transient failure", "error", err)
		}
	case errors.As(runErr, &refused):
		logger.Error("model refused the request", "error", runErr, "code", refused.code)
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status: SettledFailed, Error: runErr.Error(), ErrorCode: refused.code,
		}, logger)
	case errors.As(runErr, &invalid):
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status: SettledFailed, Error: invalid.Error(), ErrorCode: SettledErrResultInvalid,
		}, logger)
	case runErr != nil:
		logger.Error("attempt failed", "error", runErr)
		c.settleAndNotify(ctx, sub, SettledPayload{
			Status: SettledFailed, Error: runErr.Error(), ErrorCode: SettledErrRunFailed,
		}, logger)
	case suspended:
		// The run suspended on a task call (HARNESS-15): park the
		// submission in waiting — the lease is released and the worker
		// freed — until a child settlement wakes it (Task 9).
		if err := c.rt.store.WaitSubmission(ctx, SubmissionWait{
			SubmissionID: sub.ID,
			AttemptID:    sub.AttemptID,
			WaitUntil:    c.rt.waitDeadline(),
		}); err != nil {
			if errors.Is(err, ErrClaimLost) {
				// Lost the race with a reclaimer; abandon the attempt.
				logger.Warn("wait transition lost; abandoning attempt", "error", err)
				return
			}
			// The submission stays running; it recovers via lease expiry.
			logger.Error("wait transition failed; submission stays running and recovers via lease expiry", "error", err)
			return
		}
		c.rt.observe(SubmissionWaitingEvent{Correlation: sub.correlation()})
	default:
		c.settleAndNotify(ctx, sub, SettledPayload{Status: SettledSucceeded, Result: result}, logger)
	}
}

// startHeartbeat renews the lease at a third of its duration until the run
// context ends. Discovering a lost lease cancels the run with errLeaseLost.
func (c *coordinator) startHeartbeat(runCtx context.Context, sub Submission, cancelRun context.CancelCauseFunc, logger *slog.Logger) <-chan struct{} {
	done := make(chan struct{})
	interval := c.rt.leaseDuration / 3
	if interval <= 0 {
		interval = defaultLeaseDuration / 3
	}
	go func() {
		defer close(done)
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
			}
			err := c.rt.store.RenewLease(runCtx, LeaseRenewal{
				SubmissionID:   sub.ID,
				AttemptID:      sub.AttemptID,
				LeaseExpiresAt: time.Now().Add(c.rt.leaseDuration),
			})
			switch {
			case err == nil:
			case errors.Is(err, ErrClaimLost):
				cancelRun(errLeaseLost)
				return
			case runCtx.Err() != nil:
				return
			default:
				logger.Error("renew lease", "error", err)
			}
		}
	}()
	return done
}

func (c *coordinator) settleAndNotify(ctx context.Context, sub Submission, payload SettledPayload, logger *slog.Logger) {
	reserved, err := c.settle(ctx, sub, payload)
	if err != nil {
		logger.Error("settle submission", "error", err)
		if reserved {
			c.mu.Lock()
			c.unfinished[sub.ID] = reservedSettlement{sub: sub, payload: payload}
			c.mu.Unlock()
		}
		return
	}
	c.announceSettled(ctx, sub, payload)
}

// retrySettlements completes the settlements this process reserved but could
// not finish. Nothing else moves a terminalizing row while the process
// lives, so without the retry Wait callers and a waiting parent would hang
// until the next restart.
func (c *coordinator) retrySettlements(ctx context.Context) {
	c.mu.Lock()
	pending := c.unfinished
	c.unfinished = make(map[string]reservedSettlement)
	c.mu.Unlock()
	for id, s := range pending {
		if err := c.completeSettlement(ctx, s.sub, s.payload); err != nil {
			if ctx.Err() == nil {
				c.rt.logger.Error("retry settlement", "submission", id, "error", err)
			}
			c.mu.Lock()
			c.unfinished[id] = s
			c.mu.Unlock()
			continue
		}
		c.announceSettled(ctx, s.sub, s.payload)
	}
}

func (c *coordinator) announceSettled(ctx context.Context, sub Submission, payload SettledPayload) {
	c.rt.observe(SubmissionSettledEvent{Correlation: sub.correlation(), Payload: payload})
	c.rt.notifySettled()
	if c.rt.limits.OnParentTerminal == CancelChildren {
		c.cancelChildren(ctx, sub)
	}
}

// cancelChildren is the orphan cascade (HARNESS-15): a terminally settled
// parent's live children are cancelled. A running child is flagged via
// CancelSubmission and its in-process run context cancelled (the registry
// is v1-single-process, ADR-0010); its own post-drive switch settles it
// cancelled_by_parent. A queued or waiting child will never start an
// attempt: CancelSubmission settles the row outright, so the settled
// record lands here directly.
//
// No re-entry guard is needed at v1 MaxDepth=1: a settling child has no
// children of its own, so the cascade cannot recurse back into itself.
func (c *coordinator) cancelChildren(ctx context.Context, parent Submission) {
	children, err := c.rt.store.ListChildSubmissions(ctx, parent.ID)
	if err != nil {
		c.rt.logger.Warn("list children for cascade", "submission", parent.ID, "error", err)
		return
	}
	for _, ch := range children {
		if ch.Status == StatusSettled {
			continue
		}
		wasRunning, err := c.rt.store.CancelSubmission(ctx, ch.ID, "parent "+parent.ID+" settled")
		if err != nil {
			// ErrClaimLost included: the child went terminal between the
			// list and the cancel; its own settle owns the record.
			c.rt.logger.Warn("cancel child", "child", ch.ID, "error", err)
			continue
		}
		if wasRunning {
			c.cancelLiveRun(ch.ID, errParentCancelled)
			continue
		}
		// Queued/waiting: no attempt will run — CancelSubmission settled
		// the row already, so land the settled record directly.
		c.settleCancelledChild(ctx, ch)
	}
}

// cancelLiveRun interrupts the in-process run of a child flagged running
// by CancelSubmission (the orphan cascade with errParentCancelled, wait
// expiry with errWaitExpired); the child's own post-drive switch settles
// it cancelled. The registry is v1-single-process (ADR-0010): when no run
// is registered — the claim→register window, or another process owns the
// run — the flag stands and the backstops settle it (runSubmission's
// claim-start check and post-register re-read if this process claimed it,
// reclaimExpired if the owner is dead).
func (c *coordinator) cancelLiveRun(childID string, cause error) {
	c.runsMu.Lock()
	cancel, ok := c.runs[childID]
	c.runsMu.Unlock()
	if ok {
		cancel(cause)
		return
	}
	c.rt.logger.Warn("child flagged but no live run registered; claim-start check, post-register re-check, or reclaim will settle it", "child", childID)
}

// settleCancelledChild settles a cascade-cancelled child whose row the
// store already moved to settled out of band (the queued/waiting arm of
// cancelChildren, or a flagged row reclaimed after a missed run cancel):
// it lands the settled record — bypassing settle's reservation, which
// expects a running row — then observes and notifies like every other
// settle path. The wake inside appendSettledRecordOnce is a guarded no-op:
// the parent is settled by now.
func (c *coordinator) settleCancelledChild(ctx context.Context, ch Submission) {
	if err := c.settleCancelledSubmission(ctx, ch, cancelRequestedPayload(ch.LastError)); err != nil {
		c.rt.logger.Error("settle cancelled child", "child", ch.ID, "error", err)
	}
}

// settleCancelledSubmission lands the terminal record for a row already moved
// to settled by CancelSubmission, then publishes settlement and applies the
// same orphan policy as attempt-owned settlement.
func (c *coordinator) settleCancelledSubmission(ctx context.Context, sub Submission, payload SettledPayload) error {
	if err := c.reconcileSubmissionTurns(ctx, sub); err != nil {
		return err
	}
	effective, appended, err := c.appendSettledRecordOnce(ctx, sub, payload)
	if err != nil {
		return err
	}
	// A repair pass over an already-recorded settlement (startup, a repeated
	// Cancel) must not announce it again. The cascade still runs: it is
	// idempotent and may have been cut short by the crash being repaired.
	if appended {
		c.rt.observe(SubmissionSettledEvent{Correlation: sub.correlation(), Payload: effective})
		c.rt.notifySettled()
	}
	if c.rt.limits.OnParentTerminal == CancelChildren {
		c.cancelChildren(ctx, sub)
	}
	return nil
}

// driveAttempt runs the agent for one attempt, returning the validated
// structured result (nil when none was requested), whether the run
// suspended on a task call, and the run error.
func (c *coordinator) driveAttempt(ctx context.Context, sub Submission, cfg AgentRuntimeConfig, deadline time.Time) (json.RawMessage, bool, error) {
	conv, err := c.rt.store.GetConversation(ctx, sub.SessionKey)
	if err != nil {
		return nil, false, fmt.Errorf("resolve conversation for %s: %w", sub.SessionKey, err)
	}
	run := &submissionRun{
		rt:            c.rt,
		sub:           sub,
		conv:          conv,
		cfg:           cfg,
		deadline:      deadline,
		now:           time.Now,
		toolDurations: make(map[string]int64),
	}
	if err := run.drive(ctx); err != nil {
		return nil, false, err
	}
	return run.result, run.suspended, nil
}

// settle runs two-phase settlement: reserve the terminal transition, land
// the submission_settled record exactly once, then finalize. A crash between
// the phases is resolved by startup reconciliation. reserved reports whether
// the reservation landed, so a failure after it can be retried.
func (c *coordinator) settle(ctx context.Context, sub Submission, payload SettledPayload) (reserved bool, err error) {
	// Use a fresh context bound to the store, not the (possibly cancelled)
	// run context: settlement must land once the outcome is known.
	if ctx.Err() != nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
	}
	if err := c.rt.store.ReserveSettlement(ctx, sub.ID, sub.AttemptID); err != nil {
		return false, fmt.Errorf("reserve settlement: %w", err)
	}
	return true, c.completeSettlement(ctx, sub, payload)
}

// completeSettlement finishes a reserved settlement: it lands the settled
// record once, finalizes, and wakes the parent. Every step is idempotent, so
// it is safe to repeat after a partial failure.
func (c *coordinator) completeSettlement(ctx context.Context, sub Submission, payload SettledPayload) error {
	effective, _, err := c.appendSettledRecordOnce(ctx, sub, payload)
	if err != nil {
		return err
	}
	if err := c.rt.store.FinalizeSettlement(ctx, sub.ID); err != nil {
		return fmt.Errorf("finalize settlement: %w", err)
	}
	if sub.ParentSubmissionID != "" {
		// Re-run the wake after finalization: a sibling settling
		// concurrently may have seen this submission still terminalizing
		// and skipped the requeue. Whichever child finalizes last sees
		// every sibling settled, so exactly one post-finalize wake
		// requeues the parent. Idempotent — the outcome record exists by
		// now, and a duplicate ResumeSubmission loses its CAS.
		if err := c.wakeParent(ctx, sub, effective); err != nil {
			return fmt.Errorf("wake parent after finalize: %w", err)
		}
	}
	return nil
}

// appendSettledRecordOnce appends the submission_settled record unless one
// already exists for the submission — the idempotency half of two-phase
// settlement. When the settling submission has a parent link, the wake
// (HARNESS-15 settlement hand-off) runs inside the same reservation,
// honoring an existing settled record's payload over the caller's (a
// crash-recovery replay passes the indeterminate failure even when the
// run's real outcome landed before the crash). It returns the effective
// payload so the caller's post-finalize wake replays with the same one, and
// whether this call appended the record.
func (c *coordinator) appendSettledRecordOnce(ctx context.Context, sub Submission, payload SettledPayload) (effective SettledPayload, appended bool, err error) {
	recs, err := c.rt.store.ReadRecords(ctx, sub.ConversationID, "")
	if err != nil {
		return payload, false, fmt.Errorf("read records before settle: %w", err)
	}
	effective = payload
	found := false
	for _, rec := range recs {
		if rec.Kind == KindSubmissionSettled && rec.SubmissionID == sub.ID {
			found = true
			if err := rec.DecodePayload(&effective); err != nil {
				return payload, false, fmt.Errorf("decode existing settled record: %w", err)
			}
			break
		}
	}
	if !found {
		rec := Record{
			RecordEnvelope: RecordEnvelope{
				ID:             newULID(),
				Kind:           KindSubmissionSettled,
				ConversationID: sub.ConversationID,
				Session:        sub.SessionKey.Session,
				SubmissionID:   sub.ID,
				AttemptID:      sub.AttemptID,
				Time:           time.Now(),
			},
			Payload: mustPayload(&payload),
		}
		if err := c.rt.store.AppendRecords(ctx, sub.ConversationID, []Record{rec}); err != nil {
			return payload, false, fmt.Errorf("append settled record: %w", err)
		}
		c.rt.notifyAppend()
	}
	if sub.ParentSubmissionID != "" {
		if err := c.wakeParent(ctx, sub, effective); err != nil {
			return payload, !found, fmt.Errorf("wake parent: %w", err)
		}
	}
	return effective, !found, nil
}

type openTurnState struct {
	start        Record
	startDurable bool
	end          *Record
}

// submissionRun is the session engine for one attempt: it owns the pi.Agent,
// authors canonical records from the event stream, and tracks turn
// correlation.
type submissionRun struct {
	rt       *Runtime
	sub      Submission
	conv     Conversation
	cfg      AgentRuntimeConfig
	deadline time.Time

	mu               sync.Mutex
	turnID           string
	halted           bool
	now              func() time.Time
	toolDurations    map[string]int64
	openTurn         *openTurnState
	turnsStarted     int
	toolCallsStarted int
	totalTokens      int
	budgetHalt       *budgetError
	terminated       bool

	// lastAssistantText is the most recent completed assistant text message
	// — the candidate for structured-result validation.
	lastAssistantText string

	// result is the validated structured result, set by drive when the
	// prompt requested one.
	result json.RawMessage

	// suspended reports the prompt ended on a Suspend-marked call
	// (HARNESS-15). Whether the attempt parks is decided in drive from
	// durable child state (reconcileSpawnRecords): parking leaves this set
	// and runSubmission waits the submission; a genuine bare Suspend from a
	// non-task tool clears it and the run settles normally. Single-goroutine
	// invariant: written in promptOnce/drive and read in drive/driveAttempt,
	// all on the drive goroutine — unlike the mutex-guarded fields above it
	// needs no lock.
	suspended bool

	// pendingSpawns counts the task_spawned records resolved for this
	// attempt (authored by the consumer, or already durable from a prior
	// admission). It feeds the park gate in reconcileSpawnRecords
	// (children-existence || pendingSpawns; HARNESS-15 re-review) as
	// belt-and-braces — the consumer discards events once an append has
	// failed, so this count alone cannot be trusted. Same
	// single-goroutine invariant as suspended.
	pendingSpawns int

	// Pending delta batch (accessed only from the event-consuming goroutine).
	deltaKind    RecordKind
	deltaBuf     []byte
	deltaFirstAt time.Time
}

// loadExecutionBudget rebuilds started-work and token accounting from this
// submission's canonical history before a new or recovered attempt runs.
func (r *submissionRun) loadExecutionBudget(ctx context.Context) error {
	budget := r.sub.ExecutionBudget
	if budget.MaxTurns == nil && budget.MaxToolCalls == nil && budget.MaxTokens == nil {
		return nil
	}
	recs, err := r.rt.store.ReadRecords(ctx, r.conv.ID, "")
	if err != nil {
		return fmt.Errorf("read records for execution budget: %w", err)
	}
	for _, rec := range recs {
		if rec.SubmissionID != r.sub.ID {
			continue
		}
		switch rec.Kind {
		case KindTurnStarted:
			r.turnsStarted++
		case KindAssistantToolCall:
			r.toolCallsStarted++
		case KindTurnEnded:
			if budget.MaxTokens == nil {
				continue
			}
			var payload TurnEndedPayload
			if err := rec.DecodePayload(&payload); err != nil {
				return fmt.Errorf("decode turn_ended for execution budget: %w", err)
			}
			if payload.Usage == nil {
				return unavailableTokensError(*budget.MaxTokens)
			}
			r.totalTokens += usageTotal(*payload.Usage)
		case KindCompaction:
			if budget.MaxTokens == nil {
				continue
			}
			var payload CompactionPayload
			if err := rec.DecodePayload(&payload); err != nil {
				return fmt.Errorf("decode compaction for execution budget: %w", err)
			}
			if payload.Usage == nil {
				return unavailableTokensError(*budget.MaxTokens)
			}
			r.totalTokens += usageTotal(*payload.Usage)
		}
	}
	return nil
}

func usageTotal(usage pi.Usage) int {
	return usage.InputTokens + usage.CacheReadTokens + usage.CacheWriteTokens + usage.OutputTokens + usage.ThinkingTokens
}

func (r *submissionRun) accountModelCall(usage *pi.Usage) *budgetError {
	maxTokens := r.sub.ExecutionBudget.MaxTokens
	if maxTokens == nil {
		return nil
	}
	if usage == nil {
		return unavailableTokensError(*maxTokens)
	}
	r.mu.Lock()
	r.totalTokens += usageTotal(*usage)
	total := r.totalTokens
	r.mu.Unlock()
	if total > *maxTokens {
		return newBudgetError(SettledErrBudgetTokens, "maxTokens", *maxTokens, total)
	}
	return nil
}

func (r *submissionRun) checkTurnBudget() *budgetError {
	maxTurns := r.sub.ExecutionBudget.MaxTurns
	if maxTurns == nil {
		return nil
	}
	r.mu.Lock()
	started := r.turnsStarted
	r.mu.Unlock()
	if started >= *maxTurns {
		return newBudgetError(SettledErrBudgetTurns, "maxTurns", *maxTurns, started+1)
	}
	return nil
}

func (r *submissionRun) startToolCall() *budgetError {
	maxCalls := r.sub.ExecutionBudget.MaxToolCalls
	if maxCalls == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.toolCallsStarted >= *maxCalls {
		return newBudgetError(SettledErrBudgetToolCalls, "maxToolCalls", *maxCalls, r.toolCallsStarted+1)
	}
	r.toolCallsStarted++
	return nil
}

func (r *submissionRun) currentTurnID() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.turnID
}

func (r *submissionRun) setTurnID(id string) {
	r.mu.Lock()
	r.turnID = id
	r.mu.Unlock()
}

func (r *submissionRun) appendTurnStart(ctx context.Context, turn int) error {
	if err := r.checkTurnBudget(); err != nil {
		return err
	}
	r.setTurnID(newULID())
	rec := r.record(KindTurnStarted, &TurnStartedPayload{Turn: turn})
	r.mu.Lock()
	r.openTurn = &openTurnState{start: rec}
	r.mu.Unlock()
	r.rt.observe(TurnStartedEvent{Correlation: r.correlation(), Turn: turn})
	if err := r.append(ctx, rec); err != nil {
		return err
	}
	r.mu.Lock()
	r.openTurn.startDurable = true
	r.turnsStarted++
	r.mu.Unlock()
	return nil
}

func (r *submissionRun) appendTurnEnd(ctx context.Context, event pi.TurnEndEvent) error {
	if err := r.flushDeltas(ctx); err != nil {
		return err
	}
	r.rt.observe(TurnEndedEvent{Correlation: r.correlation(), Turn: event.Turn})
	ended := &TurnEndedPayload{
		Turn: event.Turn, Usage: event.Usage, Provider: event.Provider, Model: event.Model, StopReason: event.StopReason,
	}
	// Only a message that ended says what its request carried.
	if event.StopReason != llm.StopReasonUnknown {
		ended.ThinkingSent = &event.ThinkingSent
	}
	rec := r.record(KindTurnEnded, ended)
	r.mu.Lock()
	if r.openTurn == nil {
		r.mu.Unlock()
		return errors.New("turn end arrived without an open turn")
	}
	r.openTurn.end = &rec
	r.mu.Unlock()
	if err := r.append(ctx, rec); err != nil {
		return err
	}
	r.mu.Lock()
	r.openTurn = nil
	r.mu.Unlock()
	return nil
}

// finalizeOpenTurn closes the current turn on every prompt exit. The start
// record is retained until durable so a failed lifecycle append cannot leave
// an end-only pair; end metadata stays unknown when no end event was consumed.
func (r *submissionRun) finalizeOpenTurn(ctx context.Context) error {
	r.mu.Lock()
	open := r.openTurn
	r.mu.Unlock()
	if open == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	if !open.startDurable {
		if err := r.append(ctx, open.start); err != nil {
			return fmt.Errorf("retry turn_started append: %w", err)
		}
		r.mu.Lock()
		open.startDurable = true
		r.mu.Unlock()
	}
	if open.end == nil {
		var start TurnStartedPayload
		if err := open.start.DecodePayload(&start); err != nil {
			return err
		}
		rec := r.record(KindTurnEnded, &TurnEndedPayload{Turn: start.Turn})
		rec.TurnID = open.start.TurnID
		r.mu.Lock()
		open.end = &rec
		r.mu.Unlock()
	}
	if err := r.append(ctx, *open.end); err != nil {
		return fmt.Errorf("finalize turn_ended append: %w", err)
	}
	r.mu.Lock()
	if r.openTurn == open {
		r.openTurn = nil
	}
	r.mu.Unlock()
	return nil
}

// correlation snapshots this run's correlation ids for events and OpInfo.
func (r *submissionRun) correlation() Correlation {
	return Correlation{
		SessionKey:     r.sub.SessionKey,
		ConversationID: r.conv.ID,
		SubmissionID:   r.sub.ID,
		AttemptID:      r.sub.AttemptID,
		TurnID:         r.currentTurnID(),
	}
}

// record builds a canonical record stamped with this run's correlation ids.
func (r *submissionRun) record(kind RecordKind, payload interface{ payloadKind() RecordKind }) Record {
	return Record{
		RecordEnvelope: RecordEnvelope{
			ID:             newULID(),
			Kind:           kind,
			ConversationID: r.conv.ID,
			Session:        r.conv.Key.Session,
			SubmissionID:   r.sub.ID,
			TurnID:         r.currentTurnID(),
			AttemptID:      r.sub.AttemptID,
			Time:           time.Now(),
		},
		Payload: mustPayload(payload),
	}
}

func (r *submissionRun) append(ctx context.Context, recs ...Record) error {
	if err := r.rt.store.AppendRecords(ctx, r.conv.ID, recs); err != nil {
		return fmt.Errorf("append records: %w", err)
	}
	r.rt.notifyAppend()
	return nil
}

// drive executes the attempt: input record, prompt, event consumption,
// terminal result. Between turns it halts cooperatively when the durability
// deadline has passed or the run context ended.
func (r *submissionRun) drive(ctx context.Context) error {
	// Reconcile before authoring this submission's own input record — not
	// just before the prompt — so a synthesized outcome lands in log order
	// immediately after its dangling call, never after a newer user_message.
	// This runs on every drive, not just a re-claimed attempt of THIS
	// submission (AttemptCount > 1): the hazard is conversation-scoped. A
	// submission can settle failed — initialize failure, attempt-budget
	// exhaustion, durability timeout — with a dangling assistant_tool_call
	// still on the active leaf path; the next submission on the same
	// conversation starts at its own AttemptCount == 1 and would otherwise
	// skip the scan forever, replaying the bare call into every future
	// prompt. The scan is cheap: one read (ReadRecords) plus a path walk.
	if err := r.reconcileDanglingToolCalls(ctx); err != nil {
		return err
	}
	if err := r.loadExecutionBudget(ctx); err != nil {
		return err
	}
	if err := r.appendInputRecord(ctx); err != nil {
		return err
	}

	proj := &projection{
		store:        r.rt.store,
		conv:         r.conv,
		systemPrompt: r.cfg.SystemPrompt,
		submissionID: r.sub.ID,
		attemptID:    r.sub.AttemptID,
		turnID:       r.currentTurnID,
	}
	tools := r.cfg.Tools
	if targets := r.rt.subagentTargets(r.conv.Key.Agent, r.sub.Depth); len(targets) > 0 {
		// Clone so the append cannot alias the definition's tool slice.
		tools = append(slices.Clone(r.cfg.Tools), newTaskTool(r.rt, r, targets))
	}
	agent, err := pi.NewAgent(pi.AgentConfig{
		Providers:          r.interceptedProviders(),
		DefaultModel:       r.cfg.Model,
		SystemPrompt:       r.cfg.SystemPrompt,
		Tools:              r.interceptedTools(tools),
		Skills:             r.cfg.Skills,
		ReserveTokens:      r.cfg.ReserveTokens,
		KeepRecentTokens:   r.cfg.KeepRecentTokens,
		SummarizationRetry: r.cfg.SummarizationRetry,
		DefaultThinking:    r.cfg.Thinking,
		Session:            proj,
		Hooks: pi.Hooks{
			OnSummarizationRetry: summarizationRetryObserver(r.rt.observe, r.correlation()),
			ShouldStopAfterTurn: func(hctx context.Context, c pi.AfterTurnCtx) bool {
				if ctx.Err() != nil {
					return true
				}
				if time.Now().After(r.deadline) {
					r.mu.Lock()
					r.halted = true
					r.mu.Unlock()
					return true
				}
				// A Tool-bearing turn otherwise auto-continues. Stop before
				// agent-core polls injections or enters another provider call;
				// terminate and suspension exits are handled by consumeStream.
				if c.HadToolCalls {
					if err := r.checkTurnBudget(); err != nil {
						r.mu.Lock()
						r.budgetHalt = err
						r.mu.Unlock()
						return true
					}
				}
				return false
			},
		},
	})
	if err != nil {
		return fmt.Errorf("construct agent: %w", err)
	}
	defer agent.Close()

	// Expose the run for Steer/FollowUp passthrough while it is in flight.
	r.rt.registerLiveRun(r.conv.Key, agent)
	defer r.rt.unregisterLiveRun(r.conv.Key)

	// A submission claimed with PendingResume was woken from a suspension
	// (HARNESS-15): the wake landed the pending call's tool_outcome before
	// the requeue, so the transcript tail is a tool result and the drive
	// Resumes instead of re-prompting the input. A resumed turn can suspend
	// again (more children) — the suspended flag propagates as on a prompt
	// drive.
	if r.sub.PendingResume {
		err = r.runRecovered(ctx, agent, r.runResume)
	} else {
		err = r.runRecovered(ctx, agent, func(c context.Context, a *pi.Agent) error {
			return r.runPrompt(c, a, inputToMessage(r.sub.Input))
		})
	}
	if err != nil {
		return err
	}
	if r.suspended {
		// Park-time reconciliation (HARNESS-15 re-review): repair any spawn
		// record the consumer didn't author, from durable child state,
		// then decide. Parking skips result validation — no final answer
		// this attempt; a genuine bare suspend falls through and settles
		// normally.
		park, err := r.reconcileSpawnRecords(ctx)
		if err != nil {
			return err
		}
		if park {
			return nil
		}
		r.suspended = false
	}
	if len(r.sub.Input.ResultSchema) > 0 {
		return r.validateResultLoop(ctx, agent)
	}
	return nil
}

// runRecovered is the turn-recovery ladder around one prompt or resume:
// context overflow compacts and retries under a small budget; a rejected key
// or unknown model (llm.CauseOf) is terminal under its own code; other stream
// errors are classified fatal (llm.ErrProviderFatal) or transient (budgeted
// backoff via a fresh attempt).
func (r *submissionRun) runRecovered(ctx context.Context, agent *pi.Agent, promptFn func(context.Context, *pi.Agent) error) error {
	compactions := 0
	for {
		if err := r.checkTurnBudget(); err != nil {
			return err
		}
		err := promptFn(ctx, agent)
		if err == nil {
			return nil
		}
		var budgetErr *budgetError
		if errors.As(err, &budgetErr) {
			return err
		}
		if errors.Is(err, errDeadlineHalted) || ctx.Err() != nil {
			return err
		}
		if errors.Is(err, pi.ErrNothingToResume) {
			// The wake lands the outcome before requeueing, so a resume
			// drive always finds a tool-result tail; a miss signals a
			// wake-ordering bug. Propagate: the catch-all arm settles the
			// submission failed (run_failed) — a hard fail is intended,
			// never a retry.
			return err
		}
		if errors.Is(llm.AsContextOverflow(err), llm.ErrContextOverflow) {
			if compactions >= overflowCompactRetries {
				return fmt.Errorf("context overflow persisted after %d compactions: %w", compactions, err)
			}
			if err := r.checkTurnBudget(); err != nil {
				return err
			}
			compactions++
			r.rt.logger.Info("context overflow; compacting and retrying the turn",
				"submission", r.sub.ID, "compaction", compactions)
			r.rt.observe(RecoveryEvent{Correlation: r.correlation(), Decision: "overflow_compact_retry", Detail: err.Error()})
			cerr := r.rt.intercept(ctx, OpInfo{Kind: OpOperation, Operation: "compact", Correlation: r.correlation()}, func(c context.Context) error {
				_, e := agent.Compact(c, pi.CompactOpts{})
				return e
			})
			if cerr != nil {
				return fmt.Errorf("compact after overflow: %w", cerr)
			}
			r.rt.observe(CompactionEvent{Correlation: r.correlation(), Reason: "overflow"})
			r.rt.notifyAppend()
			continue
		}
		switch llm.CauseOf(err) {
		case llm.CauseKeyRejected:
			return &modelRefusedError{err: err, code: SettledErrModelKeyRejected}
		case llm.CauseModelNotFound:
			return &modelRefusedError{err: err, code: SettledErrModelNotFound}
		}
		if errors.Is(err, llm.ErrProviderFatal) {
			return err
		}
		if llm.CauseOf(err) == llm.CauseUnreachable {
			return &transientRunError{err: err, code: SettledErrModelUnreachable}
		}
		return &transientRunError{err: err}
	}
}

func (c *coordinator) reconcileSubmissionTurns(ctx context.Context, sub Submission) error {
	run := submissionRun{
		rt: c.rt, sub: sub,
		conv: Conversation{ID: sub.ConversationID, Key: sub.SessionKey},
	}
	return run.reconcileUnmatchedTurns(ctx)
}

// reconcileUnmatchedTurns closes durable turn_started records whose attempt
// crashed before turn_ended landed. Existing pairs win, so reclaim and later
// conversation drives are idempotent; unknown end metadata remains omitted.
func (r *submissionRun) reconcileUnmatchedTurns(ctx context.Context) error {
	recs, err := r.rt.store.ReadRecords(ctx, r.conv.ID, "")
	if err != nil {
		return fmt.Errorf("read records for turn reconciliation: %w", err)
	}
	ended := make(map[string]bool)
	seen := make(map[string]bool)
	var starts []Record
	for _, rec := range recs {
		switch rec.Kind {
		case KindTurnStarted:
			// Another submission's open turn may be live: a queued submission
			// can be cancelled while the session's head is mid-turn.
			if rec.SubmissionID == r.sub.ID && rec.TurnID != "" && !seen[rec.TurnID] {
				seen[rec.TurnID] = true
				starts = append(starts, rec)
			}
		case KindTurnEnded:
			ended[rec.TurnID] = true
		}
	}
	var synthesized []Record
	for _, start := range starts {
		if ended[start.TurnID] {
			continue
		}
		var payload TurnStartedPayload
		if err := start.DecodePayload(&payload); err != nil {
			return fmt.Errorf("decode turn_started for reconciliation: %w", err)
		}
		synthesized = append(synthesized, Record{
			RecordEnvelope: RecordEnvelope{
				ID:             newULID(),
				Kind:           KindTurnEnded,
				ConversationID: start.ConversationID,
				Session:        start.Session,
				SubmissionID:   start.SubmissionID,
				TurnID:         start.TurnID,
				AttemptID:      start.AttemptID,
				Time:           time.Now(),
			},
			Payload: mustPayload(&TurnEndedPayload{Turn: payload.Turn}),
		})
	}
	if len(synthesized) == 0 {
		return nil
	}
	if err := r.append(ctx, synthesized...); err != nil {
		return fmt.Errorf("append reconciled turn records: %w", err)
	}
	return nil
}

// reconcileDanglingToolCalls appends a synthesized error tool_outcome for
// every assistant_tool_call on the active leaf path that has no matching
// tool_outcome. A crash between the two records would otherwise replay a bare
// tool call straight into the provider on recovery, which deterministic-4xx
// providers reject (HARNESS-14; harness half of upstream #6285). Runs on
// every drive — the hazard is conversation-scoped (see drive's call site),
// not limited to a re-claimed attempt.
func (r *submissionRun) reconcileDanglingToolCalls(ctx context.Context) error {
	recs, err := r.rt.store.ReadRecords(ctx, r.conv.ID, "")
	if err != nil {
		return fmt.Errorf("read records for dangling tool call reconciliation: %w", err)
	}

	// order preserves path order so synthesized outcomes append in the same
	// order their calls were made; pending tracks which calls still lack an
	// outcome as the path is walked.
	//
	// Latent edge (disclosed, not defended against): pending is keyed by
	// CallID alone, so if a provider ever reused a CallID for two distinct
	// calls on the same active leaf path, the tool_outcome that satisfies the
	// first would also clear the second out of pending, leaving a
	// legitimately dangling second call unreconciled. Providers are expected
	// to mint unique call ids per turn, so this is believed unreachable.
	type danglingCall struct {
		callID   string
		toolName string
	}
	var order []danglingCall
	pending := make(map[string]bool)

	path := Reduce(recs).ActiveLeafPath()
	for _, rec := range path {
		switch rec.Kind {
		case KindAssistantToolCall:
			var p AssistantToolCallPayload
			if err := rec.DecodePayload(&p); err != nil {
				return fmt.Errorf("decode assistant_tool_call for reconciliation: %w", err)
			}
			order = append(order, danglingCall{callID: p.CallID, toolName: p.ToolName})
			pending[p.CallID] = true
		case KindToolOutcome:
			var p ToolOutcomePayload
			if err := rec.DecodePayload(&p); err != nil {
				return fmt.Errorf("decode tool_outcome for reconciliation: %w", err)
			}
			delete(pending, p.CallID)
		}
	}

	// Suspension exemption (HARNESS-15): a spawned task call is
	// intentionally outcome-less while its child runs — the wake authors
	// the outcome at settlement. Subtract those calls so a re-driven
	// parent never sees a fabricated error for a live child (which the
	// wake's existing-outcome-wins check would then honor forever). A
	// missing child row means the admission never landed — treat it as
	// settled and let the call reconcile. The lookup walks the same
	// active-path slice pending was built from (CallIDs are assumed unique
	// per path).
	for _, rec := range path {
		if rec.Kind != KindTaskSpawned {
			continue
		}
		var sp TaskSpawnedPayload
		if err := rec.DecodePayload(&sp); err != nil {
			return fmt.Errorf("decode task_spawned for reconciliation: %w", err)
		}
		if !pending[sp.CallID] {
			continue
		}
		child, err := r.rt.store.GetSubmission(ctx, sp.ChildSubmissionID)
		if err != nil {
			if errors.Is(err, ErrSubmissionNotFound) {
				continue
			}
			return fmt.Errorf("look up spawned child %s for reconciliation: %w", sp.ChildSubmissionID, err)
		}
		if child.Status != StatusSettled {
			delete(pending, sp.CallID)
		}
	}
	if len(pending) == 0 {
		return nil
	}

	var synthesized []Record
	for _, call := range order {
		if !pending[call.callID] {
			continue
		}
		synthesized = append(synthesized, r.record(KindToolOutcome, &ToolOutcomePayload{
			CallID:   call.callID,
			ToolName: call.toolName,
			IsError:  true,
			Content:  danglingToolCallMessage,
		}))
	}
	if err := r.append(ctx, synthesized...); err != nil {
		return err
	}
	r.rt.observe(RecoveryEvent{
		Correlation: r.correlation(),
		Decision:    "dangling_tool_call_reconciled",
		Detail:      fmt.Sprintf("synthesized %d error tool_outcome record(s) for dangling assistant_tool_call(s)", len(synthesized)),
	})
	return nil
}

// transientBackoff derives the retry delay from the durable attempt count:
// base doubling per attempt, capped at 5s. The base tracks ClaimInterval so
// tightened test engines back off proportionally.
func transientBackoff(base time.Duration, attempt int) time.Duration {
	if attempt < 1 {
		attempt = 1
	}
	d := base << (attempt - 1)
	if d > 5*time.Second || d <= 0 {
		return 5 * time.Second
	}
	return d
}

// runPrompt runs one prompt operation on the agent — wrapped in the
// OpOperation interceptor boundary and bounded by operation events — and
// consumes its event stream into canonical records.
func (r *submissionRun) runPrompt(ctx context.Context, agent *pi.Agent, msg pi.Message) error {
	corr := r.correlation()
	r.rt.observe(OperationStartedEvent{Correlation: corr, Operation: "prompt"})
	err := r.rt.intercept(ctx, OpInfo{Kind: OpOperation, Operation: "prompt", Correlation: corr}, func(c context.Context) error {
		return r.promptOnce(c, agent, msg)
	})
	r.rt.observe(OperationEndedEvent{Correlation: r.correlation(), Operation: "prompt", Err: errString(err)})
	return err
}

// runResume runs one resume operation on the agent — the re-drive of a
// woken suspension (HARNESS-15) — wrapped in the OpOperation interceptor
// boundary and bounded by operation events exactly like runPrompt.
func (r *submissionRun) runResume(ctx context.Context, agent *pi.Agent) error {
	corr := r.correlation()
	r.rt.observe(OperationStartedEvent{Correlation: corr, Operation: "resume"})
	err := r.rt.intercept(ctx, OpInfo{Kind: OpOperation, Operation: "resume", Correlation: corr}, func(c context.Context) error {
		return r.resumeOnce(c, agent)
	})
	r.rt.observe(OperationEndedEvent{Correlation: r.correlation(), Operation: "resume", Err: errString(err)})
	return err
}

// resumeOnce is the unwrapped resume body: agent.Resume continues from the
// transcript without appending input, so a wake re-drive lands no second
// user_message. ErrNothingToResume propagates (runRecovered fails the
// attempt on it).
func (r *submissionRun) resumeOnce(ctx context.Context, agent *pi.Agent) error {
	stream, err := agent.Resume(ctx, pi.PromptOpts{
		SessionID: pi.SessionID(r.conv.ID),
	})
	if err != nil {
		return fmt.Errorf("start resume: %w", err)
	}
	return r.consumeStream(ctx, agent, "resume", stream)
}

// promptOnce is the unwrapped prompt body.
func (r *submissionRun) promptOnce(ctx context.Context, agent *pi.Agent, msg pi.Message) error {
	stream, err := agent.Prompt(ctx, msg, pi.PromptOpts{
		SessionID: pi.SessionID(r.conv.ID),
	})
	if err != nil {
		return fmt.Errorf("start prompt: %w", err)
	}
	return r.consumeStream(ctx, agent, "prompt", stream)
}

// consumeStream drains one prompt or resume stream into canonical records
// and maps the terminal result: halt, interruption, suspension.
func (r *submissionRun) consumeStream(ctx context.Context, agent *pi.Agent, op string, stream *pi.EventStream) error {
	var recordErr error
	for ev := range stream.Events {
		if recordErr != nil {
			// Reliable lifecycle delivery requires draining even after an append
			// failure. Discard the aborted attempt's remaining events; the retained
			// open turn is finalized below and the storage error fails the run.
			continue
		}
		if err := r.consumeEvent(ctx, ev); err != nil {
			recordErr = err
			agent.Stop()
			r.rt.logger.Error("author record from event", "submission", r.sub.ID, "error", err)
		}
	}
	if recordErr == nil {
		if err := r.flushDeltas(ctx); err != nil {
			recordErr = err
			r.rt.logger.Error("flush trailing deltas", "submission", r.sub.ID, "error", err)
		}
	}
	if err := r.finalizeOpenTurn(ctx); err != nil {
		return fmt.Errorf("%s: finalize open turn: %w", op, err)
	}
	if recordErr != nil {
		return fmt.Errorf("%s: %w", op, recordErr)
	}
	result := <-stream.Done
	if result.Err != nil {
		return fmt.Errorf("%s: %w", op, result.Err)
	}
	r.mu.Lock()
	halted := r.halted
	budgetHalt := r.budgetHalt
	terminated := r.terminated
	r.mu.Unlock()
	if halted {
		return errDeadlineHalted
	}
	if budgetHalt != nil && !terminated && !result.Suspended {
		return budgetHalt
	}
	if ctx.Err() != nil {
		return fmt.Errorf("run interrupted: %w", context.Cause(ctx))
	}
	if result.Suspended {
		// Propagate the suspension regardless of pendingSpawns: the spawn
		// payload rides agent-core's event channel, so a ToolCallEndEvent
		// that wasn't consumed leaves pendingSpawns at zero with a live child.
		// drive's park-time reconciliation makes the park/settle decision
		// from durable child state.
		r.suspended = true
	}
	return nil
}

// validateResultLoop validates the final answer against the requested
// schema, feeding validation errors back as corrective turns under the
// per-prompt retry budget. The corrective turn is a canonical user_message,
// so it is visible in the record stream.
func (r *submissionRun) validateResultLoop(ctx context.Context, agent *pi.Agent) error {
	retries := r.sub.Input.ResultRetries
	if retries <= 0 {
		retries = DefaultResultRetries
	}
	for attempt := 0; ; attempt++ {
		r.mu.Lock()
		answer := r.lastAssistantText
		r.mu.Unlock()
		result, reason := validateStructuredResult(r.sub.Input.ResultSchema, answer)
		if reason == "" {
			r.result = result
			return nil
		}
		if attempt >= retries {
			return &resultInvalidError{reason: reason}
		}
		if err := r.checkTurnBudget(); err != nil {
			return err
		}
		corrective := correctiveMessage(reason, r.sub.Input.ResultSchema)
		if err := r.append(ctx, r.record(KindUserMessage, &UserMessagePayload{Body: corrective})); err != nil {
			return err
		}
		// Through the recovery ladder, like the first prompt: a transient
		// provider error on a corrective turn is retried, not settled failed.
		err := r.runRecovered(ctx, agent, func(c context.Context, a *pi.Agent) error {
			return r.runPrompt(c, a, pi.NewText("user", corrective))
		})
		if err != nil {
			return err
		}
	}
}

// appendInputRecord authors the user_message (or signal) record for this
// submission unless a prior attempt already landed it.
func (r *submissionRun) appendInputRecord(ctx context.Context) error {
	recs, err := r.rt.store.ReadRecords(ctx, r.conv.ID, "")
	if err != nil {
		return fmt.Errorf("read records for input dedupe: %w", err)
	}
	for _, rec := range recs {
		if rec.SubmissionID == r.sub.ID && (rec.Kind == KindUserMessage || rec.Kind == KindSignal) {
			return nil // a prior attempt already authored the input
		}
	}
	if r.sub.Input.Kind == InboundSignal && r.sub.Input.Signal != nil {
		rec := r.record(KindSignal, &SignalPayload{
			Type:   r.sub.Input.Signal.Type,
			Body:   r.sub.Input.Body,
			Sender: r.sub.Input.Signal.Sender,
			Tag:    r.sub.Input.Signal.Tag,
		})
		return r.append(ctx, rec)
	}
	rec := r.record(KindUserMessage, &UserMessagePayload{
		Body:        r.sub.Input.Body,
		Attachments: r.sub.Input.Attachments,
	})
	return r.append(ctx, rec)
}

// consumeEvent authors canonical records from one agent event. Deltas are
// batched (flush on size, staleness, and every message boundary); any
// non-delta record flushes pending deltas first so the log stays ordered.
func (r *submissionRun) consumeEvent(ctx context.Context, ev pi.AgentEvent) error {
	switch e := ev.(type) {
	case pi.TextDeltaEvent:
		r.rt.observe(DeltaEvent{Correlation: r.correlation(), Kind: KindAssistantTextDelta, Text: e.Delta})
		return r.bufferDelta(ctx, KindAssistantTextDelta, e.Delta)
	case pi.ThinkingDeltaEvent:
		r.rt.observe(DeltaEvent{Correlation: r.correlation(), Kind: KindAssistantThinkingDelta, Text: e.Delta})
		return r.bufferDelta(ctx, KindAssistantThinkingDelta, e.Delta)
	case pi.TurnStartEvent:
		return r.appendTurnStart(ctx, e.Turn)
	case pi.TurnEndEvent:
		return r.appendTurnEnd(ctx, e)
	case pi.SteerInjectedEvent:
		return r.appendInjected(ctx, e.Message)
	case pi.FollowUpInjectedEvent:
		return r.appendInjected(ctx, e.Message)
	case pi.MessageStartEvent:
		if e.Role != "assistant" {
			return nil
		}
		if err := r.flushDeltas(ctx); err != nil {
			return err
		}
		rec := r.record(KindAssistantMessageStarted, &AssistantMessageStartedPayload{
			Model:       r.cfg.Model,
			MessageType: e.MessageType,
		})
		return r.append(ctx, rec)
	case pi.ToolCallStartEvent:
		r.rt.observe(ToolCallStartedEvent{Correlation: r.correlation(), CallID: e.CallID, ToolName: e.ToolName})
		if err := r.flushDeltas(ctx); err != nil {
			return err
		}
		rec := r.record(KindAssistantToolCall, &AssistantToolCallPayload{
			CallID:           e.CallID,
			ToolName:         e.ToolName,
			Args:             e.Args,
			ThoughtSignature: e.ThoughtSignature,
		})
		return r.append(ctx, rec)
	case pi.ToolUpdateEvent:
		r.rt.observe(ToolCallUpdatedEvent{Correlation: r.correlation(), CallID: e.CallID, ToolName: e.Name, Result: e.Result})
		return nil
	case pi.ToolErrorEvent:
		// The call was refused before it was executed, so no ToolCallEndEvent
		// follows. Without an outcome, it would pass for an interrupted call.
		r.rt.observe(ToolCallEndedEvent{Correlation: r.correlation(), CallID: e.CallID, ToolName: e.ToolName, IsError: true})
		if err := r.flushDeltas(ctx); err != nil {
			return err
		}
		return r.append(ctx, r.record(KindToolOutcome, &ToolOutcomePayload{
			CallID:   e.CallID,
			ToolName: e.ToolName,
			Content:  e.Error.Error(),
			IsError:  true,
		}))
	case pi.ToolCallEndEvent:
		r.rt.observe(ToolCallEndedEvent{Correlation: r.correlation(), CallID: e.CallID, ToolName: e.ToolName, IsError: e.Result.IsError})
		if err := r.flushDeltas(ctx); err != nil {
			return err
		}
		if e.Result.Suspend {
			// A suspended task call carries its spawn payload in Data
			// (HARNESS-15). Author the task_spawned record HERE, on the
			// consumer goroutine, so it lands after the
			// assistant_tool_call record by construction. No outcome is
			// authored — the pending call is the suspension point; the
			// wake authors the outcome on child settlement.
			var sd spawnData
			if err := json.Unmarshal(e.Result.Data, &sd); err == nil && sd.SpawnRecordID != "" {
				exists, err := spawnRecordExists(ctx, r.rt.store, r.conv.ID, sd.CallID)
				if err != nil {
					return err
				}
				if !exists {
					rec := r.record(KindTaskSpawned, &TaskSpawnedPayload{
						CallID:              sd.CallID,
						Agent:               sd.Agent,
						ChildInstance:       sd.ChildInstance,
						ChildConversationID: sd.ChildConversationID,
						ChildSubmissionID:   sd.ChildSubmissionID,
						Prompt:              sd.Prompt,
					})
					rec.ID = sd.SpawnRecordID
					if err := r.append(ctx, rec); err != nil {
						// A failed append here orphans the admitted child: no
						// task_spawned names it. Two nets catch that — park-time
						// reconciliation re-authors the record from durable child
						// state (reconcileSpawnRecords), and the orphan cascade
						// (Task 11) cancels the child if the parent settles with
						// it still live.
						return err
					}
				}
				r.pendingSpawns++
				return nil
			}
			// A Suspend result without spawn data is not a task
			// suspension: author the outcome as if Suspend were unset so
			// the submission settles normally instead of parking forever.
			r.rt.logger.Warn("suspend result without spawn data; authoring outcome normally",
				"submission", r.sub.ID, "callId", e.CallID, "tool", e.ToolName)
		}
		r.mu.Lock()
		duration, measured := r.toolDurations[e.CallID]
		delete(r.toolDurations, e.CallID)
		r.mu.Unlock()
		var durationMs *int64
		if measured {
			durationMs = &duration
		}
		rec := r.record(KindToolOutcome, &ToolOutcomePayload{
			CallID:     e.CallID,
			ToolName:   e.ToolName,
			Content:    e.Result.Content,
			Data:       e.Result.Data,
			IsError:    e.Result.IsError,
			DurationMs: durationMs,
		})
		return r.append(ctx, rec)
	case pi.MessageEndEvent:
		// Message end always flushes, even for non-assistant messages.
		if err := r.flushDeltas(ctx); err != nil {
			return err
		}
		if e.Message.Role != "assistant" {
			return nil
		}
		if text := e.Message.Text(); text != "" {
			r.mu.Lock()
			r.lastAssistantText = text
			r.mu.Unlock()
		}
		rec := r.record(KindAssistantMessageCompleted, &AssistantMessageCompletedPayload{
			Message: messageFromPi(e.Message),
		})
		return r.append(ctx, rec)
	}
	return nil
}

// appendInjected authors the canonical record for a steered or followed-up
// message, so readers see why the run changed course.
func (r *submissionRun) appendInjected(ctx context.Context, msg pi.Message) error {
	if err := r.checkTurnBudget(); err != nil {
		return err
	}
	if err := r.flushDeltas(ctx); err != nil {
		return err
	}
	rec := r.record(KindUserMessage, &UserMessagePayload{Body: msg.Text()})
	return r.append(ctx, rec)
}

// bufferDelta accumulates one streamed fragment, flushing on kind change,
// size, or staleness.
func (r *submissionRun) bufferDelta(ctx context.Context, kind RecordKind, delta string) error {
	if len(r.deltaBuf) > 0 && r.deltaKind != kind {
		if err := r.flushDeltas(ctx); err != nil {
			return err
		}
	}
	if len(r.deltaBuf) == 0 {
		r.deltaKind = kind
		r.deltaFirstAt = time.Now()
	}
	r.deltaBuf = append(r.deltaBuf, delta...)
	if len(r.deltaBuf) >= r.rt.deltaFlushBytes || time.Since(r.deltaFirstAt) >= r.rt.deltaFlushInterval {
		return r.flushDeltas(ctx)
	}
	return nil
}

// flushDeltas appends the pending delta batch, if any, as one record.
func (r *submissionRun) flushDeltas(ctx context.Context) error {
	if len(r.deltaBuf) == 0 {
		return nil
	}
	text := string(r.deltaBuf)
	kind := r.deltaKind
	r.deltaBuf = r.deltaBuf[:0]

	var rec Record
	if kind == KindAssistantThinkingDelta {
		rec = r.record(kind, &ThinkingDeltaPayload{Text: text})
	} else {
		rec = r.record(kind, &TextDeltaPayload{Text: text})
	}
	return r.append(ctx, rec)
}

// correlation snapshots a submission's correlation ids (no live turn).
func (s Submission) correlation() Correlation {
	return Correlation{
		SessionKey:     s.SessionKey,
		ConversationID: s.ConversationID,
		SubmissionID:   s.ID,
		AttemptID:      s.AttemptID,
	}
}

// interceptedProviders wraps providers for OpTurn interception and for
// started-Tool and cumulative-token enforcement on every model call.
func (r *submissionRun) interceptedProviders() []llm.LLMProvider {
	if len(r.rt.interceptors) == 0 && r.sub.ExecutionBudget.MaxToolCalls == nil && r.sub.ExecutionBudget.MaxTokens == nil {
		return r.cfg.Providers
	}
	out := make([]llm.LLMProvider, len(r.cfg.Providers))
	for i, p := range r.cfg.Providers {
		out[i] = &interceptedProvider{inner: p, run: r}
	}
	return out
}

// interceptedProvider wraps one provider's Stream call in the interceptor
// chain: next covers the full model round-trip (events drained, result
// delivered).
type interceptedProvider struct {
	inner llm.LLMProvider
	run   *submissionRun
}

func (p *interceptedProvider) Name() string { return p.inner.Name() }

func (p *interceptedProvider) Capabilities(model string) llm.ProviderCapabilities {
	return p.inner.Capabilities(model)
}

func (p *interceptedProvider) Stream(ctx context.Context, req llm.LLMRequest) llm.EventStream {
	events := make(chan llm.LLMEvent, 16)
	done := make(chan llm.StreamResult, 1)
	go func() {
		defer close(done)
		var res llm.StreamResult
		ran := false
		err := p.run.rt.intercept(ctx, OpInfo{Kind: OpTurn, Correlation: p.run.correlation()}, func(c context.Context) error {
			if ran {
				// The first call already forwarded its events; a second model
				// call cannot be replayed into the same stream.
				return errors.New("interceptor called next more than once for one model turn")
			}
			ran = true
			es := p.inner.Stream(c, req)
			var usage *pi.Usage
			var budgetErr *budgetError
			for ev := range es.Events {
				switch e := ev.(type) {
				case llm.UsageEvent:
					if usage == nil {
						usage = &pi.Usage{}
					}
					usage.InputTokens += e.InputTokens
					usage.CacheReadTokens += e.CacheReadTokens
					usage.CacheWriteTokens += e.CacheWriteTokens
					usage.OutputTokens += e.OutputTokens
					usage.ThinkingTokens += e.ThinkingTokens
					usage.PromptTokens += e.PromptTokens
				case llm.ToolCallEndEvent:
					if err := p.run.startToolCall(); err != nil {
						budgetErr = err
						continue
					}
				}
				// Keep draining the inner stream when the consumer is gone.
				select {
				case events <- ev:
				case <-ctx.Done():
				}
			}
			res = <-es.Done
			if err := p.run.accountModelCall(usage); err != nil && budgetErr == nil {
				budgetErr = err
			}
			if budgetErr != nil {
				res.Err = budgetErr
			}
			return res.Err
		})
		// The chain's error is the stream outcome: an abort before the model
		// call, or an interceptor's own failure after it.
		if err != nil {
			res.Err = err
		}
		close(events)
		done <- res
	}()
	return llm.NewEventStream(events, done)
}

// interceptedTools wraps each registered tool so the OpTool interceptor
// boundary and exact duration measurement cover every execution — including
// the injected task tool.
func (r *submissionRun) interceptedTools(tools []pi.RegisteredTool) []pi.RegisteredTool {
	if len(tools) == 0 {
		return tools
	}
	out := make([]pi.RegisteredTool, len(tools))
	for i, t := range tools {
		out[i] = &interceptedTool{inner: t, run: r}
	}
	return out
}

// interceptedTool wraps one tool's Execute in the interceptor chain.
type interceptedTool struct {
	inner pi.RegisteredTool
	run   *submissionRun
}

func (t *interceptedTool) Name() string            { return t.inner.Name() }
func (t *interceptedTool) Description() string     { return t.inner.Description() }
func (t *interceptedTool) Schema() json.RawMessage { return t.inner.Schema() }
func (t *interceptedTool) IsSequential() bool      { return t.inner.IsSequential() }

func (t *interceptedTool) Execute(ctx context.Context, callID string, args json.RawMessage) (pi.ToolResult, error) {
	return t.execute(ctx, callID, args, nil)
}

// ExecuteStream preserves streaming tools' optional update capability.
func (t *interceptedTool) ExecuteStream(ctx context.Context, callID string, args json.RawMessage, emit func(pi.ToolResult)) (pi.ToolResult, error) {
	return t.execute(ctx, callID, args, emit)
}

// ToolConstrainedSampling preserves the optional provider-sampling capability.
func (t *interceptedTool) ToolConstrainedSampling() *llm.ConstrainedSampling {
	if inner, ok := t.inner.(interface {
		ToolConstrainedSampling() *llm.ConstrainedSampling
	}); ok {
		return inner.ToolConstrainedSampling()
	}
	return nil
}

func (t *interceptedTool) execute(ctx context.Context, callID string, args json.RawMessage, emit func(pi.ToolResult)) (pi.ToolResult, error) {
	op := OpInfo{Kind: OpTool, Correlation: t.run.correlation(), ToolName: t.inner.Name(), CallID: callID}
	started := t.run.now()
	var result pi.ToolResult
	err := t.run.rt.intercept(ctx, op, func(c context.Context) error {
		var xerr error
		if streamer, ok := t.inner.(interface {
			ExecuteStream(context.Context, string, json.RawMessage, func(pi.ToolResult)) (pi.ToolResult, error)
		}); emit != nil && ok {
			result, xerr = streamer.ExecuteStream(c, callID, args, emit)
		} else {
			result, xerr = t.inner.Execute(c, callID, args)
		}
		return xerr
	})
	duration := t.run.now().Sub(started).Milliseconds()
	t.run.mu.Lock()
	if err == nil && result.Terminate {
		t.run.terminated = true
	}
	if t.run.toolDurations == nil {
		t.run.toolDurations = make(map[string]int64)
	}
	t.run.toolDurations[callID] = duration
	t.run.mu.Unlock()
	return result, err
}

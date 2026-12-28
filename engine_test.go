package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	pi "github.com/dev-resolute/resolute-agent-core-go"
	llm "github.com/dev-resolute/resolute-llm-go"
	"github.com/dev-resolute/resolute-llm-go/mock"

	harness "github.com/dev-resolute/resolute-harness-go"
	"github.com/dev-resolute/resolute-harness-go/memory"
	"github.com/dev-resolute/resolute-harness-go/sqlite"
)

// engineConfig builds a Runtime config with tightened engine timings so
// crash and lease tests need no long sleeps. cfgFn may adjust the agent
// runtime config (budgets etc.).
func engineConfig(provider llm.LLMProvider, store harness.Store, cfgFn func(*harness.AgentRuntimeConfig)) harness.Config {
	return harness.Config{
		Agents: map[string]harness.AgentDefinition{
			"support": {
				Initialize: func(ctx context.Context, id harness.InstanceID, env harness.Env) (harness.AgentRuntimeConfig, error) {
					cfg := harness.AgentRuntimeConfig{
						Model:         "mock/test-model",
						ContextWindow: 200_000,
						Providers:     []llm.LLMProvider{provider},
						SystemPrompt:  "You are a support agent.",
					}
					if cfgFn != nil {
						cfgFn(&cfg)
					}
					return cfg, nil
				},
			},
		},
		Store:         store,
		ClaimInterval: 20 * time.Millisecond,
		LeaseDuration: 300 * time.Millisecond,
	}
}

func startRuntime(t *testing.T, cfg harness.Config) *harness.Runtime {
	t.Helper()
	rt, err := harness.NewRuntime(cfg)
	if err != nil {
		t.Fatalf("NewRuntime: %v", err)
	}
	if err := rt.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() {
		if err := rt.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
	return rt
}

// seededSubmission seeds a conversation plus an admitted submission directly
// through the public store API — the crash-state seeding mechanism.
func seededSubmission(t *testing.T, store harness.Store, body string) (harness.Conversation, harness.Submission) {
	t.Helper()
	ctx := context.Background()
	key := harness.SessionKey{Agent: "support", Instance: "acme", Session: "default"}
	conv, _, err := store.EnsureConversation(ctx, harness.Conversation{
		ID:        "01A0SEEDCONV00000000000000",
		Key:       key,
		CreatedAt: time.Now(),
	})
	if err != nil {
		t.Fatalf("EnsureConversation: %v", err)
	}
	sub, err := store.AdmitSubmission(ctx, harness.Submission{
		ID:             "01A0SEEDSUB000000000000000",
		SessionKey:     key,
		ConversationID: conv.ID,
		Status:         harness.StatusQueued,
		Input:          harness.UserMessage(body),
		CreatedAt:      time.Now(),
	})
	if err != nil {
		t.Fatalf("AdmitSubmission: %v", err)
	}
	return conv, sub
}

// claimSeeded moves a seeded submission to running as a dead owner with an
// already-expired lease, simulating a crash after the claim.
func claimSeeded(t *testing.T, store harness.Store, sub harness.Submission) harness.Submission {
	t.Helper()
	claimed, err := store.ClaimSubmission(context.Background(), harness.SubmissionClaim{
		SubmissionID:   sub.ID,
		AttemptID:      "01A0DEADATTEMPT00000000000",
		OwnerID:        "dead-owner",
		LeaseExpiresAt: time.Now().Add(-time.Minute),
	})
	if err != nil {
		t.Fatalf("ClaimSubmission: %v", err)
	}
	return claimed
}

func settledRecords(t *testing.T, rt *harness.Runtime, conversationID, submissionID string) []harness.Record {
	t.Helper()
	recs, err := rt.Records(context.Background(), conversationID, "")
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	var out []harness.Record
	for _, rec := range recs {
		if rec.Kind == harness.KindSubmissionSettled && rec.SubmissionID == submissionID {
			out = append(out, rec)
		}
	}
	return out
}

func countKind(recs []harness.Record, kind harness.RecordKind) int {
	n := 0
	for _, rec := range recs {
		if rec.Kind == kind {
			n++
		}
	}
	return n
}

// Crash boundary: post-claim, pre-marker. The dead owner's lease is expired;
// a fresh Runtime over the same store must release, re-claim, and settle
// with correct attempt accounting.
func TestCrashPostClaimPreMarkerResumes(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	provider.OnAny().RespondText("recovered answer").Add()
	_, sub := seededSubmission(t, store, "hello after crash")
	claimSeeded(t, store, sub)

	rt := startRuntime(t, engineConfig(provider, store, nil))
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	settled, err := rt.Wait(ctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want succeeded", settled)
	}

	got, err := store.GetSubmission(ctx, sub.ID)
	if err != nil {
		t.Fatalf("GetSubmission: %v", err)
	}
	if got.AttemptCount != 2 {
		t.Fatalf("attempt count = %d, want 2 (dead attempt + recovery attempt)", got.AttemptCount)
	}
	if n := len(settledRecords(t, rt, sub.ConversationID, sub.ID)); n != 1 {
		t.Fatalf("settled records = %d, want exactly 1", n)
	}
}

// Crash boundary: mid-turn. The dead attempt already authored the input
// record; the recovery attempt must not duplicate it.
func TestCrashMidTurnResumes(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	provider.OnAny().RespondText("recovered answer").Add()
	conv, sub := seededSubmission(t, store, "hello after crash")
	claimed := claimSeeded(t, store, sub)
	ctx := context.Background()
	if err := store.StartAttempt(ctx, harness.Attempt{
		ID: claimed.AttemptID, SubmissionID: sub.ID, OwnerID: "dead-owner", StartedAt: time.Now(),
	}); err != nil {
		t.Fatalf("StartAttempt: %v", err)
	}
	inputRec := harness.Record{
		RecordEnvelope: harness.RecordEnvelope{
			ID:             "01A0SEEDREC000000000000001",
			Kind:           harness.KindUserMessage,
			ConversationID: conv.ID,
			Session:        "default",
			SubmissionID:   sub.ID,
			AttemptID:      claimed.AttemptID,
			Time:           time.Now(),
		},
	}
	inputRec.Payload, _ = json.Marshal(map[string]string{"body": "hello after crash"})
	if err := store.AppendRecords(ctx, conv.ID, []harness.Record{inputRec}); err != nil {
		t.Fatalf("AppendRecords: %v", err)
	}

	rt := startRuntime(t, engineConfig(provider, store, nil))
	wctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(wctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want succeeded", settled)
	}

	recs, err := rt.Records(ctx, conv.ID, "")
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	if n := countKind(recs, harness.KindUserMessage); n != 1 {
		t.Fatalf("user_message records = %d, want 1 (input dedupe across attempts)", n)
	}
	// The recovery attempt authored the assistant records under its own id.
	for _, rec := range recs {
		if rec.Kind == harness.KindAssistantMessageCompleted && rec.AttemptID == claimed.AttemptID {
			t.Fatalf("assistant record carries the dead attempt id %s", rec.AttemptID)
		}
	}
}

// Crash boundary: post-reserve, pre-finalize, with the terminal record
// already durable. Reconciliation must finalize without re-running the agent.
func TestCrashPostReservePreFinalizeFinalizes(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock") // no scripted steps: any model call would fail the run
	conv, sub := seededSubmission(t, store, "hello")
	claimed := claimSeeded(t, store, sub)
	ctx := context.Background()
	settledRec := harness.Record{
		RecordEnvelope: harness.RecordEnvelope{
			ID:             "01A0SEEDREC000000000000002",
			Kind:           harness.KindSubmissionSettled,
			ConversationID: conv.ID,
			Session:        "default",
			SubmissionID:   sub.ID,
			AttemptID:      claimed.AttemptID,
			Time:           time.Now(),
		},
	}
	settledRec.Payload, _ = json.Marshal(harness.SettledPayload{Status: harness.SettledSucceeded})
	if err := store.AppendRecords(ctx, conv.ID, []harness.Record{settledRec}); err != nil {
		t.Fatalf("AppendRecords: %v", err)
	}
	if err := store.ReserveSettlement(ctx, sub.ID, claimed.AttemptID); err != nil {
		t.Fatalf("ReserveSettlement: %v", err)
	}

	rt := startRuntime(t, engineConfig(provider, store, nil))
	wctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(wctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want the seeded succeeded outcome", settled)
	}
	if n := len(settledRecords(t, rt, conv.ID, sub.ID)); n != 1 {
		t.Fatalf("settled records = %d, want exactly the seeded one", n)
	}
	if provider.Called() != 0 {
		t.Fatalf("provider called %d times during finalize-only recovery, want 0", provider.Called())
	}
}

// Crash boundary: post-reserve with no terminal record. The outcome is
// unknowable; reconciliation settles failed with the indeterminate code.
func TestCrashTerminalizingWithoutRecordSettlesIndeterminate(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	_, sub := seededSubmission(t, store, "hello")
	claimed := claimSeeded(t, store, sub)
	if err := store.ReserveSettlement(context.Background(), sub.ID, claimed.AttemptID); err != nil {
		t.Fatalf("ReserveSettlement: %v", err)
	}

	rt := startRuntime(t, engineConfig(provider, store, nil))
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(ctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledFailed || settled.ErrorCode != harness.SettledErrIndeterminate {
		t.Fatalf("settled = %+v, want failed/settlement_indeterminate", settled)
	}
}

// Attempt budget: recomputed from durable history, enforced across restarts.
func TestAttemptBudgetExhaustionSettlesFailed(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	_, sub := seededSubmission(t, store, "hello")

	// Burn two attempts through the public store API.
	ctx := context.Background()
	for i := 0; i < 2; i++ {
		claimed, err := store.ClaimSubmission(ctx, harness.SubmissionClaim{
			SubmissionID:   sub.ID,
			AttemptID:      fmt.Sprintf("seed-attempt-%d", i),
			OwnerID:        "dead-owner",
			LeaseExpiresAt: time.Now().Add(time.Minute),
		})
		if err != nil {
			t.Fatalf("ClaimSubmission %d: %v", i, err)
		}
		if err := store.ReleaseSubmission(ctx, harness.SubmissionRelease{SubmissionID: sub.ID, AttemptID: claimed.AttemptID}); err != nil {
			t.Fatalf("ReleaseSubmission %d: %v", i, err)
		}
	}

	rt := startRuntime(t, engineConfig(provider, store, func(cfg *harness.AgentRuntimeConfig) {
		cfg.MaxAttempts = 2
	}))
	wctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(wctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledFailed || settled.ErrorCode != harness.SettledErrAttemptBudget {
		t.Fatalf("settled = %+v, want failed/attempt_budget_exhausted", settled)
	}
	if provider.Called() != 0 {
		t.Fatalf("provider called %d times past the attempt budget, want 0", provider.Called())
	}

	// A restart must not retry a settled submission.
	rt2 := startRuntime(t, engineConfig(provider, store, func(cfg *harness.AgentRuntimeConfig) {
		cfg.MaxAttempts = 2
	}))
	time.Sleep(100 * time.Millisecond) // give the claim loop a few ticks
	if provider.Called() != 0 {
		t.Fatalf("provider called after restart of an exhausted submission")
	}
	got, err := store.GetSubmission(ctx, sub.ID)
	if err != nil {
		t.Fatalf("GetSubmission: %v", err)
	}
	if got.Status != harness.StatusSettled {
		t.Fatalf("status after restart = %s, want settled", got.Status)
	}
	_ = rt2
}

// Timeout budget: a submission older than its durability timeout settles
// failed without running.
func TestTimeoutBudgetSettlesFailed(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	ctx := context.Background()
	key := harness.SessionKey{Agent: "support", Instance: "acme", Session: "default"}
	conv, _, err := store.EnsureConversation(ctx, harness.Conversation{ID: "01A0TIMEOUTCONV00000000000", Key: key, CreatedAt: time.Now()})
	if err != nil {
		t.Fatalf("EnsureConversation: %v", err)
	}
	sub, err := store.AdmitSubmission(ctx, harness.Submission{
		ID:             "01A0TIMEOUTSUB000000000000",
		SessionKey:     key,
		ConversationID: conv.ID,
		Status:         harness.StatusQueued,
		Input:          harness.UserMessage("too old"),
		CreatedAt:      time.Now().Add(-2 * time.Hour),
	})
	if err != nil {
		t.Fatalf("AdmitSubmission: %v", err)
	}

	rt := startRuntime(t, engineConfig(provider, store, func(cfg *harness.AgentRuntimeConfig) {
		cfg.SubmissionTimeout = time.Hour
	}))
	wctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(wctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledFailed || settled.ErrorCode != harness.SettledErrTimeout {
		t.Fatalf("settled = %+v, want failed/timeout_exceeded", settled)
	}
	if provider.Called() != 0 {
		t.Fatalf("provider called %d times past the timeout, want 0", provider.Called())
	}
}

// A wedged owner's expired lease is reclaimed by the running coordinator's
// periodic scan (not just boot reconciliation).
func TestLeaseExpiryReclaimedWhileRunning(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	provider.OnAny().RespondText("reclaimed answer").Add()

	rt := startRuntime(t, engineConfig(provider, store, nil))

	// Seed the wedged state after the Runtime is already running, so boot
	// reconciliation cannot have handled it.
	_, sub := seededSubmission(t, store, "wedged work")
	claimSeeded(t, store, sub)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(ctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want succeeded after lease reclaim", settled)
	}
}

// Idempotent admission surfaced over HTTP: a replayed dispatch id returns
// the original 202 body; a mutated payload is a 409.
func TestHTTPIdempotentReplayAndConflict(t *testing.T) {
	t.Parallel()
	provider := mock.New("mock")
	provider.OnAny().RespondText("answer").Add()
	rt := newTestRuntime(t, provider)
	server := httptest.NewServer(rt.Handler())
	t.Cleanup(server.Close)

	body := `{"kind":"user","body":"hello","dispatchId":"delivery-7","executionBudget":{"maxTurns":1}}`
	var first, replay harness.DispatchResult
	postDispatch(t, server, "/agents/support/acme", body, http.StatusAccepted, &first)
	postDispatch(t, server, "/agents/support/acme", body, http.StatusAccepted, &replay)
	if first != replay {
		t.Fatalf("replayed 202 body = %+v, want original %+v", replay, first)
	}
	mutated := `{"kind":"user","body":"DIFFERENT","dispatchId":"delivery-7","executionBudget":{"maxTurns":1}}`
	postDispatch(t, server, "/agents/support/acme", mutated, http.StatusConflict, nil)
	widenedBudget := `{"kind":"user","body":"hello","dispatchId":"delivery-7","executionBudget":{"maxTurns":2}}`
	postDispatch(t, server, "/agents/support/acme", widenedBudget, http.StatusConflict, nil)
	invalidBudget := `{"kind":"user","body":"hello","dispatchId":"delivery-8","executionBudget":{"maxTurns":0}}`
	postDispatch(t, server, "/agents/support/acme", invalidBudget, http.StatusBadRequest, nil)
}

// routingProvider fans requests out to per-session MockProviders keyed by a
// substring of the last user message. MockProvider consumes its script in
// strict call order and is not safe for concurrent streams, so concurrent
// sessions each get their own serial mock behind one provider name.
type routingProvider struct {
	name   string
	routes map[string]*mock.MockProvider // last-user-text substring → mock
}

func (p *routingProvider) Name() string { return p.name }

func (p *routingProvider) Capabilities(model string) llm.ProviderCapabilities {
	return llm.ProviderCapabilities{}
}

func (p *routingProvider) Stream(ctx context.Context, req llm.LLMRequest) llm.EventStream {
	var lastUser string
	for _, m := range req.Messages {
		if m.Role != "user" {
			continue
		}
		if tc, ok := m.Content.(llm.TextContent); ok {
			lastUser = tc.Text
		}
	}
	for substr, inner := range p.routes {
		if strings.Contains(lastUser, substr) {
			return inner.Stream(ctx, req)
		}
	}
	panic(fmt.Sprintf("routingProvider: no route for user text %q", lastUser))
}

// Two sessions of one instance run concurrently; two submissions to one
// session run strictly in admission order.
func TestSessionSerializationAndCrossSessionConcurrency(t *testing.T) {
	t.Parallel()
	sessionA := mock.New("mock")
	sessionA.OnPrompt(mock.LastUser("slow work")).Delay(600 * time.Millisecond).RespondText("slow done").Add()
	sessionA.OnPrompt(mock.LastUser("queued behind slow")).RespondText("second done").Add()
	sessionB := mock.New("mock")
	sessionB.OnPrompt(mock.LastUser("fast work")).RespondText("fast done").Add()
	provider := &routingProvider{name: "mock", routes: map[string]*mock.MockProvider{
		"slow work": sessionA, "queued behind slow": sessionA, "fast work": sessionB,
	}}

	store := memory.New()
	rt := startRuntime(t, harness.Config{
		Agents: map[string]harness.AgentDefinition{
			"support": {
				Initialize: func(ctx context.Context, id harness.InstanceID, env harness.Env) (harness.AgentRuntimeConfig, error) {
					return harness.AgentRuntimeConfig{
						Model:         "mock/test-model",
						ContextWindow: 200_000,
						Providers:     []llm.LLMProvider{provider},
					}, nil
				},
			},
		},
		Store:         store,
		ClaimInterval: 20 * time.Millisecond,
		LeaseDuration: 300 * time.Millisecond,
	})
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	dispatch := func(session, body string) harness.DispatchResult {
		res, err := rt.Dispatch(ctx, harness.Dispatch{
			Agent: "support", Instance: "acme", Session: session,
			Message: harness.UserMessage(body),
		})
		if err != nil {
			t.Fatalf("Dispatch(%s): %v", body, err)
		}
		return res
	}

	slowRes := dispatch("session-a", "slow work")
	queuedRes := dispatch("session-a", "queued behind slow")
	fastRes := dispatch("session-b", "fast work")

	// Cross-session concurrency: session B settles while session A's slow
	// head is still in flight.
	if _, err := rt.Wait(ctx, fastRes.SubmissionID); err != nil {
		t.Fatalf("Wait(fast): %v", err)
	}
	slowSub, err := store.GetSubmission(ctx, slowRes.SubmissionID)
	if err != nil {
		t.Fatalf("GetSubmission(slow): %v", err)
	}
	if slowSub.Status == harness.StatusSettled {
		t.Fatal("slow submission already settled when fast finished — sessions did not run concurrently")
	}

	// Per-session serialization: the second submission's records all land
	// after the first submission settles.
	if _, err := rt.Wait(ctx, queuedRes.SubmissionID); err != nil {
		t.Fatalf("Wait(queued): %v", err)
	}
	recs, err := rt.Records(ctx, slowRes.ConversationID, "")
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	slowSettledID := ""
	for _, rec := range recs {
		if rec.Kind == harness.KindSubmissionSettled && rec.SubmissionID == slowRes.SubmissionID {
			slowSettledID = rec.ID
		}
	}
	if slowSettledID == "" {
		t.Fatal("slow submission has no settled record")
	}
	for _, rec := range recs {
		if rec.SubmissionID == queuedRes.SubmissionID && rec.ID <= slowSettledID {
			t.Fatalf("record %s (%s) of the queued submission precedes the slow settle %s", rec.ID, rec.Kind, slowSettledID)
		}
	}
}

// Restart over the same SQLite store: stop the Runtime mid-run, construct a
// fresh one, and watch the submission settle with a record history spanning
// both attempts.
func TestRestartOverSameSQLiteStoreResumes(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "harness.db")
	store, err := sqlite.Open(path)
	if err != nil {
		t.Fatalf("sqlite.Open: %v", err)
	}
	t.Cleanup(func() { store.Close() })

	provider := mock.New("mock")
	// Attempt 1 stalls long enough for Close to interrupt it; attempt 2
	// answers immediately.
	provider.OnAny().Delay(5 * time.Second).RespondText("never delivered").Add()
	provider.OnAny().RespondText("finished after restart").Add()

	rt1, err := harness.NewRuntime(engineConfig(provider, store, nil))
	if err != nil {
		t.Fatalf("NewRuntime 1: %v", err)
	}
	if err := rt1.Start(context.Background()); err != nil {
		t.Fatalf("Start 1: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	res, err := rt1.Dispatch(ctx, harness.Dispatch{
		Agent: "support", Instance: "acme", Message: harness.UserMessage("survive a restart"),
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}

	// Wait until the first attempt has durably authored the input record
	// (so the history provably spans both attempts) AND consumed the
	// stalled script step — the mock pops a step when the call starts, so
	// without this a fast Close can cancel attempt 1 before the pop and
	// the restarted attempt would replay step 1 (5s stall, wrong text).
	// Then stop the Runtime mid-run — the model call is stalled on the
	// scripted delay.
	waitForRecordKind(t, store, res.ConversationID, harness.KindUserMessage)
	waitFor(t, func() bool { return provider.Called() >= 1 }, "attempt 1 never consumed the stalled script step")
	if err := rt1.Close(); err != nil {
		t.Fatalf("Close 1: %v", err)
	}

	rt2 := startRuntime(t, engineConfig(provider, store, nil))
	settled, err := rt2.Wait(ctx, res.SubmissionID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want succeeded after restart", settled)
	}

	recs, err := rt2.Records(ctx, res.ConversationID, "")
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	if n := countKind(recs, harness.KindUserMessage); n != 1 {
		t.Fatalf("user_message records = %d, want 1", n)
	}
	if n := countKind(recs, harness.KindSubmissionSettled); n != 1 {
		t.Fatalf("settled records = %d, want 1", n)
	}
	attempts := map[string]bool{}
	for _, rec := range recs {
		if rec.AttemptID != "" {
			attempts[rec.AttemptID] = true
		}
	}
	if len(attempts) < 2 {
		t.Fatalf("record history names %d attempts, want ≥2 (spanning the restart)", len(attempts))
	}
	got, err := store.GetSubmission(ctx, res.SubmissionID)
	if err != nil {
		t.Fatalf("GetSubmission: %v", err)
	}
	if got.AttemptCount < 2 {
		t.Fatalf("attempt count = %d, want ≥2", got.AttemptCount)
	}
	// The final answer came from the second script step.
	sawFinal := false
	for _, rec := range recs {
		if rec.Kind != harness.KindAssistantMessageCompleted {
			continue
		}
		var p harness.AssistantMessageCompletedPayload
		if err := rec.DecodePayload(&p); err != nil {
			t.Fatalf("decode assistant message: %v", err)
		}
		if strings.Contains(string(p.Message.Body), "finished after restart") {
			sawFinal = true
		}
	}
	if !sawFinal {
		t.Fatal("final assistant message from the restarted attempt not found in the stream")
	}
}

func TestRecordsReplayUsesAppendPositionForPreMintedIDs(t *testing.T) {
	store := memory.New()
	conv, _ := seededSubmission(t, store, "replay")
	first := harness.Record{RecordEnvelope: harness.RecordEnvelope{
		ID: "02MINTEDLATER0000000000000", Kind: harness.KindTurnEnded, ConversationID: conv.ID,
	}}
	second := harness.Record{RecordEnvelope: harness.RecordEnvelope{
		ID: "01MINTEDEARLIER00000000000", Kind: harness.KindTaskSpawned, ConversationID: conv.ID,
	}}
	if err := store.AppendRecords(context.Background(), conv.ID, []harness.Record{first, second}); err != nil {
		t.Fatalf("AppendRecords: %v", err)
	}
	rt, err := harness.NewRuntime(engineConfig(mock.New("mock"), store, nil))
	if err != nil {
		t.Fatalf("NewRuntime: %v", err)
	}
	recs, err := rt.Records(context.Background(), conv.ID, first.ID)
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	if len(recs) != 1 || recs[0].ID != second.ID {
		t.Fatalf("Records after %s = %+v, want appended pre-minted record %s", first.ID, recs, second.ID)
	}
}

// telemetryProvider scripts lossless provider events by call number.
type telemetryProvider struct {
	calls   atomic.Int32
	respond func(int, func(llm.LLMEvent) error) ([]llm.Message, error)
}

func (p *telemetryProvider) Name() string { return "mock" }
func (p *telemetryProvider) Capabilities(string) llm.ProviderCapabilities {
	return llm.ProviderCapabilities{}
}
func (p *telemetryProvider) Stream(ctx context.Context, req llm.LLMRequest) llm.EventStream {
	return llm.Run(ctx, req, func(_ context.Context, _ llm.LLMRequest, emit func(llm.LLMEvent) error, _ map[string]string, _ func(int, map[string]string)) ([]llm.Message, error) {
		return p.respond(int(p.calls.Add(1)), emit)
	})
}

func telemetryUsage(call int) pi.Usage {
	return pi.Usage{
		InputTokens: 100 + call, CacheReadTokens: 200 + call, CacheWriteTokens: 300 + call,
		OutputTokens: 400 + call, ThinkingTokens: 500 + call, PromptTokens: 600 + call,
	}
}

func emitTelemetryUsage(emit func(llm.LLMEvent) error, usage pi.Usage) error {
	return emit(llm.UsageEvent{
		InputTokens: usage.InputTokens, CacheReadTokens: usage.CacheReadTokens, CacheWriteTokens: usage.CacheWriteTokens,
		OutputTokens: usage.OutputTokens, ThinkingTokens: usage.ThinkingTokens, PromptTokens: usage.PromptTokens,
	})
}

func emitTelemetryText(emit func(llm.LLMEvent) error, text string, usage pi.Usage) error {
	if text != "" {
		if err := emit(llm.TextDeltaEvent{Delta: text}); err != nil {
			return err
		}
	}
	if err := emitTelemetryUsage(emit, usage); err != nil {
		return err
	}
	return emit(llm.MessageEndEvent{StopReason: llm.StopReasonStop})
}

func telemetryTextMessage(text string) []llm.Message {
	return []llm.Message{{Role: "assistant", Content: llm.TextContent{Text: text}}}
}

func dispatchTelemetryPrompt(t *testing.T, rt *harness.Runtime, message harness.DispatchMessage) (harness.DispatchResult, harness.SettledPayload, []harness.Record) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	res, err := rt.Dispatch(ctx, harness.Dispatch{Agent: "support", Instance: "acme", Message: message})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	settled, err := rt.Wait(ctx, res.SubmissionID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	recs, err := rt.Records(ctx, res.ConversationID, "")
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	return res, settled, recs
}

type durableTurnEnd struct {
	rec     harness.Record
	payload harness.TurnEndedPayload
}

func durableTurnEnds(t *testing.T, recs []harness.Record, submissionID string) []durableTurnEnd {
	t.Helper()
	var out []durableTurnEnd
	for _, rec := range recs {
		if rec.Kind != harness.KindTurnEnded || rec.SubmissionID != submissionID {
			continue
		}
		var p harness.TurnEndedPayload
		if err := rec.DecodePayload(&p); err != nil {
			t.Fatalf("decode turn_ended: %v", err)
		}
		out = append(out, durableTurnEnd{rec: rec, payload: p})
	}
	return out
}

func assertTurnStarted(t *testing.T, recs []harness.Record, ended durableTurnEnd, turn int) {
	t.Helper()
	for _, rec := range recs {
		if rec.Kind != harness.KindTurnStarted || rec.TurnID != ended.rec.TurnID {
			continue
		}
		var p harness.TurnStartedPayload
		if err := rec.DecodePayload(&p); err != nil {
			t.Fatalf("decode turn_started: %v", err)
		}
		if p.Turn != turn || rec.AttemptID != ended.rec.AttemptID || rec.Time.IsZero() || ended.rec.Time.Before(rec.Time) {
			t.Fatalf("turn_started = %+v / envelope %+v, ended envelope %+v", p, rec.RecordEnvelope, ended.rec.RecordEnvelope)
		}
		return
	}
	t.Fatalf("no turn_started matches turnId %s", ended.rec.TurnID)
}

func assertTurnMetadata(t *testing.T, got durableTurnEnd, turn int, usage pi.Usage, stop llm.StopReason) {
	t.Helper()
	if got.rec.TurnID == "" || got.rec.AttemptID == "" || got.rec.Time.IsZero() {
		t.Fatalf("turn_ended envelope = %+v, want turn/attempt/time", got.rec.RecordEnvelope)
	}
	p := got.payload
	if p.Turn != turn || p.Provider != "mock" || p.Model != "test-model" || p.StopReason != stop {
		t.Fatalf("turn_ended payload = %+v, want turn %d, mock/test-model, stop %q", p, turn, stop)
	}
	if p.Usage == nil || *p.Usage != usage {
		t.Fatalf("turn_ended usage = %+v, want %+v", p.Usage, usage)
	}
}

func TestCanonicalTurnsIncludeEmptyFailedAndToolOnlyTurns(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			if err := emitTelemetryUsage(emit, telemetryUsage(call)); err != nil {
				return nil, err
			}
			return nil, emit(llm.MessageEndEvent{StopReason: llm.StopReasonStop})
		}}
		rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
		res, settled, recs := dispatchTelemetryPrompt(t, rt, harness.UserMessage("empty please"))
		if settled.Status != harness.SettledSucceeded {
			t.Fatalf("settled = %+v, want success", settled)
		}
		ends := durableTurnEnds(t, recs, res.SubmissionID)
		if len(ends) != 1 {
			t.Fatalf("turn_ended records = %d, want 1", len(ends))
		}
		assertTurnMetadata(t, ends[0], 1, telemetryUsage(1), llm.StopReasonStop)
		assertTurnStarted(t, recs, ends[0], 1)
		if countKind(recs, harness.KindAssistantMessageCompleted) != 0 {
			t.Fatal("empty turn unexpectedly authored an assistant message")
		}
	})

	t.Run("failed and retried attempts", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			usage := telemetryUsage(call)
			if call == 1 {
				if err := emitTelemetryUsage(emit, usage); err != nil {
					return nil, err
				}
				return nil, errors.New("upstream 503")
			}
			if err := emitTelemetryText(emit, "recovered", usage); err != nil {
				return nil, err
			}
			return telemetryTextMessage("recovered"), nil
		}}
		rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
		res, settled, recs := dispatchTelemetryPrompt(t, rt, harness.UserMessage("retry please"))
		if settled.Status != harness.SettledSucceeded {
			t.Fatalf("settled = %+v, want success after retry", settled)
		}
		ends := durableTurnEnds(t, recs, res.SubmissionID)
		if len(ends) != 2 || ends[0].rec.AttemptID == ends[1].rec.AttemptID {
			t.Fatalf("turn ends = %+v, want two attempts", ends)
		}
		assertTurnMetadata(t, ends[0], 1, telemetryUsage(1), llm.StopReasonUnknown)
		assertTurnMetadata(t, ends[1], 1, telemetryUsage(2), llm.StopReasonStop)
		assertTurnStarted(t, recs, ends[0], 1)
		assertTurnStarted(t, recs, ends[1], 1)
	})

	t.Run("Tool only", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			usage := telemetryUsage(call)
			if call == 1 {
				tc := llm.ToolCallContent{CallID: "weather-1", ToolName: "get_weather", Args: json.RawMessage(`{"city":"Berlin"}`)}
				if err := emit(llm.ToolCallEndEvent{CallID: tc.CallID, ToolName: tc.ToolName, Args: tc.Args}); err != nil {
					return nil, err
				}
				if err := emitTelemetryUsage(emit, usage); err != nil {
					return nil, err
				}
				if err := emit(llm.MessageEndEvent{StopReason: llm.StopReasonToolUse}); err != nil {
					return nil, err
				}
				return []llm.Message{{Role: "assistant", Content: tc}}, nil
			}
			if err := emitTelemetryText(emit, "sunny", usage); err != nil {
				return nil, err
			}
			return telemetryTextMessage("sunny"), nil
		}}
		rt := newTestRuntimeWithTools(t, provider)
		res, settled, recs := dispatchTelemetryPrompt(t, rt, harness.UserMessage("weather?"))
		if settled.Status != harness.SettledSucceeded {
			t.Fatalf("settled = %+v, want success", settled)
		}
		ends := durableTurnEnds(t, recs, res.SubmissionID)
		if len(ends) != 2 {
			t.Fatalf("turn_ended records = %d, want Tool-only and final turns", len(ends))
		}
		assertTurnMetadata(t, ends[0], 1, telemetryUsage(1), llm.StopReasonToolUse)
		assertTurnMetadata(t, ends[1], 2, telemetryUsage(2), llm.StopReasonStop)
		assertTurnStarted(t, recs, ends[0], 1)
		assertTurnStarted(t, recs, ends[1], 2)
		for _, rec := range recs {
			if (rec.Kind == harness.KindAssistantToolCall || rec.Kind == harness.KindToolOutcome) && rec.TurnID != ends[0].rec.TurnID {
				t.Fatalf("%s turnId = %q, want Tool-only turn %q", rec.Kind, rec.TurnID, ends[0].rec.TurnID)
			}
		}
	})

	t.Run("overflow retry and compaction", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			usage := telemetryUsage(call)
			switch call {
			case 1:
				text := strings.Repeat(longAnswer, 4)
				return telemetryTextMessage(text), emitTelemetryText(emit, text, usage)
			case 2:
				if err := emitTelemetryUsage(emit, usage); err != nil {
					return nil, err
				}
				return nil, overflowErr
			case 3:
				return telemetryTextMessage("compact summary"), emitTelemetryText(emit, "compact summary", usage)
			default:
				return telemetryTextMessage("done after compaction"), emitTelemetryText(emit, "done after compaction", usage)
			}
		}}
		rt, _ := recoveryRuntime(t, provider, 0)
		_, first, _ := dispatchTelemetryPrompt(t, rt, harness.UserMessage("plan the migration"))
		if first.Status != harness.SettledSucceeded {
			t.Fatalf("first settled = %+v", first)
		}
		res, settled, recs := dispatchTelemetryPrompt(t, rt, harness.UserMessage("now execute it"))
		if settled.Status != harness.SettledSucceeded {
			t.Fatalf("settled = %+v, want compact-and-retry success", settled)
		}
		ends := durableTurnEnds(t, recs, res.SubmissionID)
		if len(ends) != 2 || ends[0].rec.AttemptID != ends[1].rec.AttemptID || ends[0].rec.TurnID == ends[1].rec.TurnID {
			t.Fatalf("turn ends = %+v, failed and retried turns need one attempt and distinct turns", ends)
		}
		assertTurnMetadata(t, ends[0], 1, telemetryUsage(2), llm.StopReasonUnknown)
		assertTurnMetadata(t, ends[1], 1, telemetryUsage(4), llm.StopReasonStop)
		var compactions int
		for _, rec := range recs {
			if rec.Kind != harness.KindCompaction || rec.SubmissionID != res.SubmissionID {
				continue
			}
			compactions++
			var p harness.CompactionPayload
			if err := rec.DecodePayload(&p); err != nil {
				t.Fatalf("decode compaction: %v", err)
			}
			if p.Usage == nil || *p.Usage != telemetryUsage(3) || rec.AttemptID != ends[0].rec.AttemptID || rec.TurnID != ends[0].rec.TurnID {
				t.Fatalf("compaction = %+v / envelope %+v, want attributable usage %+v", p, rec.RecordEnvelope, telemetryUsage(3))
			}
		}
		if compactions != 1 {
			t.Fatalf("compaction records = %d, want 1", compactions)
		}
	})
}

func TestStructuredSettlementResultIsPreserved(t *testing.T) {
	provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
		text := "not JSON"
		if call > 1 {
			text = `{"severity":"high","component":"auth"}`
		}
		if err := emitTelemetryText(emit, text, telemetryUsage(call)); err != nil {
			return nil, err
		}
		return telemetryTextMessage(text), nil
	}}
	rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
	res, settled, recs := dispatchTelemetryPrompt(t, rt, harness.DispatchMessage{
		Kind: harness.InboundUser, Body: "triage", ResultSchema: json.RawMessage(severitySchema),
	})
	if settled.Status != harness.SettledSucceeded || string(settled.Result) != `{"severity":"high","component":"auth"}` {
		t.Fatalf("settled = %+v, want preserved structured result", settled)
	}
	ends := durableTurnEnds(t, recs, res.SubmissionID)
	if len(ends) != 2 || ends[0].rec.AttemptID != ends[1].rec.AttemptID || ends[0].rec.TurnID == ends[1].rec.TurnID {
		t.Fatalf("corrective turn ends = %+v, want two turns in one attempt", ends)
	}
	assertTurnMetadata(t, ends[0], 1, telemetryUsage(1), llm.StopReasonStop)
	assertTurnMetadata(t, ends[1], 1, telemetryUsage(2), llm.StopReasonStop)
	for _, rec := range recs {
		if rec.Kind != harness.KindSubmissionSettled || rec.SubmissionID != res.SubmissionID {
			continue
		}
		var p harness.SettledPayload
		if err := rec.DecodePayload(&p); err != nil {
			t.Fatalf("decode settled: %v", err)
		}
		if string(p.Result) != string(settled.Result) {
			t.Fatalf("settled record result = %s, Wait result = %s", p.Result, settled.Result)
		}
		return
	}
	t.Fatal("submission_settled record not found")
}

func budgetInt(v int) *int { return &v }

func budgetUsage(tokens int) pi.Usage { return pi.Usage{InputTokens: tokens} }

func budgetFullUsage() *pi.Usage {
	return &pi.Usage{InputTokens: 1, CacheReadTokens: 1, CacheWriteTokens: 1, OutputTokens: 1, ThinkingTokens: 1, PromptTokens: 100}
}

func dispatchBudgetPrompt(t *testing.T, rt *harness.Runtime, message harness.DispatchMessage, budget harness.ExecutionBudget) (harness.DispatchResult, harness.SettledPayload, []harness.Record) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	res, err := rt.Dispatch(ctx, harness.Dispatch{
		Agent: "support", Instance: "acme", Message: message, ExecutionBudget: budget,
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	settled, err := rt.Wait(ctx, res.SubmissionID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	recs, err := rt.Records(ctx, res.ConversationID, "")
	if err != nil {
		t.Fatalf("Records: %v", err)
	}
	return res, settled, recs
}

func assertBudgetFailure(t *testing.T, settled harness.SettledPayload, code harness.SettledErrorCode, field string, limit int, observed *int, unknownObserved bool) {
	t.Helper()
	if settled.Status != harness.SettledFailed || settled.ErrorCode != code {
		t.Fatalf("settled = %+v, want failed/%s", settled, code)
	}
	if len(settled.Result) != 0 {
		t.Fatalf("budget failure returned structured result %s", settled.Result)
	}
	if settled.Metadata == nil {
		t.Fatal("budget failure has no metadata")
	}
	got := *settled.Metadata
	if got.Field != field || got.Limit != limit {
		t.Fatalf("budget metadata = %+v, want field %s limit %d", got, field, limit)
	}
	switch {
	case unknownObserved:
		if got.Observed != nil {
			t.Fatalf("observed = %d, want null for unavailable usage", *got.Observed)
		}
	case observed != nil:
		if got.Observed == nil || *got.Observed != *observed {
			t.Fatalf("observed = %v, want %d", got.Observed, *observed)
		}
	default:
		if got.Observed == nil || *got.Observed < limit {
			t.Fatalf("observed = %v, want measured duration >= %d", got.Observed, limit)
		}
	}
}

type budgetBlockingProvider struct{ calls atomic.Int64 }

func (*budgetBlockingProvider) Name() string { return "mock" }
func (*budgetBlockingProvider) Capabilities(string) llm.ProviderCapabilities {
	return llm.ProviderCapabilities{}
}
func (p *budgetBlockingProvider) Stream(ctx context.Context, req llm.LLMRequest) llm.EventStream {
	return llm.Run(ctx, req, func(ctx context.Context, _ llm.LLMRequest, _ func(llm.LLMEvent) error, _ map[string]string, _ func(int, map[string]string)) ([]llm.Message, error) {
		p.calls.Add(1)
		<-ctx.Done()
		// Providers do not have to preserve cancellation causes. Duration
		// settlement must retain its budget code even for a plain ctx.Err.
		return nil, ctx.Err()
	})
}

func TestExecutionBudgetBoundaries(t *testing.T) {
	textWithUsage := func(text string, usage *pi.Usage) *telemetryProvider {
		return &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			if usage != nil {
				if err := emitTelemetryUsage(emit, *usage); err != nil {
					return nil, err
				}
			}
			if err := emit(llm.TextDeltaEvent{Delta: text}); err != nil {
				return nil, err
			}
			if err := emit(llm.MessageEndEvent{StopReason: llm.StopReasonStop}); err != nil {
				return nil, err
			}
			return telemetryTextMessage(text), nil
		}}
	}
	toolThenText := func(repeatTool bool) *telemetryProvider {
		return &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			if call == 1 || repeatTool {
				tc := llm.ToolCallContent{CallID: fmt.Sprintf("budget-tool-%d", call), ToolName: "get_weather", Args: json.RawMessage(`{"city":"Berlin"}`)}
				if err := emit(llm.ToolCallEndEvent{CallID: tc.CallID, ToolName: tc.ToolName, Args: tc.Args}); err != nil {
					return nil, err
				}
				if err := emitTelemetryUsage(emit, budgetUsage(1)); err != nil {
					return nil, err
				}
				if err := emit(llm.MessageEndEvent{StopReason: llm.StopReasonToolUse}); err != nil {
					return nil, err
				}
				return []llm.Message{{Role: "assistant", Content: tc}}, nil
			}
			if err := emitTelemetryText(emit, "done", budgetUsage(1)); err != nil {
				return nil, err
			}
			return telemetryTextMessage("done"), nil
		}}
	}
	failingWeatherTool := pi.NewTool(pi.Tool[struct {
		City string `json:"city"`
	}]{
		Name: "get_weather",
		Execute: func(ctx context.Context, params struct {
			City string `json:"city"`
		}) (pi.ToolResult, error) {
			return pi.ToolResult{}, errors.New("weather unavailable")
		},
	})
	terminalWeatherTool := func(terminate, suspend bool) pi.RegisteredTool {
		return pi.NewTool(pi.Tool[struct {
			City string `json:"city"`
		}]{
			Name: "get_weather",
			Execute: func(ctx context.Context, params struct {
				City string `json:"city"`
			}) (pi.ToolResult, error) {
				return pi.ToolResult{Content: "done", Terminate: terminate, Suspend: suspend}, nil
			},
		})
	}

	tests := []struct {
		name             string
		budget           harness.ExecutionBudget
		provider         llm.LLMProvider
		tools            []pi.RegisteredTool
		message          harness.DispatchMessage
		pendingAge       time.Duration
		wantCode         harness.SettledErrorCode
		wantField        string
		wantLimit        int
		wantObserved     *int
		unknownObserved  bool
		wantCalls        int
		wantTurns        int
		wantToolCalls    int
		wantToolOutcomes int
		wantAssistant    bool
		wantResult       string
	}{
		{
			name: "exact turn limit succeeds", budget: harness.ExecutionBudget{MaxTurns: budgetInt(2)},
			provider: toolThenText(false), tools: []pi.RegisteredTool{weatherTool()},
			wantCalls: 2, wantTurns: 2, wantToolCalls: 1, wantToolOutcomes: 1, wantAssistant: true,
		},
		{
			name: "additional turn fails before model work", budget: harness.ExecutionBudget{MaxTurns: budgetInt(1)},
			provider: toolThenText(false), tools: []pi.RegisteredTool{weatherTool()},
			wantCode: harness.SettledErrBudgetTurns, wantField: "maxTurns", wantLimit: 1, wantObserved: budgetInt(2),
			wantCalls: 1, wantTurns: 1, wantToolCalls: 1, wantToolOutcomes: 1,
		},
		{
			name: "exact Tool limit succeeds", budget: harness.ExecutionBudget{MaxToolCalls: budgetInt(1)},
			provider: toolThenText(false), tools: []pi.RegisteredTool{weatherTool()},
			wantCalls: 2, wantTurns: 2, wantToolCalls: 1, wantToolOutcomes: 1, wantAssistant: true,
		},
		{
			name: "failed Tool counts and additional Tool fails", budget: harness.ExecutionBudget{MaxToolCalls: budgetInt(1)},
			provider: toolThenText(true), tools: []pi.RegisteredTool{failingWeatherTool},
			wantCode: harness.SettledErrBudgetToolCalls, wantField: "maxToolCalls", wantLimit: 1, wantObserved: budgetInt(2),
			wantCalls: 2, wantTurns: 2, wantToolCalls: 1, wantToolOutcomes: 1,
		},
		{
			name: "exact turn limit allows terminating Tool", budget: harness.ExecutionBudget{MaxTurns: budgetInt(1)},
			provider: toolThenText(false), tools: []pi.RegisteredTool{terminalWeatherTool(true, false)},
			wantCalls: 1, wantTurns: 1, wantToolCalls: 1, wantToolOutcomes: 1,
		},
		{
			name: "exact turn limit allows bare suspension", budget: harness.ExecutionBudget{MaxTurns: budgetInt(1)},
			provider: toolThenText(false), tools: []pi.RegisteredTool{terminalWeatherTool(false, true)},
			wantCalls: 1, wantTurns: 1, wantToolCalls: 1, wantToolOutcomes: 1,
		},
		{
			name: "exact token limit preserves successful structured result", budget: harness.ExecutionBudget{MaxTokens: budgetInt(5)},
			provider:  textWithUsage(`{"severity":"high","component":"auth"}`, budgetFullUsage()),
			message:   harness.DispatchMessage{Kind: harness.InboundUser, Body: "triage", ResultSchema: json.RawMessage(severitySchema)},
			wantCalls: 1, wantTurns: 1, wantAssistant: true, wantResult: `{"severity":"high","component":"auth"}`,
		},
		{
			name: "crossing token limit preserves partial output without result", budget: harness.ExecutionBudget{MaxTokens: budgetInt(4)},
			provider: textWithUsage(`{"severity":"high","component":"auth"}`, budgetFullUsage()),
			message:  harness.DispatchMessage{Kind: harness.InboundUser, Body: "triage", ResultSchema: json.RawMessage(severitySchema)},
			wantCode: harness.SettledErrBudgetTokens, wantField: "maxTokens", wantLimit: 4, wantObserved: budgetInt(5),
			wantCalls: 1, wantTurns: 1, wantAssistant: true,
		},
		{
			name: "unavailable token usage fails closed", budget: harness.ExecutionBudget{MaxTokens: budgetInt(5)},
			provider: textWithUsage("partial answer", nil),
			wantCode: harness.SettledErrBudgetUnavailableTokens, wantField: "maxTokens", wantLimit: 5, unknownObserved: true,
			wantCalls: 1, wantTurns: 1, wantAssistant: true,
		},
		{
			name: "work within duration limit succeeds", budget: harness.ExecutionBudget{MaxDurationSeconds: budgetInt(1)},
			provider:  textWithUsage("fast", func() *pi.Usage { u := budgetUsage(1); return &u }()),
			wantCalls: 1, wantTurns: 1, wantAssistant: true,
		},
		{
			name: "duration cancels in-flight model call", budget: harness.ExecutionBudget{MaxDurationSeconds: budgetInt(1)},
			provider: &budgetBlockingProvider{},
			wantCode: harness.SettledErrBudgetDuration, wantField: "maxDurationSeconds", wantLimit: 1,
			wantCalls: 1, wantTurns: 1,
		},
		{
			name: "pending queue time excluded from duration", budget: harness.ExecutionBudget{MaxDurationSeconds: budgetInt(1)},
			provider: textWithUsage("dequeued", func() *pi.Usage { u := budgetUsage(1); return &u }()), pendingAge: 2 * time.Hour,
			wantCalls: 1, wantTurns: 1, wantAssistant: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			store := memory.New()
			rt := startRuntime(t, engineConfig(tc.provider, store, func(cfg *harness.AgentRuntimeConfig) {
				cfg.Tools = tc.tools
				cfg.SubmissionTimeout = 3 * time.Hour
			}))
			message := tc.message
			if message.Kind == "" {
				message = harness.UserMessage("budget test")
			}
			var res harness.DispatchResult
			var settled harness.SettledPayload
			var recs []harness.Record
			if tc.pendingAge > 0 {
				ctx := context.Background()
				conv, _, err := store.EnsureConversation(ctx, harness.Conversation{
					ID: "01A0BUDGETCONV000000000000", CreatedAt: time.Now().Add(-tc.pendingAge),
					Key: harness.SessionKey{Agent: "support", Instance: "acme", Session: "default"},
				})
				if err != nil {
					t.Fatalf("EnsureConversation: %v", err)
				}
				sub, err := store.AdmitSubmission(ctx, harness.Submission{
					ID: "01A0BUDGETSUB0000000000000", SessionKey: conv.Key, ConversationID: conv.ID,
					Status: harness.StatusQueued, Input: message, ExecutionBudget: tc.budget,
					CreatedAt: time.Now().Add(-tc.pendingAge),
				})
				if err != nil {
					t.Fatalf("AdmitSubmission: %v", err)
				}
				settled, err = rt.Wait(ctx, sub.ID)
				if err != nil {
					t.Fatalf("Wait: %v", err)
				}
				res = harness.DispatchResult{SubmissionID: sub.ID, ConversationID: conv.ID}
				recs, err = rt.Records(ctx, conv.ID, "")
				if err != nil {
					t.Fatalf("Records: %v", err)
				}
			} else {
				res, settled, recs = dispatchBudgetPrompt(t, rt, message, tc.budget)
			}

			if tc.wantCode == "" {
				if settled.Status != harness.SettledSucceeded {
					t.Fatalf("settled = %+v, want success at exact limit", settled)
				}
				if tc.wantResult != "" && string(settled.Result) != tc.wantResult {
					t.Fatalf("result = %s, want %s", settled.Result, tc.wantResult)
				}
			} else {
				assertBudgetFailure(t, settled, tc.wantCode, tc.wantField, tc.wantLimit, tc.wantObserved, tc.unknownObserved)
			}
			if got := countKind(recs, harness.KindTurnStarted); got != tc.wantTurns {
				t.Fatalf("turn_started = %d, want %d", got, tc.wantTurns)
			}
			if got := countKind(recs, harness.KindTurnEnded); got != tc.wantTurns {
				t.Fatalf("turn_ended = %d, want complete pairs %d", got, tc.wantTurns)
			}
			if got := countKind(recs, harness.KindAssistantToolCall); got != tc.wantToolCalls {
				t.Fatalf("assistant_tool_call = %d, want %d", got, tc.wantToolCalls)
			}
			if got := countKind(recs, harness.KindToolOutcome); got != tc.wantToolOutcomes {
				t.Fatalf("tool_outcome = %d, want %d", got, tc.wantToolOutcomes)
			}
			if got := countKind(recs, harness.KindAssistantMessageCompleted) > 0; got != tc.wantAssistant {
				t.Fatalf("partial assistant output present = %v, want %v", got, tc.wantAssistant)
			}
			var calls int
			switch p := tc.provider.(type) {
			case *telemetryProvider:
				calls = int(p.calls.Load())
			case *budgetBlockingProvider:
				calls = int(p.calls.Load())
			}
			if calls != tc.wantCalls {
				t.Fatalf("provider calls = %d, want %d", calls, tc.wantCalls)
			}
			for _, rec := range recs {
				if rec.Kind != harness.KindSubmissionSettled || rec.SubmissionID != res.SubmissionID {
					continue
				}
				var payload harness.SettledPayload
				if err := rec.DecodePayload(&payload); err != nil {
					t.Fatalf("DecodePayload: %v", err)
				}
				if len(payload.Result) != len(settled.Result) {
					t.Fatalf("canonical result = %s, Wait result = %s", payload.Result, settled.Result)
				}
			}
		})
	}
}

func TestExecutionBudgetCountsRetriesCorrectiveTurnsAndCompaction(t *testing.T) {
	t.Run("transient retry turn", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			if err := emitTelemetryUsage(emit, budgetUsage(1)); err != nil {
				return nil, err
			}
			if call == 1 {
				return nil, errors.New("upstream 503")
			}
			return telemetryTextMessage("unexpected retry"), emit(llm.MessageEndEvent{StopReason: llm.StopReasonStop})
		}}
		rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
		_, settled, recs := dispatchBudgetPrompt(t, rt, harness.UserMessage("retry"), harness.ExecutionBudget{MaxTurns: budgetInt(1)})
		assertBudgetFailure(t, settled, harness.SettledErrBudgetTurns, "maxTurns", 1, budgetInt(2), false)
		if provider.calls.Load() != 1 || countKind(recs, harness.KindTurnStarted) != 1 {
			t.Fatalf("retry started work beyond turn budget: calls=%d records=%d", provider.calls.Load(), countKind(recs, harness.KindTurnStarted))
		}
	})

	t.Run("tokens accumulate across transient retry", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			if err := emitTelemetryUsage(emit, budgetUsage(1)); err != nil {
				return nil, err
			}
			if call == 1 {
				return nil, errors.New("upstream 503")
			}
			if err := emit(llm.TextDeltaEvent{Delta: "too expensive"}); err != nil {
				return nil, err
			}
			return telemetryTextMessage("too expensive"), emit(llm.MessageEndEvent{StopReason: llm.StopReasonStop})
		}}
		rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
		_, settled, _ := dispatchBudgetPrompt(t, rt, harness.UserMessage("retry"), harness.ExecutionBudget{MaxTokens: budgetInt(1)})
		assertBudgetFailure(t, settled, harness.SettledErrBudgetTokens, "maxTokens", 1, budgetInt(2), false)
		if provider.calls.Load() != 2 {
			t.Fatalf("provider calls = %d, want failed call and checked retry", provider.calls.Load())
		}
	})

	t.Run("corrective turn beyond limit", func(t *testing.T) {
		provider := textProviderForBudgetCorrection()
		rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
		_, settled, recs := dispatchBudgetPrompt(t, rt, harness.DispatchMessage{
			Kind: harness.InboundUser, Body: "triage", ResultSchema: json.RawMessage(severitySchema),
		}, harness.ExecutionBudget{MaxTurns: budgetInt(1)})
		assertBudgetFailure(t, settled, harness.SettledErrBudgetTurns, "maxTurns", 1, budgetInt(2), false)
		if provider.calls.Load() != 1 || countKind(recs, harness.KindUserMessage) != 1 {
			t.Fatalf("corrective work started beyond budget: calls=%d user records=%d", provider.calls.Load(), countKind(recs, harness.KindUserMessage))
		}
	})

	t.Run("exact corrective turn limit succeeds", func(t *testing.T) {
		provider := textProviderForBudgetCorrection()
		rt := startRuntime(t, engineConfig(provider, memory.New(), nil))
		_, settled, _ := dispatchBudgetPrompt(t, rt, harness.DispatchMessage{
			Kind: harness.InboundUser, Body: "triage", ResultSchema: json.RawMessage(severitySchema),
		}, harness.ExecutionBudget{MaxTurns: budgetInt(2)})
		if settled.Status != harness.SettledSucceeded || string(settled.Result) != `{"severity":"high","component":"auth"}` {
			t.Fatalf("settled = %+v, want exact corrective-limit success", settled)
		}
	})

	t.Run("compaction model call", func(t *testing.T) {
		provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
			switch call {
			case 1:
				text := strings.Repeat(longAnswer, 4)
				return telemetryTextMessage(text), emitTelemetryText(emit, text, budgetUsage(1))
			case 2:
				if err := emitTelemetryUsage(emit, budgetUsage(1)); err != nil {
					return nil, err
				}
				return nil, overflowErr
			case 3:
				return telemetryTextMessage("compact summary"), emitTelemetryText(emit, "compact summary", budgetUsage(2))
			default:
				return telemetryTextMessage("must not run"), emitTelemetryText(emit, "must not run", budgetUsage(1))
			}
		}}
		rt, _ := recoveryRuntime(t, provider, 0)
		_, first, _ := dispatchTelemetryPrompt(t, rt, harness.UserMessage("plan the migration"))
		if first.Status != harness.SettledSucceeded {
			t.Fatalf("first settled = %+v", first)
		}
		_, settled, _ := dispatchBudgetPrompt(t, rt, harness.UserMessage("now execute it"), harness.ExecutionBudget{MaxTokens: budgetInt(2)})
		assertBudgetFailure(t, settled, harness.SettledErrBudgetTokens, "maxTokens", 2, budgetInt(3), false)
		if provider.calls.Load() != 3 {
			t.Fatalf("provider calls = %d, want overflow and compaction only after setup", provider.calls.Load())
		}
	})
}

func textProviderForBudgetCorrection() *telemetryProvider {
	return &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
		text := "not JSON"
		if call > 1 {
			text = `{"severity":"high","component":"auth"}`
		}
		if err := emitTelemetryText(emit, text, budgetUsage(1)); err != nil {
			return nil, err
		}
		return telemetryTextMessage(text), nil
	}}
}

func TestExecutionBudgetDurationIncludesInitialization(t *testing.T) {
	provider := mock.New("mock")
	rt := startRuntime(t, harness.Config{
		Agents: map[string]harness.AgentDefinition{
			"support": {Initialize: func(ctx context.Context, id harness.InstanceID, env harness.Env) (harness.AgentRuntimeConfig, error) {
				<-ctx.Done()
				return harness.AgentRuntimeConfig{}, context.Cause(ctx)
			}},
		},
		Store: memory.New(), ClaimInterval: 20 * time.Millisecond,
	})
	_, settled, _ := dispatchBudgetPrompt(t, rt, harness.UserMessage("slow bootstrap"), harness.ExecutionBudget{MaxDurationSeconds: budgetInt(1)})
	assertBudgetFailure(t, settled, harness.SettledErrBudgetDuration, "maxDurationSeconds", 1, nil, false)
	if provider.Called() != 0 {
		t.Fatalf("provider calls = %d, want no model work after initialization timeout", provider.Called())
	}
}

func TestExecutionBudgetRejectsNonPositiveDimensions(t *testing.T) {
	tests := []struct {
		name   string
		budget harness.ExecutionBudget
	}{
		{name: "zero turns", budget: harness.ExecutionBudget{MaxTurns: budgetInt(0)}},
		{name: "negative turns", budget: harness.ExecutionBudget{MaxTurns: budgetInt(-1)}},
		{name: "zero Tools", budget: harness.ExecutionBudget{MaxToolCalls: budgetInt(0)}},
		{name: "negative duration", budget: harness.ExecutionBudget{MaxDurationSeconds: budgetInt(-1)}},
		{name: "zero tokens", budget: harness.ExecutionBudget{MaxTokens: budgetInt(0)}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rt, err := harness.NewRuntime(engineConfig(mock.New("mock"), memory.New(), nil))
			if err != nil {
				t.Fatalf("NewRuntime: %v", err)
			}
			_, err = rt.Dispatch(context.Background(), harness.Dispatch{
				Agent: "support", Instance: "acme", Message: harness.UserMessage("invalid"), ExecutionBudget: tc.budget,
			})
			if !errors.Is(err, harness.ErrInvalidDispatch) {
				t.Fatalf("Dispatch error = %v, want ErrInvalidDispatch", err)
			}
		})
	}
}

// waitForRecordKind polls until a record of the given kind is durable in the
// conversation.
func waitForRecordKind(t *testing.T, store harness.Store, conversationID string, kind harness.RecordKind) {
	t.Helper()
	waitFor(t, func() bool {
		recs, err := store.ReadRecords(context.Background(), conversationID, "")
		return err == nil && countKind(recs, kind) > 0
	}, fmt.Sprintf("conversation %s never grew a %s record", conversationID, kind))
}

// waitFor polls cond until it holds, failing the test after 10s.
func waitFor(t *testing.T, cond func() bool, failMsg string) {
	t.Helper()
	deadline := time.After(10 * time.Second)
	for {
		if cond() {
			return
		}
		select {
		case <-deadline:
			t.Fatal(failMsg)
		case <-time.After(10 * time.Millisecond):
		}
	}
}

// A submission outlives the deployment that admitted it. When its agent is
// no longer registered, the run settles failed instead of calling a nil
// Initialize and crashing the process on every restart.
func TestSubmissionForRemovedAgentSettlesFailed(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	_, sub := seededSubmission(t, store, "hello after redeploy")

	cfg := engineConfig(provider, store, nil)
	cfg.Agents = map[string]harness.AgentDefinition{"renamed": cfg.Agents["support"]}
	rt := startRuntime(t, cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	settled, err := rt.Wait(ctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledFailed || settled.ErrorCode != harness.SettledErrRunFailed {
		t.Fatalf("settled = %+v, want failed with %s", settled, harness.SettledErrRunFailed)
	}
	if !strings.Contains(settled.Error, `unknown agent: "support"`) {
		t.Fatalf("settled error = %q, want it to name the unknown agent", settled.Error)
	}
	if provider.Called() != 0 {
		t.Fatalf("provider calls = %d, want 0", provider.Called())
	}
}

// finalizeFailStore fails FinalizeSettlement a fixed number of times, the
// store blip that leaves a row terminalizing after its outcome is known.
type finalizeFailStore struct {
	harness.Store
	failures atomic.Int32
}

func (s *finalizeFailStore) FinalizeSettlement(ctx context.Context, submissionID string) error {
	if s.failures.Add(-1) >= 0 {
		return errors.New("store unavailable")
	}
	return s.Store.FinalizeSettlement(ctx, submissionID)
}

// A settlement that fails after its reservation must be completed by the
// running process with the run's real outcome, not left terminalizing until
// the next restart.
func TestSettlementFailedAfterReserveIsRetried(t *testing.T) {
	t.Parallel()
	store := &finalizeFailStore{Store: memory.New()}
	store.failures.Store(2)
	provider := mock.New("mock")
	provider.OnAny().RespondText("the answer").Add()
	_, sub := seededSubmission(t, store, "hello")

	rt := startRuntime(t, engineConfig(provider, store, nil))
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	settled, err := rt.Wait(ctx, sub.ID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want succeeded", settled)
	}
	if n := len(settledRecords(t, rt, sub.ConversationID, sub.ID)); n != 1 {
		t.Fatalf("settled records = %d, want exactly 1", n)
	}
	if provider.Called() != 1 {
		t.Fatalf("provider calls = %d, want 1 (the run is not repeated)", provider.Called())
	}
}

func TestDispatchRefusesAResultSchemaThatDoesNotCompile(t *testing.T) {
	t.Parallel()
	provider := mock.New("mock")
	rt := startRuntime(t, engineConfig(provider, memory.New(), nil))

	_, err := rt.Dispatch(context.Background(), harness.Dispatch{
		Agent: "support", Instance: "acme",
		Message: harness.DispatchMessage{Kind: harness.InboundUser, Body: "triage", ResultSchema: json.RawMessage(`{"type":"no-such-type"}`)},
	})

	if !errors.Is(err, harness.ErrInvalidDispatch) {
		t.Fatalf("Dispatch with an invalid result schema error = %v, want ErrInvalidDispatch", err)
	}
	if provider.Called() != 0 {
		t.Fatalf("provider calls = %d, want 0 (refused at admission)", provider.Called())
	}
}

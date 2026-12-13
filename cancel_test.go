package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	pi "github.com/dev-resolute/resolute-agent-core-go"
	llm "github.com/dev-resolute/resolute-llm-go"
	"github.com/dev-resolute/resolute-llm-go/mock"

	harness "github.com/dev-resolute/resolute-harness-go"
	"github.com/dev-resolute/resolute-harness-go/memory"
)

func TestRuntimeCancelQueuedAndRunning(t *testing.T) {
	t.Parallel()
	t.Run("queued", func(t *testing.T) {
		t.Parallel()
		forEachStore(t, func(t *testing.T, store harness.Store) {
			provider := mock.New("mock")
			rt, err := harness.NewRuntime(engineConfig(provider, store, nil))
			if err != nil {
				t.Fatalf("NewRuntime: %v", err)
			}
			res, err := rt.Dispatch(context.Background(), harness.Dispatch{
				Agent: "support", Instance: "acme", Message: harness.UserMessage("queued"),
			})
			if err != nil {
				t.Fatalf("Dispatch: %v", err)
			}
			cancelResult, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID})
			if err != nil {
				t.Fatalf("Cancel: %v", err)
			}
			if cancelResult.SubmissionID != res.SubmissionID || cancelResult.Status != harness.StatusSettled {
				t.Errorf("Cancel result = %+v, want settled submission %s", cancelResult, res.SubmissionID)
			}
			assertOperatorCancelled(t, rt, store, res)
			if err := rt.Start(context.Background()); err != nil {
				t.Fatalf("Start: %v", err)
			}
			t.Cleanup(func() {
				if err := rt.Close(); err != nil {
					t.Errorf("Close: %v", err)
				}
			})
			time.Sleep(50 * time.Millisecond)
			if n := provider.Called(); n != 0 {
				t.Errorf("provider calls = %d, want 0 after cancelled submission recovery", n)
			}
			if n := len(settledRecords(t, rt, res.ConversationID, res.SubmissionID)); n != 1 {
				t.Errorf("settled records = %d, want exactly 1", n)
			}
		})
	})

	t.Run("recover flagged running", func(t *testing.T) {
		t.Parallel()
		forEachStore(t, func(t *testing.T, store harness.Store) {
			provider := mock.New("mock")
			conv, sub := seededSubmission(t, store, "cancelled before recovery")
			claimed := claimSeeded(t, store, sub)
			const turnID = "01A0SEEDTURN000000CANCEL0"
			turnStart := seedRecord("01A0SEEDREC0000000CANCEL00", harness.KindTurnStarted,
				conv.ID, sub.SessionKey.Session, sub.ID, claimed.AttemptID, &harness.TurnStartedPayload{Turn: 1})
			turnStart.TurnID = turnID
			if err := store.AppendRecords(context.Background(), conv.ID, []harness.Record{turnStart}); err != nil {
				t.Fatalf("AppendRecords(turn_started): %v", err)
			}
			rt, err := harness.NewRuntime(engineConfig(provider, store, nil))
			if err != nil {
				t.Fatalf("NewRuntime: %v", err)
			}
			if _, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: sub.ID}); err != nil {
				t.Fatalf("Cancel: %v", err)
			}
			if err := rt.Start(context.Background()); err != nil {
				t.Fatalf("Start: %v", err)
			}
			t.Cleanup(func() {
				if err := rt.Close(); err != nil {
					t.Errorf("Close: %v", err)
				}
			})
			assertOperatorCancelled(t, rt, store, harness.DispatchResult{
				SubmissionID: sub.ID, ConversationID: sub.ConversationID,
			})
			if n := provider.Called(); n != 0 {
				t.Errorf("provider calls = %d, want no requeued attempt after operator cancellation", n)
			}
			starts, ends := turnLifecycleCounts(mustRecords(t, rt, conv.ID), turnID)
			if starts != 1 || ends != 1 {
				t.Errorf("turn lifecycle = %d starts/%d ends, want a durable pair", starts, ends)
			}
		})
	})

	t.Run("running model", func(t *testing.T) {
		t.Parallel()
		forEachStore(t, func(t *testing.T, store harness.Store) {
			gate := make(chan struct{})
			provider := &scriptProvider{name: "mock", gates: []<-chan struct{}{gate}}
			rt := startRuntime(t, engineConfig(provider, store, nil))
			res, err := rt.Dispatch(context.Background(), harness.Dispatch{
				Agent: "support", Instance: "acme", Message: harness.UserMessage("running"),
			})
			if err != nil {
				t.Fatalf("Dispatch: %v", err)
			}
			waitForRequests(t, provider, 1)
			cancelResult, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID})
			if err != nil {
				t.Fatalf("Cancel: %v", err)
			}
			if cancelResult.Status != harness.StatusRunning {
				t.Errorf("Cancel result = %+v, want running while the active attempt winds down", cancelResult)
			}
			assertOperatorCancelled(t, rt, store, res)
			if n := len(provider.requests()); n != 1 {
				t.Errorf("provider calls = %d, want the interrupted call only", n)
			}
		})
	})

	t.Run("running tool", func(t *testing.T) {
		t.Parallel()
		forEachStore(t, func(t *testing.T, store harness.Store) {
			provider := &scriptProvider{name: "mock", script: [][]llm.LLMEvent{{
				llm.ToolCallEndEvent{CallID: "call-1", ToolName: "block", Args: json.RawMessage(`{}`)},
				llm.MessageEndEvent{StopReason: llm.StopReasonToolUse},
			}}}
			started := make(chan struct{})
			interrupted := make(chan struct{})
			var once sync.Once
			tool := pi.NewTool(pi.Tool[struct{}]{
				Name: "block", Description: "blocks until cancelled",
				Execute: func(ctx context.Context, _ struct{}) (pi.ToolResult, error) {
					close(started)
					<-ctx.Done()
					once.Do(func() { close(interrupted) })
					return pi.ToolResult{}, ctx.Err()
				},
			})
			rt := startRuntime(t, engineConfig(provider, store, func(cfg *harness.AgentRuntimeConfig) {
				cfg.Tools = []pi.RegisteredTool{tool}
			}))
			res, err := rt.Dispatch(context.Background(), harness.Dispatch{
				Agent: "support", Instance: "acme", Message: harness.UserMessage("run tool"),
			})
			if err != nil {
				t.Fatalf("Dispatch: %v", err)
			}
			select {
			case <-started:
			case <-time.After(10 * time.Second):
				t.Fatal("tool did not start")
			}
			if _, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID}); err != nil {
				t.Fatalf("Cancel: %v", err)
			}
			select {
			case <-interrupted:
			case <-time.After(10 * time.Second):
				t.Fatal("active tool context was not cancelled")
			}
			assertOperatorCancelled(t, rt, store, res)
			if n := len(provider.requests()); n != 1 {
				t.Errorf("provider calls = %d, want no post-cancellation model retry", n)
			}
		})
	})
}

func TestRuntimeCancelIsIdempotent(t *testing.T) {
	t.Parallel()
	store := memory.New()
	provider := mock.New("mock")
	rt, err := harness.NewRuntime(engineConfig(provider, store, nil))
	if err != nil {
		t.Fatalf("NewRuntime: %v", err)
	}
	res, err := rt.Dispatch(context.Background(), harness.Dispatch{
		Agent: "support", Instance: "acme", Message: harness.UserMessage("cancel twice"),
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	first, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID})
	if err != nil {
		t.Fatalf("first Cancel: %v", err)
	}
	second, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID})
	if err != nil {
		t.Fatalf("second Cancel: %v", err)
	}
	if first != second {
		t.Errorf("Cancel results differ: first %+v, second %+v", first, second)
	}
	assertOperatorCancelled(t, rt, store, res)
}

func TestBoundedTerminalCausesSurviveRetryAndRecovery(t *testing.T) {
	t.Parallel()
	codes := []harness.SettledErrorCode{
		harness.SettledErrCancelledByOperator,
		harness.SettledErrRogueLoopDetected,
		harness.SettledErrToolFailed,
		harness.SettledErrEgressDenied,
	}
	for _, code := range codes {
		t.Run(string(code), func(t *testing.T) {
			t.Parallel()
			store := memory.New()
			provider := mock.New("mock")
			conv, sub := seededSubmission(t, store, "recover bounded cause")
			claimed := claimSeeded(t, store, sub)
			payload := harness.SettledPayload{Status: harness.SettledFailed, Error: string(code), ErrorCode: code}
			rec := harness.Record{RecordEnvelope: harness.RecordEnvelope{
				ID: "01A0SEEDREC0000000000" + string(code), Kind: harness.KindSubmissionSettled,
				ConversationID: conv.ID, Session: sub.SessionKey.Session, SubmissionID: sub.ID,
				AttemptID: claimed.AttemptID, Time: time.Now(),
			}, Payload: mustJSON(t, payload)}
			if err := store.AppendRecords(context.Background(), conv.ID, []harness.Record{rec}); err != nil {
				t.Fatalf("AppendRecords: %v", err)
			}
			if err := store.ReserveSettlement(context.Background(), sub.ID, claimed.AttemptID); err != nil {
				t.Fatalf("ReserveSettlement: %v", err)
			}
			rt := startRuntime(t, engineConfig(provider, store, nil))
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			got, err := rt.Wait(ctx, sub.ID)
			if err != nil {
				t.Fatalf("Wait: %v", err)
			}
			if got.ErrorCode != code {
				t.Errorf("recovered ErrorCode = %q, want %q", got.ErrorCode, code)
			}
			if err := store.FinalizeSettlement(ctx, sub.ID); err != nil {
				t.Fatalf("FinalizeSettlement retry: %v", err)
			}
			if n := len(settledRecords(t, rt, conv.ID, sub.ID)); n != 1 {
				t.Errorf("settled records = %d, want exactly 1 after recovery retry", n)
			}
			if n := provider.Called(); n != 0 {
				t.Errorf("provider calls = %d, want finalize-only recovery", n)
			}
		})
	}
}

func TestInternalHTTPCancel(t *testing.T) {
	t.Parallel()
	store := memory.New()
	rt, err := harness.NewRuntime(engineConfig(mock.New("mock"), store, nil))
	if err != nil {
		t.Fatalf("NewRuntime: %v", err)
	}
	server := httptest.NewServer(rt.Handler())
	t.Cleanup(server.Close)
	var dispatched harness.DispatchResult
	postDispatch(t, server, "/agents/support/acme", `{"kind":"user","body":"queued"}`, http.StatusAccepted, &dispatched)

	for i := 0; i < 2; i++ {
		req, err := http.NewRequest(http.MethodPost, server.URL+"/internal/v1/submissions/"+dispatched.SubmissionID+"/cancel", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("Cancel request: %v", err)
		}
		var result harness.CancelResult
		err = json.NewDecoder(resp.Body).Decode(&result)
		resp.Body.Close()
		if err != nil {
			t.Fatalf("decode Cancel response: %v", err)
		}
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("Cancel status = %d, want 200", resp.StatusCode)
		}
		if result.Status != harness.StatusSettled || result.SubmissionID != dispatched.SubmissionID {
			t.Errorf("Cancel response = %+v, want settled %s", result, dispatched.SubmissionID)
		}
	}
	assertOperatorCancelled(t, rt, store, dispatched)

	req, err := http.NewRequest(http.MethodPost, server.URL+"/internal/v1/submissions/missing/cancel", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("missing Cancel request: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("missing Cancel status = %d, want 404", resp.StatusCode)
	}
}

func TestRuntimeCancelCompletionRaceUsesDurableCancellation(t *testing.T) {
	t.Parallel()
	forEachStore(t, func(t *testing.T, inner harness.Store) {
		store := &completionRaceStore{
			Store: inner, target: "completion-race", afterAttempt: make(chan struct{}), release: make(chan struct{}),
		}
		gate := make(chan struct{})
		provider := &scriptProvider{name: "mock", script: [][]llm.LLMEvent{textTurn("too late")}, gates: []<-chan struct{}{gate}}
		rt := startRuntime(t, engineConfig(provider, store, nil))
		res, err := rt.Dispatch(context.Background(), harness.Dispatch{
			Agent: "support", Instance: "acme", DispatchID: "completion-race", Message: harness.UserMessage("race completion"),
		})
		if err != nil {
			t.Fatalf("Dispatch: %v", err)
		}
		waitForRequests(t, provider, 1)
		close(gate)
		select {
		case <-store.afterAttempt:
		case <-time.After(2 * time.Second):
			t.Fatal("attempt completed without a post-attempt durable cancellation re-read")
		}
		if _, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID}); err != nil {
			t.Fatalf("Cancel: %v", err)
		}
		close(store.release)
		assertOperatorCancelled(t, rt, store, res)
	})
}

func TestRuntimeCancelPreservesEarlierRunErrBudget(t *testing.T) {
	t.Parallel()
	forEachStore(t, func(t *testing.T, inner harness.Store) {
		store := &completionRaceStore{
			Store: inner, target: "budget-cancel-race", afterAttempt: make(chan struct{}), release: make(chan struct{}),
		}
		provider := &scriptProvider{name: "mock", script: [][]llm.LLMEvent{{
			llm.ToolCallEndEvent{CallID: "budget-tool", ToolName: "get_weather", Args: json.RawMessage(`{"city":"Berlin"}`)},
			llm.MessageEndEvent{StopReason: llm.StopReasonToolUse},
		}}}
		rt := startRuntime(t, engineConfig(provider, store, func(cfg *harness.AgentRuntimeConfig) {
			cfg.Tools = []pi.RegisteredTool{weatherTool()}
		}))
		res, err := rt.Dispatch(context.Background(), harness.Dispatch{
			Agent: "support", Instance: "acme", DispatchID: "budget-cancel-race",
			Message:         harness.UserMessage("race a returned budget error"),
			ExecutionBudget: harness.ExecutionBudget{MaxTurns: budgetInt(1)},
		})
		if err != nil {
			t.Fatalf("Dispatch: %v", err)
		}
		select {
		case <-store.afterAttempt:
		case <-time.After(2 * time.Second):
			t.Fatal("budget attempt did not reach the post-attempt durable re-read")
		}
		if _, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID}); err != nil {
			t.Fatalf("Cancel: %v", err)
		}
		close(store.release)

		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		settled, err := rt.Wait(ctx, res.SubmissionID)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if settled.Status != harness.SettledFailed || settled.ErrorCode != harness.SettledErrBudgetTurns {
			t.Fatalf("settled = %+v, want earlier budget_exceeded_turns outcome", settled)
		}
		if settled.Metadata == nil || settled.Metadata.Field != "maxTurns" || settled.Metadata.Limit != 1 ||
			settled.Metadata.Observed == nil || *settled.Metadata.Observed != 2 {
			t.Errorf("budget metadata = %+v, want maxTurns limit 1 observed 2", settled.Metadata)
		}
		if n := len(settledRecords(t, rt, res.ConversationID, res.SubmissionID)); n != 1 {
			t.Errorf("settled records = %d, want exactly 1", n)
		}
	})
}

func TestRuntimeCancelPreservesFirstCancellationReason(t *testing.T) {
	t.Parallel()
	forEachStore(t, func(t *testing.T, store harness.Store) {
		gate := make(chan struct{})
		provider := &scriptProvider{name: "mock", gates: []<-chan struct{}{gate}}
		rt := startRuntime(t, engineConfig(provider, store, nil))
		res, err := rt.Dispatch(context.Background(), harness.Dispatch{
			Agent: "support", Instance: "acme", Message: harness.UserMessage("competing cancellation"),
		})
		if err != nil {
			t.Fatalf("Dispatch: %v", err)
		}
		waitForRequests(t, provider, 1)
		wasRunning, err := store.CancelSubmission(context.Background(), res.SubmissionID, "parent parent-1 settled")
		if err != nil || !wasRunning {
			t.Fatalf("parent CancelSubmission = (%v, %v), want (true, nil)", wasRunning, err)
		}
		if _, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID}); err != nil {
			t.Fatalf("operator Cancel: %v", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		settled, err := rt.Wait(ctx, res.SubmissionID)
		if err != nil {
			t.Fatalf("Wait: %v", err)
		}
		if settled.ErrorCode != harness.SettledErrCancelled || settled.Error != "cancelled: parent settled" {
			t.Errorf("settled = %+v, want first parent cancellation to win", settled)
		}
		if n := len(settledRecords(t, rt, res.ConversationID, res.SubmissionID)); n != 1 {
			t.Errorf("settled records = %d, want exactly 1", n)
		}
	})
}

// completionRaceStore pauses the coordinator's second GetSubmission, after
// drive completion and cancelRun(nil), until cancellation is durably flagged.
type completionRaceStore struct {
	harness.Store
	target       string
	reads        atomic.Int32
	afterAttempt chan struct{}
	release      chan struct{}
}

func (s *completionRaceStore) GetSubmission(ctx context.Context, id string) (harness.Submission, error) {
	if id == s.target && s.reads.Add(1) == 2 {
		close(s.afterAttempt)
		<-s.release
	}
	return s.Store.GetSubmission(ctx, id)
}

// cancelVisibilityStore pauses out-of-band cancellation after the row becomes
// settled but before Runtime.Cancel can append its canonical terminal record.
type cancelVisibilityStore struct {
	harness.Store
	cancelled chan struct{}
	release   chan struct{}
	cancelErr error
	once      sync.Once
}

func (s *cancelVisibilityStore) CancelSubmission(ctx context.Context, id, reason string) (bool, error) {
	wasRunning, err := s.Store.CancelSubmission(ctx, id, reason)
	if err == nil && !wasRunning {
		s.once.Do(func() {
			close(s.cancelled)
			<-s.release
		})
	}
	if err == nil && s.cancelErr != nil {
		err = s.cancelErr
	}
	return wasRunning, err
}

func TestRuntimeCancelWaitsForCanonicalSettlement(t *testing.T) {
	t.Parallel()
	store := &cancelVisibilityStore{Store: memory.New(), cancelled: make(chan struct{}), release: make(chan struct{})}
	rt, err := harness.NewRuntime(engineConfig(mock.New("mock"), store, nil))
	if err != nil {
		t.Fatalf("NewRuntime: %v", err)
	}
	res, err := rt.Dispatch(context.Background(), harness.Dispatch{
		Agent: "support", Instance: "acme", Message: harness.UserMessage("wait for record"),
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	cancelDone := make(chan error, 1)
	go func() {
		_, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID})
		cancelDone <- err
	}()
	<-store.cancelled
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	waitDone := make(chan error, 1)
	go func() {
		payload, err := rt.Wait(ctx, res.SubmissionID)
		if err == nil && payload.ErrorCode != harness.SettledErrCancelledByOperator {
			err = errors.New("unexpected terminal cause")
		}
		waitDone <- err
	}()
	select {
	case err := <-waitDone:
		t.Fatalf("Wait returned before canonical settlement landed: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	close(store.release)
	if err := <-cancelDone; err != nil {
		t.Fatalf("Cancel: %v", err)
	}
	if err := <-waitDone; err != nil {
		t.Fatalf("Wait: %v", err)
	}
}

func TestRuntimeCancelRepairsSettledRowOnRestart(t *testing.T) {
	t.Parallel()
	injected := errors.New("injected post-settlement store failure")
	forEachStore(t, func(t *testing.T, inner harness.Store) {
		store := &cancelVisibilityStore{
			Store: inner, cancelled: make(chan struct{}), release: make(chan struct{}), cancelErr: injected,
		}
		rt, err := harness.NewRuntime(engineConfig(mock.New("mock"), store, nil))
		if err != nil {
			t.Fatalf("NewRuntime: %v", err)
		}
		res, err := rt.Dispatch(context.Background(), harness.Dispatch{
			Agent: "support", Instance: "acme", Message: harness.UserMessage("crash after row settlement"),
		})
		if err != nil {
			t.Fatalf("Dispatch: %v", err)
		}
		cancelDone := make(chan error, 1)
		go func() {
			_, err := rt.Cancel(context.Background(), harness.CancelInput{SubmissionID: res.SubmissionID})
			cancelDone <- err
		}()
		<-store.cancelled
		close(store.release)
		if err := <-cancelDone; !errors.Is(err, injected) {
			t.Fatalf("Cancel error = %v, want injected store failure", err)
		}
		if n := len(settledRecords(t, rt, res.ConversationID, res.SubmissionID)); n != 0 {
			t.Fatalf("settled records = %d before restart, want torn state", n)
		}

		// Restart over the torn store. Startup reconciliation, not a repeated
		// Cancel, must restore the canonical terminal record and its side effects.
		provider := mock.New("mock")
		restarted := startRuntime(t, engineConfig(provider, store, nil))
		waitFor(t, func() bool {
			return len(settledRecords(t, restarted, res.ConversationID, res.SubmissionID)) == 1
		}, "startup did not repair settled operator cancellation")
		assertOperatorCancelled(t, restarted, store, res)
		if n := provider.Called(); n != 0 {
			t.Errorf("provider calls = %d, want restart repair without execution", n)
		}
	})
}

func TestWaitRejectsNonCancellationSettledWithoutRecord(t *testing.T) {
	t.Parallel()
	store := memory.New()
	_, sub := seededSubmission(t, store, "missing terminal record")
	claimed := claimSeeded(t, store, sub)
	if err := store.ReserveSettlement(context.Background(), sub.ID, claimed.AttemptID); err != nil {
		t.Fatalf("ReserveSettlement: %v", err)
	}
	if err := store.FinalizeSettlement(context.Background(), sub.ID); err != nil {
		t.Fatalf("FinalizeSettlement: %v", err)
	}
	rt, err := harness.NewRuntime(engineConfig(mock.New("mock"), store, nil))
	if err != nil {
		t.Fatalf("NewRuntime: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err = rt.Wait(ctx, sub.ID)
	if err == nil || errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "settled record not found") {
		t.Fatalf("Wait error = %v, want immediate settled-record corruption error", err)
	}
}

func assertOperatorCancelled(t *testing.T, rt *harness.Runtime, store harness.Store, res harness.DispatchResult) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	settled, err := rt.Wait(ctx, res.SubmissionID)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if settled.Status != harness.SettledFailed || settled.ErrorCode != harness.SettledErrCancelledByOperator {
		t.Errorf("settled = %+v, want failed/cancelled_by_operator", settled)
	}
	if n := len(settledRecords(t, rt, res.ConversationID, res.SubmissionID)); n != 1 {
		t.Errorf("settled records = %d, want exactly 1", n)
	}
	row, err := store.GetSubmission(ctx, res.SubmissionID)
	if err != nil {
		t.Fatalf("GetSubmission: %v", err)
	}
	if row.Status != harness.StatusSettled {
		t.Errorf("submission status = %s, want settled", row.Status)
	}
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	return data
}

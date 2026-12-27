package harness_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	llm "github.com/dev-resolute/resolute-llm-go"
	openaicompat "github.com/dev-resolute/resolute-llm-go/openai-compat"

	harness "github.com/dev-resolute/resolute-harness-go"
)

// modelAnswer is one scripted answer of a model endpoint. Status 0 drops the
// connection without answering.
type modelAnswer struct {
	status int
	body   string
}

// scriptedModel is a model endpoint that gives answers[n] to request n, and
// the last answer to every later request.
func scriptedModel(t *testing.T, answers ...modelAnswer) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	calls := &atomic.Int32{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		answer := answers[min(int(calls.Add(1))-1, len(answers)-1)]
		if answer.status == 0 {
			conn, _, err := http.NewResponseController(w).Hijack()
			if err != nil {
				t.Errorf("hijack: %v", err)
				return
			}
			conn.Close()
			return
		}
		w.WriteHeader(answer.status)
		fmt.Fprint(w, answer.body)
	}))
	t.Cleanup(ts.Close)
	return ts, calls
}

// A refused or unreachable model settles with a code that names the cause.
// Refusals that retrying cannot fix settle on the first attempt; an
// unreachable model is retried, and names the cause once the budget is spent.
func TestModelFailureSettlesWithItsCause(t *testing.T) {
	t.Parallel()
	const openAIError = `{"error":{"message":"Incorrect API key provided","code":"invalid_api_key"}}`
	tests := []struct {
		name         string
		answers      []modelAnswer
		maxAttempts  int
		wantCode     harness.SettledErrorCode
		wantCalls    int32
		wantAttempts int
		wantInError  string
	}{
		{
			name:     "401 settles at once as a rejected key",
			answers:  []modelAnswer{{status: 401, body: openAIError}},
			wantCode: harness.SettledErrModelKeyRejected, wantCalls: 1, wantAttempts: 1,
			wantInError: "Incorrect API key provided",
		},
		{
			name:     "403 from the provider settles at once as a rejected key",
			answers:  []modelAnswer{{status: 403, body: openAIError}},
			wantCode: harness.SettledErrModelKeyRejected, wantCalls: 1, wantAttempts: 1,
			wantInError: "Incorrect API key provided",
		},
		{
			name:     "404 settles at once as model not found",
			answers:  []modelAnswer{{status: 404, body: `{"error":{"message":"The model test-model does not exist"}}`}},
			wantCode: harness.SettledErrModelNotFound, wantCalls: 1, wantAttempts: 1,
			wantInError: "The model test-model does not exist",
		},
		{
			name:     "403 that is not the provider's own answer stays run_failed",
			answers:  []modelAnswer{{status: 403, body: "egress denied"}},
			wantCode: harness.SettledErrRunFailed, wantCalls: 1, wantAttempts: 1,
			wantInError: "egress denied",
		},
		{
			name:        "500 on every attempt still exhausts the attempt budget",
			answers:     []modelAnswer{{status: 500, body: "internal error"}},
			maxAttempts: 2,
			wantCode:    harness.SettledErrAttemptBudget, wantCalls: 2, wantAttempts: 3,
			wantInError: "internal error",
		},
		{
			name:        "no answer on every attempt settles as unreachable",
			answers:     []modelAnswer{{status: 0}},
			maxAttempts: 2,
			wantCode:    harness.SettledErrModelUnreachable, wantCalls: 2, wantAttempts: 3,
			wantInError: "request failed",
		},
		{
			name:        "no answer on the last attempt settles as unreachable",
			answers:     []modelAnswer{{status: 500, body: "internal error"}, {status: 0}},
			maxAttempts: 2,
			wantCode:    harness.SettledErrModelUnreachable, wantCalls: 2, wantAttempts: 3,
			wantInError: "request failed",
		},
		{
			name:        "an answer on the last attempt is not unreachable",
			answers:     []modelAnswer{{status: 0}, {status: 500, body: "internal error"}},
			maxAttempts: 2,
			wantCode:    harness.SettledErrAttemptBudget, wantCalls: 2, wantAttempts: 3,
			wantInError: "internal error",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			// given a model endpoint that never completes a request
			ts, calls := scriptedModel(t, tt.answers...)
			provider, err := openaicompat.New(openaicompat.Config{
				// recoveryRuntime addresses its provider as "mock".
				Name:    "mock",
				BaseURL: ts.URL,
				APIKey:  "sk-test",
				Retry:   llm.RetryPolicy{MaxRetries: -1},
			})
			if err != nil {
				t.Fatalf("openaicompat.New: %v", err)
			}
			rt, store := recoveryRuntime(t, provider, tt.maxAttempts)
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			defer cancel()

			// when a submission runs against it
			res, err := rt.Dispatch(ctx, harness.Dispatch{
				Agent: "support", Instance: "acme", Message: harness.UserMessage("doomed"),
			})
			if err != nil {
				t.Fatalf("Dispatch: %v", err)
			}
			settled, err := rt.Wait(ctx, res.SubmissionID)
			if err != nil {
				t.Fatalf("Wait: %v", err)
			}

			// then the settled record names the cause and keeps the detail
			if settled.Status != harness.SettledFailed || settled.ErrorCode != tt.wantCode {
				t.Errorf("settled = %+v, want failed/%s", settled, tt.wantCode)
			}
			if !strings.Contains(settled.Error, tt.wantInError) {
				t.Errorf("settled.Error = %q, want it to contain %q", settled.Error, tt.wantInError)
			}
			if got := calls.Load(); got != tt.wantCalls {
				t.Errorf("model calls = %d, want %d", got, tt.wantCalls)
			}
			sub, err := store.GetSubmission(ctx, res.SubmissionID)
			if err != nil {
				t.Fatalf("GetSubmission: %v", err)
			}
			if sub.AttemptCount != tt.wantAttempts {
				t.Errorf("attempt count = %d, want %d", sub.AttemptCount, tt.wantAttempts)
			}
		})
	}
}

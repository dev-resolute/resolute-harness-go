package harness_test

import (
	"context"
	"testing"
	"time"

	llm "github.com/dev-resolute/resolute-llm-go"

	harness "github.com/dev-resolute/resolute-harness-go"
	"github.com/dev-resolute/resolute-harness-go/memory"
)

// thinkingProvider is recordingTextProvider advertising thinking support;
// agent-core downgrades the level to ThinkingOff for a provider that does not.
type thinkingProvider struct{ recordingTextProvider }

func (p *thinkingProvider) Capabilities(string) llm.ProviderCapabilities {
	return llm.ProviderCapabilities{Thinking: true}
}

// TestThinkingLevelReachesProvider pins the AgentRuntimeConfig.Thinking
// pass-through: the configured level must arrive on every LLMRequest the
// prompt engine issues (agent-core's DefaultThinking).
func TestThinkingLevelReachesProvider(t *testing.T) {
	t.Parallel()
	provider := &thinkingProvider{}
	rt := startRuntime(t, harness.Config{
		Agents: map[string]harness.AgentDefinition{
			"support": {Initialize: func(context.Context, harness.InstanceID, harness.Env) (harness.AgentRuntimeConfig, error) {
				return harness.AgentRuntimeConfig{
					Model:         "mock/test-model",
					ContextWindow: 8_000,
					Providers:     []llm.LLMProvider{provider},
					Thinking:      llm.ThinkingHigh,
				}, nil
			}},
		},
		Store:         memory.New(),
		ClaimInterval: 20 * time.Millisecond,
		LeaseDuration: 2 * time.Second,
	})

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	res, err := rt.Dispatch(ctx, harness.Dispatch{
		Agent: "support", Instance: "acme", Message: harness.UserMessage("think hard"),
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	if settled, err := rt.Wait(ctx, res.SubmissionID); err != nil || settled.Status != harness.SettledSucceeded {
		t.Fatalf("Wait: settled=%+v err=%v", settled, err)
	}

	reqs := provider.requests()
	if len(reqs) == 0 {
		t.Fatal("provider saw no requests")
	}
	for i, req := range reqs {
		if req.Thinking != llm.ThinkingHigh {
			t.Errorf("request %d Thinking = %v, want ThinkingHigh", i, req.Thinking)
		}
	}
}

// loweringProvider answers one message and says it sent the model a lower
// thinking level than it was asked for, as a provider does for a level the
// model does not accept.
type loweringProvider struct{ thinkingProvider }

func (p *loweringProvider) Stream(ctx context.Context, req llm.LLMRequest) llm.EventStream {
	return llm.Run(ctx, req, func(_ context.Context, _ llm.LLMRequest, emit func(llm.LLMEvent) error, _ map[string]string, _ func(int, map[string]string)) ([]llm.Message, error) {
		if err := emit(llm.TextDeltaEvent{Delta: "done"}); err != nil {
			return nil, err
		}
		if err := emit(llm.MessageEndEvent{StopReason: llm.StopReasonStop, ThinkingSent: "high"}); err != nil {
			return nil, err
		}
		return telemetryTextMessage("done"), nil
	})
}

func TestTurnEndRecordsTheThinkingTheProviderSent(t *testing.T) {
	t.Parallel()
	// given an agent asked to think at max, on a provider that sends high
	rt := startRuntime(t, harness.Config{
		Agents: map[string]harness.AgentDefinition{
			"support": {Initialize: func(context.Context, harness.InstanceID, harness.Env) (harness.AgentRuntimeConfig, error) {
				return harness.AgentRuntimeConfig{
					Model:         "mock/test-model",
					ContextWindow: 8_000,
					Providers:     []llm.LLMProvider{&loweringProvider{}},
					Thinking:      llm.ThinkingMax,
				}, nil
			}},
		},
		Store:         memory.New(),
		ClaimInterval: 20 * time.Millisecond,
		LeaseDuration: 2 * time.Second,
	})

	// when one submission settles
	res, settled, recs := dispatchTelemetryPrompt(t, rt, harness.UserMessage("think hard"))
	if settled.Status != harness.SettledSucceeded {
		t.Fatalf("settled = %+v, want succeeded", settled)
	}

	// then its turn's end says what was sent
	ends := durableTurnEnds(t, recs, res.SubmissionID)
	if len(ends) != 1 {
		t.Fatalf("turn_ended records = %d, want 1", len(ends))
	}
	if got := ends[0].payload.ThinkingSent; got != "high" {
		t.Errorf("turn_ended thinkingSent = %q, want %q", got, "high")
	}
}

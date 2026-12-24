package harness_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync/atomic"
	"testing"

	pi "github.com/dev-resolute/resolute-agent-core-go"
	llm "github.com/dev-resolute/resolute-llm-go"

	harness "github.com/dev-resolute/resolute-harness-go"
	"github.com/dev-resolute/resolute-harness-go/memory"
)

// A call that agent-core refuses to execute fails on its own: the submission
// goes on, and the record holds the call and why it failed.
func TestRefusedToolCallIsRecordedAndTheRunGoesOn(t *testing.T) {
	tests := []struct {
		name       string
		tool       string
		args       string
		stopReason llm.StopReason
		wantArgs   string
		wantResult string
	}{
		{name: "arguments cut off", tool: "lookup", args: `{"q": "cut`, stopReason: llm.StopReasonToolUse, wantArgs: `{}`, wantResult: "not valid JSON"},
		{name: "arguments cut off by the output limit", tool: "lookup", args: `{"q": "cut`, stopReason: llm.StopReasonLength, wantArgs: `{}`, wantResult: "output token limit"},
		{name: "unknown tool", tool: "absent", args: `{"q":"x"}`, stopReason: llm.StopReasonToolUse, wantArgs: `{"q":"x"}`, wantResult: "tool not found"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// given a model whose first answer is a call that can't be executed
			provider := &telemetryProvider{respond: func(call int, emit func(llm.LLMEvent) error) ([]llm.Message, error) {
				if call > 1 {
					return telemetryTextMessage("recovered"), emitTelemetryText(emit, "recovered", pi.Usage{})
				}
				return nil, errors.Join(
					emit(llm.ToolCallEndEvent{CallID: "c1", ToolName: tt.tool, Args: json.RawMessage(tt.args)}),
					emit(llm.ToolCallEndEvent{CallID: "c2", ToolName: "lookup", Args: json.RawMessage(`{"q":"fine"}`)}),
					emit(llm.MessageEndEvent{StopReason: tt.stopReason}),
				)
			}}
			lookup := pi.NewDynamicTool("lookup", "Looks something up.", json.RawMessage(`{"type":"object"}`),
				func(_ context.Context, callID string, _ json.RawMessage) (pi.ToolResult, error) {
					if callID == "c1" {
						t.Error("the refused call was executed")
					}
					return pi.ToolResult{Content: "found"}, nil
				})
			cfg := engineConfig(provider, memory.New(), func(cfg *harness.AgentRuntimeConfig) {
				cfg.Tools = []pi.RegisteredTool{lookup}
			})
			var refusals atomic.Int32
			cfg.Observers = append(cfg.Observers, func(ev harness.HarnessEvent) {
				if e, ok := ev.(harness.ToolCallEndedEvent); ok && e.CallID == "c1" && e.IsError {
					refusals.Add(1)
				}
			})
			rt := startRuntime(t, cfg)

			// when it's asked something
			_, settled, recs := dispatchTelemetryPrompt(t, rt, harness.UserMessage("go"))

			// then it still answers
			if settled.Status != harness.SettledSucceeded || provider.calls.Load() != 2 {
				t.Fatalf("settled = %+v after %d model calls, want success after 2", settled, provider.calls.Load())
			}
			// and the record has each call, followed by its one outcome
			calls := map[string]harness.AssistantToolCallPayload{}
			outcomes := map[string]harness.ToolOutcomePayload{}
			for _, rec := range recs {
				switch rec.Kind {
				case harness.KindAssistantToolCall:
					var p harness.AssistantToolCallPayload
					if err := rec.DecodePayload(&p); err != nil {
						t.Fatalf("decode assistant_tool_call: %v", err)
					}
					calls[p.CallID] = p
				case harness.KindToolOutcome:
					var p harness.ToolOutcomePayload
					if err := rec.DecodePayload(&p); err != nil {
						t.Fatalf("decode tool_outcome: %v", err)
					}
					if _, ok := calls[p.CallID]; !ok {
						t.Errorf("outcome of %s recorded before its call", p.CallID)
					}
					if _, ok := outcomes[p.CallID]; ok {
						t.Errorf("second outcome recorded for %s", p.CallID)
					}
					outcomes[p.CallID] = p
				}
			}
			if len(calls) != 2 || len(outcomes) != 2 {
				t.Fatalf("recorded calls = %+v and outcomes = %+v, want two each", calls, outcomes)
			}
			if got := string(calls["c1"].Args); got != tt.wantArgs {
				t.Errorf("recorded arguments = %s, want %s", got, tt.wantArgs)
			}
			if got := outcomes["c1"]; got.ToolName != tt.tool || !got.IsError || !strings.Contains(got.Content, tt.wantResult) {
				t.Errorf("outcome = %+v, want an error with %q", got, tt.wantResult)
			}
			// and observers hear of the refusal once
			if got := refusals.Load(); got != 1 {
				t.Errorf("observed refusals = %d, want 1", got)
			}
		})
	}
}

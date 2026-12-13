package harness

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"time"

	pi "github.com/dev-resolute/resolute-agent-core-go"
	llm "github.com/dev-resolute/resolute-llm-go"
)

// InstanceID identifies one durable agent instance, addressed
// /agents/{name}/{id}. Instances are materialized on first dispatch and
// exist only in the stores.
type InstanceID string

// Env is the injection seam for secrets and config lookup inside
// AgentDefinition initializers, keeping definitions unit-testable.
type Env interface {
	// Secret returns the named secret, or "" when absent.
	Secret(name string) string
}

type osEnv struct{}

func (osEnv) Secret(name string) string { return os.Getenv(name) }

// OSEnv returns an Env backed by the process environment. It is the default
// when Config.Env is nil.
func OSEnv() Env { return osEnv{} }

// ExecutionBudget bounds one submission. Nil fields are unbounded; non-nil
// fields must be positive. The effective value is frozen at dispatch.
type ExecutionBudget struct {
	MaxTurns           *int `json:"maxTurns,omitempty"`
	MaxToolCalls       *int `json:"maxToolCalls,omitempty"`
	MaxDurationSeconds *int `json:"maxDurationSeconds,omitempty"`
	MaxTokens          *int `json:"maxTokens,omitempty"`
}

// Validate rejects non-positive configured dimensions.
func (b ExecutionBudget) Validate() error {
	for _, dimension := range []struct {
		name  string
		value *int
	}{
		{name: "maxTurns", value: b.MaxTurns},
		{name: "maxToolCalls", value: b.MaxToolCalls},
		{name: "maxDurationSeconds", value: b.MaxDurationSeconds},
		{name: "maxTokens", value: b.MaxTokens},
	} {
		if dimension.value != nil && *dimension.value <= 0 {
			return fmt.Errorf("%w: executionBudget.%s must be positive", ErrInvalidDispatch, dimension.name)
		}
	}
	return nil
}

// AgentRuntimeConfig is the result of an AgentDefinition initializer: the
// complete, catalog-free declaration of how one agent instance runs
// (ADR-0007). Model is a "provider/model" ref resolved against Providers by
// name; ContextWindow is required and drives compaction thresholds.
type AgentRuntimeConfig struct {
	Model         string
	ContextWindow int
	MaxTokens     int
	Providers     []llm.LLMProvider
	SystemPrompt  string
	Tools         []pi.RegisteredTool
	Skills        []pi.Skill
	// ReserveTokens and KeepRecentTokens tune agent-core's compaction cut
	// point; zero values use agent-core's defaults.
	ReserveTokens    int
	KeepRecentTokens int
	// SummarizationRetry configures agent-core's bounded retry of transient
	// summarization failures during Compact (agent-core v0.7.0). The zero
	// value disables retries; enabling it keeps a transient 429/5xx from
	// failing a compaction outright. Retry lifecycle is surfaced to
	// Observers as RecoveryEvents.
	SummarizationRetry pi.SummarizationRetryPolicy
	// Thinking is agent-core's DefaultThinking: the reasoning level sent on
	// every LLMRequest. The zero value (llm.ThinkingOff) leaves the
	// provider's non-thinking default in place.
	Thinking llm.ThinkingLevel
	// MaxAttempts is the durability budget on execution tries, recomputed
	// from durable history on every claim; 0 means DefaultMaxAttempts.
	MaxAttempts int
	// SubmissionTimeout bounds a submission's total lifetime from admission;
	// 0 means DefaultSubmissionTimeout.
	SubmissionTimeout time.Duration
}

// Durability budget defaults (architecture.md §4.2 invariant 7).
const (
	DefaultMaxAttempts       = 10
	DefaultSubmissionTimeout = time.Hour
)

func (c AgentRuntimeConfig) validate() error {
	if c.Model == "" {
		return errors.New("agent runtime config: Model is required")
	}
	if c.ContextWindow <= 0 {
		return errors.New("agent runtime config: ContextWindow is required and must be positive")
	}
	if len(c.Providers) == 0 {
		return errors.New("agent runtime config: at least one provider is required")
	}
	return nil
}

// AgentDefinition is a named initializer registered in Runtime config
// (ADR-0009). Initialize runs on every claim, so per-instance dynamic setup
// — tenant prompts, per-user tools — is first-class.
type AgentDefinition struct {
	// Description is routing metadata shown to parent models in the task
	// tool schema (HARNESS-15).
	Description string
	Initialize  func(ctx context.Context, id InstanceID, env Env) (AgentRuntimeConfig, error)
}

// SubagentPolicy maps an agent definition name to the set of definitions it
// may spawn via the injected task tool (HARNESS-15). Absent key: no task tool.
type SubagentPolicy map[string][]string

// SubagentLimits bound durable subagent fan-out. Zero values resolve to
// documented defaults at NewRuntime.
type SubagentLimits struct {
	MaxChildrenPerRun int           // default 8; excess task calls → immediate error result
	MaxDepth          int           // default 1; the feature is off for agents with no SubagentPolicy entry
	MaxWait           time.Duration // default 0 = unbounded wait
	OnParentTerminal  OrphanPolicy  // default CancelChildren
}

// OrphanPolicy selects what happens to live children when a parent settles
// terminally (v1 offers only CancelChildren).
type OrphanPolicy int

const (
	// CancelChildren cancels a parent's live children when it settles.
	CancelChildren OrphanPolicy = iota
)

// Config carries everything NewRuntime needs: the named agent definitions,
// the store, and optional environment, logging, and engine-timing seams.
type Config struct {
	Agents map[string]AgentDefinition
	Store  Store
	// Env is passed to every AgentDefinition initializer; nil means OSEnv().
	Env Env
	// Logger receives engine diagnostics; nil means slog.Default().
	Logger *slog.Logger
	// ClaimInterval is the coordinator's poll cadence between wake nudges;
	// 0 means 250ms.
	ClaimInterval time.Duration
	// LeaseDuration bounds attempt ownership; heartbeats renew at a third of
	// it. 0 means 30s.
	LeaseDuration time.Duration
	// DeltaFlushBytes flushes a pending delta batch once it reaches this
	// size; 0 means 1024. Message boundaries always flush regardless.
	DeltaFlushBytes int
	// DeltaFlushInterval flushes a pending delta batch once its oldest
	// fragment is this stale; 0 means 200ms.
	DeltaFlushInterval time.Duration
	// Observers receive ephemeral HarnessEvents synchronously (ADR-0008).
	Observers []Observer
	// Interceptors wrap every operation boundary in registration order
	// (first is outermost).
	Interceptors []Interceptor
	// Subagents maps an agent definition name to the definitions it may
	// spawn (HARNESS-15); an absent key means no task tool.
	Subagents SubagentPolicy
	// SubagentLimits bound durable subagent fan-out; zero values resolve to
	// documented defaults at NewRuntime.
	SubagentLimits SubagentLimits
}

func (c Config) validate() error {
	if len(c.Agents) == 0 {
		return errors.New("runtime config: at least one agent definition is required")
	}
	for name, def := range c.Agents {
		if name == "" {
			return errors.New("runtime config: agent name must be non-empty")
		}
		if def.Initialize == nil {
			return fmt.Errorf("runtime config: agent %q has no Initialize function", name)
		}
	}
	if c.Store == nil {
		return errors.New("runtime config: Store is required")
	}
	for parent, targets := range c.Subagents {
		if _, ok := c.Agents[parent]; !ok {
			return fmt.Errorf("subagent policy: unknown parent agent %q", parent)
		}
		for _, target := range targets {
			if _, ok := c.Agents[target]; !ok {
				return fmt.Errorf("subagent policy: %q may spawn unknown agent %q", parent, target)
			}
		}
	}
	return nil
}

// resolveLimits returns c.SubagentLimits with defaults filled (HARNESS-15):
// MaxChildrenPerRun 8, MaxDepth 1, OnParentTerminal CancelChildren. MaxWait
// stays 0 (unbounded).
func (c Config) resolveLimits() SubagentLimits {
	l := c.SubagentLimits
	if l.MaxChildrenPerRun == 0 {
		l.MaxChildrenPerRun = 8
	}
	if l.MaxDepth == 0 {
		l.MaxDepth = 1
	}
	return l
}

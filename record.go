package harness

import (
	"encoding/json"
	"fmt"
	"time"

	pi "github.com/dev-resolute/resolute-agent-core-go"
	llm "github.com/dev-resolute/resolute-llm-go"
)

// RecordKind identifies the type of a canonical record. The SSE wire format
// uses the kind as the event name.
type RecordKind string

// The full v1 record kind set. Later slices author the delta, signal, and
// compaction kinds; declaring them now pins the schema (ADR-0005/0006).
const (
	KindConversationCreated       RecordKind = "conversation_created"
	KindUserMessage               RecordKind = "user_message"
	KindSignal                    RecordKind = "signal"
	KindAssistantMessageStarted   RecordKind = "assistant_message_started"
	KindAssistantTextDelta        RecordKind = "assistant_text_delta"
	KindAssistantThinkingDelta    RecordKind = "assistant_thinking_delta"
	KindAssistantToolCall         RecordKind = "assistant_tool_call"
	KindTurnStarted               RecordKind = "turn_started"
	KindTurnEnded                 RecordKind = "turn_ended"
	KindToolOutcome               RecordKind = "tool_outcome"
	KindAssistantMessageCompleted RecordKind = "assistant_message_completed"
	KindCompaction                RecordKind = "compaction"
	KindSubmissionSettled         RecordKind = "submission_settled"
	KindTaskSpawned               RecordKind = "task_spawned"
)

// RecordEnvelope is the correlation header every canonical record carries.
// The record ID is a ULID and doubles as the SSE stream offset.
type RecordEnvelope struct {
	ID             string     `json:"id"`
	Kind           RecordKind `json:"kind"`
	ConversationID string     `json:"conversationId"`
	Session        string     `json:"session"`
	SubmissionID   string     `json:"submissionId,omitempty"`
	TurnID         string     `json:"turnId,omitempty"`
	AttemptID      string     `json:"attemptId,omitempty"`
	Time           time.Time  `json:"time"`
}

// Record is one append-only entry in the durable conversation log. Payload
// holds the kind-specific body as opaque JSON; use the typed payload
// accessors to decode it. The JSON encoding of Record is the SSE wire format.
type Record struct {
	RecordEnvelope
	Payload json.RawMessage `json:"payload,omitempty"`
}

// AttachmentRef points at bytes stored out-of-line in the AttachmentStore.
// It is part of the record schema from day one (ADR-0006) even though v1 has
// no ingestion path.
type AttachmentRef struct {
	Digest    string `json:"digest"`
	MediaType string `json:"mediaType"`
	Size      int64  `json:"size"`
}

// MessagePayload is the harness wire form of an agent-core message. The
// record schema owns its JSON shape; conversion to and from pi.Message
// happens at the projection boundary.
type MessagePayload struct {
	Role string          `json:"role"`
	Type string          `json:"type"`
	Body json.RawMessage `json:"body,omitempty"`
}

func messageFromPi(m pi.Message) MessagePayload {
	return MessagePayload{Role: m.Role, Type: m.Type, Body: m.Body}
}

// ToPi converts the wire form back into an agent-core message.
func (m MessagePayload) ToPi() pi.Message {
	return pi.Message{Role: m.Role, Type: m.Type, Body: m.Body}
}

// ConversationCreatedPayload is the payload of a conversation_created record.
type ConversationCreatedPayload struct {
	Agent    string     `json:"agent"`
	Instance InstanceID `json:"instance"`
	Session  string     `json:"session"`
	// ParentRef links a child conversation to the task_spawned record that
	// created it (HARNESS-15); nil for root conversations.
	ParentRef *ParentRef `json:"parentRef,omitempty"`
}

// ParentRef is the upward link on a child conversation.
type ParentRef struct {
	ConversationID string `json:"conversationId"`
	SpawnRecordID  string `json:"spawnRecordId"`
}

// UserMessagePayload is the payload of a user_message record.
type UserMessagePayload struct {
	Body        string          `json:"body"`
	Attachments []AttachmentRef `json:"attachments,omitempty"`
}

// SignalPayload is the payload of a signal record: one participant's
// activity in a multi-party conversation the agent participates in
// (ADR-0005). The sender attributes keep the participant distinguishable
// from the agent's principal.
type SignalPayload struct {
	Type   string            `json:"type"`
	Body   string            `json:"body"`
	Sender map[string]string `json:"sender,omitempty"`
	Tag    string            `json:"tag,omitempty"`
}

// AssistantMessageStartedPayload is the payload of an
// assistant_message_started record, announcing an assistant message of the
// given type from the given model.
type AssistantMessageStartedPayload struct {
	Model       string `json:"model"`
	MessageType string `json:"messageType"`
}

// TextDeltaPayload is the payload of an assistant_text_delta record: one
// batched fragment of streamed assistant text.
type TextDeltaPayload struct {
	Text string `json:"text"`
}

// ThinkingDeltaPayload is the payload of an assistant_thinking_delta record:
// one batched fragment of streamed assistant thinking.
type ThinkingDeltaPayload struct {
	Text string `json:"text"`
}

// AssistantToolCallPayload is the payload of an assistant_tool_call record.
// ThoughtSignature is the provider's opaque per-call signature (Gemini 3);
// turn recovery must replay it with the call or the provider rejects the
// recovered turn (HARNESS-11). Additive: absent for providers without one.
type AssistantToolCallPayload struct {
	CallID           string          `json:"callId"`
	ToolName         string          `json:"toolName"`
	Args             json.RawMessage `json:"args,omitempty"`
	ThoughtSignature []byte          `json:"thoughtSignature,omitempty"`
}

// TurnStartedPayload is the payload of a turn_started record. TurnID,
// AttemptID, and the start timestamp live on the record envelope.
type TurnStartedPayload struct {
	Turn int `json:"turn"`
}

// TurnEndedPayload is the payload of a turn_ended record. Usage is nil when
// the provider reported none; unknown metadata is never replaced with zero.
type TurnEndedPayload struct {
	Turn       int            `json:"turn"`
	Provider   string         `json:"provider,omitempty"`
	Model      string         `json:"model,omitempty"`
	StopReason llm.StopReason `json:"stopReason,omitempty"`
	Usage      *pi.Usage      `json:"usage,omitempty"`
	// ThinkingSent is the thinking control the provider was sent on this
	// turn, in its own words ("low", "4000 tokens", "on"), and empty when the
	// request carried none: the model takes none, or thinking is off. It can
	// differ from AgentRuntimeConfig.Thinking, which a provider fits to the
	// model. Nil when the turn's message did not end, and in records written
	// before 0.9.0.
	ThinkingSent *string `json:"thinkingSent,omitempty"`
}

// ToolOutcomePayload is the payload of a tool_outcome record. It carries the
// full pi.ToolResult in wire form, correlated to its assistant_tool_call by
// CallID.
type ToolOutcomePayload struct {
	CallID     string          `json:"callId"`
	ToolName   string          `json:"toolName"`
	Content    string          `json:"content,omitempty"`
	Data       json.RawMessage `json:"data,omitempty"`
	IsError    bool            `json:"isError,omitempty"`
	DurationMs *int64          `json:"durationMs,omitempty"`
}

// AssistantMessageCompletedPayload is the payload of an
// assistant_message_completed record: the final message as agent-core
// appended it to the transcript.
type AssistantMessageCompletedPayload struct {
	Message MessagePayload `json:"message"`
}

// SettledStatus is the terminal outcome carried on a submission_settled
// record.
type SettledStatus string

// Terminal outcomes of a submission.
const (
	SettledSucceeded SettledStatus = "succeeded"
	SettledFailed    SettledStatus = "failed"
)

// SettledErrorCode classifies why a submission settled as failed, stable for
// programmatic branching; Error carries the human-readable detail.
type SettledErrorCode string

// Failure classifications carried on submission_settled records.
const (
	// SettledErrRunFailed is a terminal error from the agent run itself.
	SettledErrRunFailed SettledErrorCode = "run_failed"
	// SettledErrAttemptBudget means the max-attempts durability budget was
	// exhausted.
	SettledErrAttemptBudget SettledErrorCode = "attempt_budget_exhausted"
	// SettledErrTimeout means the submission outlived its durability timeout.
	SettledErrTimeout SettledErrorCode = "timeout_exceeded"
	// SettledErrIndeterminate means a crash interrupted settlement before the
	// terminal record landed; the run's outcome is unknown.
	SettledErrIndeterminate SettledErrorCode = "settlement_indeterminate"
	// SettledErrResultInvalid means the structured result never validated
	// against the requested schema within the feedback budget.
	SettledErrResultInvalid SettledErrorCode = "result_schema_invalid"
	// SettledErrCancelled means the submission was cancelled by the orphan
	// cascade: its parent settled terminally (HARNESS-15).
	SettledErrCancelled SettledErrorCode = "cancelled_by_parent"
	// SettledErrCancelledByOperator means Runtime.Cancel terminally cancelled
	// the submission before a different terminal outcome won settlement.
	SettledErrCancelledByOperator SettledErrorCode = "cancelled_by_operator"
	// SettledErrModelKeyRejected means the model provider refused the API key
	// or credentials. Retrying cannot help, so it settles on the first attempt.
	SettledErrModelKeyRejected SettledErrorCode = "model_key_rejected"
	// SettledErrModelNotFound means the model provider knows no such model or
	// endpoint. It settles on the first attempt.
	SettledErrModelNotFound SettledErrorCode = "model_not_found"
	// SettledErrModelUnreachable means the attempt budget was exhausted and
	// the last attempt got no answer from the model provider at all: its
	// address did not resolve, refused the connection, or timed out.
	SettledErrModelUnreachable SettledErrorCode = "model_unreachable"
	// The remaining bounded causes are authored by policy and execution
	// integrations; recovery preserves them like every other terminal cause.
	SettledErrRogueLoopDetected       SettledErrorCode = "rogue_loop_detected"
	SettledErrToolFailed              SettledErrorCode = "tool_failed"
	SettledErrEgressDenied            SettledErrorCode = "egress_denied"
	SettledErrBudgetTurns             SettledErrorCode = "budget_exceeded_turns"
	SettledErrBudgetToolCalls         SettledErrorCode = "budget_exceeded_tool_calls"
	SettledErrBudgetDuration          SettledErrorCode = "budget_exceeded_duration"
	SettledErrBudgetTokens            SettledErrorCode = "budget_exceeded_tokens"
	SettledErrBudgetUnavailableTokens SettledErrorCode = "budget_unavailable_tokens"
)

// BudgetMetadata identifies one enforced budget dimension. Observed is null
// only when the dimension's observed value is genuinely unavailable.
type BudgetMetadata struct {
	Field    string `json:"field"`
	Limit    int    `json:"limit"`
	Observed *int   `json:"observed"`
}

// SettledPayload is the payload of a submission_settled record. Result is
// present only when the prompt requested a structured result and succeeded.
type SettledPayload struct {
	Status    SettledStatus    `json:"status"`
	Error     string           `json:"error,omitempty"`
	ErrorCode SettledErrorCode `json:"errorCode,omitempty"`
	Metadata  *BudgetMetadata  `json:"metadata,omitempty"`
	Result    json.RawMessage  `json:"result,omitempty"`
}

// TaskSpawnedPayload is the payload of a task_spawned record: a parent run
// admitted a durable child submission for the named task call (HARNESS-15).
type TaskSpawnedPayload struct {
	CallID              string `json:"callId"`
	Agent               string `json:"agent"`
	ChildInstance       string `json:"childInstance"`
	ChildConversationID string `json:"childConversationId"`
	ChildSubmissionID   string `json:"childSubmissionId"`
	Prompt              string `json:"prompt"`
}

// DecodePayload unmarshals the record payload into dst, which must be a
// pointer to the payload type matching the record kind.
func (r Record) DecodePayload(dst interface{ payloadKind() RecordKind }) error {
	if want := dst.payloadKind(); r.Kind != want {
		return fmt.Errorf("record %s is kind %q, not %q", r.ID, r.Kind, want)
	}
	if err := json.Unmarshal(r.Payload, dst); err != nil {
		return fmt.Errorf("decode %s payload of record %s: %w", r.Kind, r.ID, err)
	}
	return nil
}

func (*ConversationCreatedPayload) payloadKind() RecordKind { return KindConversationCreated }
func (*AssistantMessageStartedPayload) payloadKind() RecordKind {
	return KindAssistantMessageStarted
}
func (*TextDeltaPayload) payloadKind() RecordKind         { return KindAssistantTextDelta }
func (*ThinkingDeltaPayload) payloadKind() RecordKind     { return KindAssistantThinkingDelta }
func (*UserMessagePayload) payloadKind() RecordKind       { return KindUserMessage }
func (*SignalPayload) payloadKind() RecordKind            { return KindSignal }
func (*AssistantToolCallPayload) payloadKind() RecordKind { return KindAssistantToolCall }
func (*TurnStartedPayload) payloadKind() RecordKind       { return KindTurnStarted }
func (*TurnEndedPayload) payloadKind() RecordKind         { return KindTurnEnded }
func (*ToolOutcomePayload) payloadKind() RecordKind       { return KindToolOutcome }
func (*AssistantMessageCompletedPayload) payloadKind() RecordKind {
	return KindAssistantMessageCompleted
}
func (*SettledPayload) payloadKind() RecordKind     { return KindSubmissionSettled }
func (*TaskSpawnedPayload) payloadKind() RecordKind { return KindTaskSpawned }

// mustPayload marshals a payload value, panicking on failure. Payload types
// are plain data structs; a marshal failure is a programmer error.
func mustPayload(v interface{ payloadKind() RecordKind }) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic(fmt.Sprintf("marshal %s payload: %v", v.payloadKind(), err))
	}
	return b
}

package harness

import (
	"bytes"
	"context"
	"encoding/json"
	"testing"
	"time"

	pi "github.com/dev-resolute/resolute-agent-core-go"
)

type fakeRunStore struct {
	Store
	recs []Record
}

func (s *fakeRunStore) AppendRecords(_ context.Context, _ string, recs []Record) error {
	s.recs = append(s.recs, recs...)
	return nil
}

func TestToolOutcomeDurationIsExact(t *testing.T) {
	store := &fakeRunStore{}
	rt := &Runtime{store: store, appendSub: make(chan struct{})}
	base := time.Unix(1_700_000_000, 0)
	clockReads := 0
	run := &submissionRun{
		rt:   rt,
		conv: Conversation{ID: "conv-1", Key: SessionKey{Session: "default"}},
		sub:  Submission{ID: "sub-1", AttemptID: "attempt-1"},
		now: func() time.Time {
			clockReads++
			if clockReads == 1 {
				return base
			}
			return base.Add(42*time.Millisecond + 999*time.Microsecond)
		},
	}
	tool := pi.NewTool(pi.Tool[struct{}]{
		Name: "clocked", Description: "clocked",
		Execute: func(context.Context, struct{}) (pi.ToolResult, error) {
			return pi.ToolResult{Content: "done"}, nil
		},
	})
	wrapped := run.interceptedTools([]pi.RegisteredTool{tool})
	if _, err := wrapped[0].Execute(context.Background(), "call-1", json.RawMessage(`{}`)); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if err := run.consumeEvent(context.Background(), pi.ToolCallEndEvent{
		CallID: "call-1", ToolName: "clocked", Result: pi.ToolResult{Content: "done"},
	}); err != nil {
		t.Fatalf("consumeEvent: %v", err)
	}
	if len(store.recs) != 1 || store.recs[0].Kind != KindToolOutcome {
		t.Fatalf("records = %+v, want one tool_outcome", store.recs)
	}
	var payload ToolOutcomePayload
	if err := store.recs[0].DecodePayload(&payload); err != nil {
		t.Fatalf("DecodePayload: %v", err)
	}
	if payload.DurationMs == nil || *payload.DurationMs != 42 {
		t.Fatalf("durationMs = %v, want exactly 42", payload.DurationMs)
	}
}

// TestTaskSpawnedPayloadRoundTrip pins the task_spawned record schema
// (HARNESS-15): envelope kind plus a full payload field round trip through
// mustPayload and DecodePayload.
func TestTaskSpawnedPayloadRoundTrip(t *testing.T) {
	rec := Record{
		RecordEnvelope: RecordEnvelope{
			ID:             newULID(),
			Kind:           KindTaskSpawned,
			ConversationID: "conv-parent",
			Session:        "default",
			SubmissionID:   "sub-parent",
			Time:           time.Now(),
		},
		Payload: mustPayload(&TaskSpawnedPayload{
			CallID:              "call-1",
			Agent:               "researcher",
			ChildInstance:       "acme-call-1",
			ChildConversationID: "conv-child",
			ChildSubmissionID:   "sub-child",
			Prompt:              "summarize the thread",
		}),
	}
	if rec.Kind != "task_spawned" {
		t.Fatalf("KindTaskSpawned = %q, want %q", rec.Kind, "task_spawned")
	}
	var p TaskSpawnedPayload
	if err := rec.DecodePayload(&p); err != nil {
		t.Fatalf("DecodePayload: %v", err)
	}
	want := TaskSpawnedPayload{
		CallID:              "call-1",
		Agent:               "researcher",
		ChildInstance:       "acme-call-1",
		ChildConversationID: "conv-child",
		ChildSubmissionID:   "sub-child",
		Prompt:              "summarize the thread",
	}
	if p != want {
		t.Errorf("decoded payload = %+v, want %+v", p, want)
	}
}

// TestConversationCreatedParentRefRoundTrip pins the additive ParentRef on
// conversation_created (HARNESS-15): present and round-tripping for spawned
// children, and absent from the wire form entirely for root conversations.
func TestConversationCreatedParentRefRoundTrip(t *testing.T) {
	t.Run("with parent ref", func(t *testing.T) {
		rec := Record{
			RecordEnvelope: RecordEnvelope{
				ID:             newULID(),
				Kind:           KindConversationCreated,
				ConversationID: "conv-child",
				Session:        "default",
				Time:           time.Now(),
			},
			Payload: mustPayload(&ConversationCreatedPayload{
				Agent:    "support",
				Instance: "acme-call-1",
				Session:  "default",
				ParentRef: &ParentRef{
					ConversationID: "conv-parent",
					SpawnRecordID:  "rec-spawn",
				},
			}),
		}
		var p ConversationCreatedPayload
		if err := rec.DecodePayload(&p); err != nil {
			t.Fatalf("DecodePayload: %v", err)
		}
		if p.ParentRef == nil {
			t.Fatal("ParentRef = nil, want non-nil")
		}
		if *p.ParentRef != (ParentRef{ConversationID: "conv-parent", SpawnRecordID: "rec-spawn"}) {
			t.Errorf("ParentRef = %+v, want {conv-parent rec-spawn}", *p.ParentRef)
		}
	})

	t.Run("without parent ref", func(t *testing.T) {
		rec := Record{
			RecordEnvelope: RecordEnvelope{
				ID:             newULID(),
				Kind:           KindConversationCreated,
				ConversationID: "conv-root",
				Session:        "default",
				Time:           time.Now(),
			},
			Payload: mustPayload(&ConversationCreatedPayload{
				Agent:    "support",
				Instance: "acme",
				Session:  "default",
			}),
		}
		if bytes.Contains(rec.Payload, []byte(`"parentRef"`)) {
			t.Errorf("payload = %s, must not contain a \"parentRef\" key when ParentRef is nil", rec.Payload)
		}
		var p ConversationCreatedPayload
		if err := rec.DecodePayload(&p); err != nil {
			t.Fatalf("DecodePayload: %v", err)
		}
		if p.ParentRef != nil {
			t.Errorf("ParentRef = %+v, want nil", *p.ParentRef)
		}
	})
}

package harness

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"time"
)

// transport is the HTTP surface of the Runtime (ADR-0004):
//
//	POST /agents/{name}/{id}            → 202 {submissionId, conversationId}
//	POST /agents/{name}/{id}?wait=true  → 200 settled result
//	GET  /agents/{name}/{id}            → SSE canonical records (Last-Event-ID = replay offset)
//	POST /internal/v1/submissions/{submissionId}/cancel → cooperative cancellation
//	GET  /healthz                       → liveness
type transport struct {
	rt  *Runtime
	mux *http.ServeMux
}

func newTransport(rt *Runtime) *transport {
	t := &transport{rt: rt, mux: http.NewServeMux()}
	t.mux.HandleFunc("POST /agents/{name}/{id}", t.handleDispatch)
	t.mux.HandleFunc("GET /agents/{name}/{id}", t.handleStream)
	t.mux.HandleFunc("POST /agents/{name}/{id}/steer", t.handleInject(func(rt *Runtime) injectFn { return rt.Steer }))
	t.mux.HandleFunc("POST /agents/{name}/{id}/followup", t.handleInject(func(rt *Runtime) injectFn { return rt.FollowUp }))
	t.mux.HandleFunc("POST /internal/v1/submissions/{submissionId}/cancel", t.handleCancel)
	t.mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	return t
}

func (t *transport) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	t.mux.ServeHTTP(w, r)
}

// dispatchBody is the POST request body: the inbound message plus optional
// session and dispatch id.
type dispatchBody struct {
	Kind            InboundKind     `json:"kind"`
	Body            string          `json:"body"`
	Attachments     []AttachmentRef `json:"attachments,omitempty"`
	Signal          *SignalMeta     `json:"signal,omitempty"`
	ResultSchema    json.RawMessage `json:"resultSchema,omitempty"`
	ResultRetries   int             `json:"resultRetries,omitempty"`
	ExecutionBudget ExecutionBudget `json:"executionBudget"`
	Session         string          `json:"session,omitempty"`
	DispatchID      string          `json:"dispatchId,omitempty"`
}

// maxRequestBodyBytes bounds every request body the transport decodes.
// Bodies carry text and a result schema; attachments travel by reference.
const maxRequestBodyBytes = 8 << 20

func (t *transport) handleDispatch(w http.ResponseWriter, r *http.Request) {
	var body dispatchBody
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)).Decode(&body); err != nil {
		writeError(w, http.StatusBadRequest, fmt.Errorf("decode request body: %w", err))
		return
	}
	d := Dispatch{
		Agent:           r.PathValue("name"),
		Instance:        InstanceID(r.PathValue("id")),
		Session:         body.Session,
		DispatchID:      body.DispatchID,
		ExecutionBudget: body.ExecutionBudget,
		Message: DispatchMessage{
			Kind:          body.Kind,
			Body:          body.Body,
			Attachments:   body.Attachments,
			Signal:        body.Signal,
			ResultSchema:  body.ResultSchema,
			ResultRetries: body.ResultRetries,
		},
	}
	res, err := t.rt.Dispatch(r.Context(), d)
	if err != nil {
		writeError(w, dispatchStatus(err), err)
		return
	}

	if r.URL.Query().Get("wait") == "true" {
		settled, err := t.rt.Wait(r.Context(), res.SubmissionID)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, http.StatusOK, struct {
			DispatchResult
			SettledPayload
		}{res, settled})
		return
	}
	writeJSON(w, http.StatusAccepted, res)
}

func (t *transport) handleCancel(w http.ResponseWriter, r *http.Request) {
	result, err := t.rt.Cancel(r.Context(), CancelInput{SubmissionID: r.PathValue("submissionId")})
	switch {
	case err == nil:
		writeJSON(w, http.StatusOK, result)
	case errors.Is(err, ErrSubmissionNotFound):
		writeError(w, http.StatusNotFound, err)
	case errors.Is(err, ErrClaimLost):
		writeError(w, http.StatusConflict, err)
	default:
		writeError(w, http.StatusInternalServerError, err)
	}
}

func (t *transport) handleStream(w http.ResponseWriter, r *http.Request) {
	name, id := r.PathValue("name"), r.PathValue("id")
	if _, ok := t.rt.agents[name]; !ok {
		writeError(w, http.StatusNotFound, fmt.Errorf("%w: %q", ErrUnknownAgent, name))
		return
	}
	session := r.URL.Query().Get("session")
	if session == "" {
		session = "default"
	}
	key := SessionKey{Agent: name, Instance: InstanceID(id), Session: session}
	conv, err := t.rt.store.GetConversation(r.Context(), key)
	if err != nil {
		if errors.Is(err, ErrConversationNotFound) {
			writeError(w, http.StatusNotFound, err)
			return
		}
		writeError(w, http.StatusInternalServerError, err)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)

	// Replay from the offset, then tail live appends until the session goes
	// idle (no unsettled submissions) or the client disconnects. Reconnect,
	// catch-up, and multi-reader all reduce to "replay the log from N".
	ctx := r.Context()
	afterID := r.Header.Get("Last-Event-ID")
	for {
		busy, err := t.rt.sessionBusy(ctx, key)
		if err != nil {
			return
		}
		wake := t.rt.appendWait()
		recs, err := t.rt.Records(ctx, conv.ID, afterID)
		if err != nil {
			return
		}
		for _, rec := range recs {
			if err := writeSSE(w, rec); err != nil {
				return
			}
			afterID = rec.ID
		}
		if flusher != nil {
			flusher.Flush()
		}
		if len(recs) == 0 && !busy {
			return // caught up and idle: close cleanly
		}
		select {
		case <-ctx.Done():
			return
		case <-wake:
		case <-time.After(250 * time.Millisecond):
			// Fallback poll: appends may land via another process over the
			// same store.
		}
	}
}

// injectFn is the shared shape of Runtime.Steer and Runtime.FollowUp.
type injectFn func(ctx context.Context, req SteerRequest) error

// handleInject serves the steer and followup endpoints (ADR-0004: plain
// POSTs routed to the live run).
func (t *transport) handleInject(pick func(*Runtime) injectFn) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Body    string `json:"body"`
			Session string `json:"session,omitempty"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)).Decode(&body); err != nil {
			writeError(w, http.StatusBadRequest, fmt.Errorf("decode request body: %w", err))
			return
		}
		if body.Body == "" {
			writeError(w, http.StatusBadRequest, fmt.Errorf("%w: body is required", ErrInvalidDispatch))
			return
		}
		err := pick(t.rt)(r.Context(), SteerRequest{
			Agent:    r.PathValue("name"),
			Instance: InstanceID(r.PathValue("id")),
			Session:  body.Session,
			Body:     body.Body,
		})
		switch {
		case err == nil:
			writeJSON(w, http.StatusOK, map[string]string{"status": "injected"})
		case errors.Is(err, ErrUnknownAgent):
			writeError(w, http.StatusNotFound, err)
		case errors.Is(err, ErrNoRunInFlight):
			writeError(w, http.StatusConflict, err)
		default:
			writeError(w, http.StatusInternalServerError, err)
		}
	}
}

// writeSSE frames one record as an SSE event: id = record ID, event = kind,
// data = the record JSON. The wire format is the record schema.
func writeSSE(w http.ResponseWriter, rec Record) error {
	data, err := json.Marshal(rec)
	if err != nil {
		return fmt.Errorf("marshal record %s: %w", rec.ID, err)
	}
	_, err = fmt.Fprintf(w, "id: %s\nevent: %s\ndata: %s\n\n", rec.ID, rec.Kind, data)
	return err
}

func dispatchStatus(err error) int {
	switch {
	case errors.Is(err, ErrUnknownAgent):
		return http.StatusNotFound
	case errors.Is(err, ErrInvalidDispatch):
		return http.StatusBadRequest
	case errors.Is(err, ErrDispatchConflict):
		return http.StatusConflict
	default:
		return http.StatusInternalServerError
	}
}

func writeJSON[T any](w http.ResponseWriter, status int, v T) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]string{"error": err.Error()})
}

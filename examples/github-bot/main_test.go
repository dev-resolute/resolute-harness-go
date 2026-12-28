package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The bot's reply comes back from GitHub as a new issue_comment delivery.
// Dispatching it would make the bot answer itself without end.
func TestWebhookIgnoresTheBotsOwnComments(t *testing.T) {
	t.Parallel()
	// A nil Runtime makes any dispatch panic, so reaching 204 proves none happened.
	handler := &webhookHandler{botLogin: "triage-bot"}
	body := `{"action":"created","repository":{"full_name":"acme/website"},"issue":{"number":42},"comment":{"body":"Thanks, triaging","user":{"login":"Triage-Bot"}}}`
	req := httptest.NewRequest(http.MethodPost, "/webhooks/github", strings.NewReader(body))
	req.Header.Set("X-GitHub-Event", "issue_comment")
	rec := httptest.NewRecorder()

	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusNoContent {
		t.Fatalf("status = %d, want %d for the bot's own comment", rec.Code, http.StatusNoContent)
	}
}

func TestInstanceForKeepsReposApart(t *testing.T) {
	t.Parallel()
	a := instanceFor(issueRef{FullName: "a-b/c", Number: 42})
	b := instanceFor(issueRef{FullName: "a/b-c", Number: 42})
	if a == b {
		t.Fatalf("instanceFor(a-b/c#42) = instanceFor(a/b-c#42) = %q, want distinct instances", a)
	}
}

func TestWebhookRefusesARepositoryNameThatIsNotOwnerSlashRepo(t *testing.T) {
	t.Parallel()
	handler := &webhookHandler{}
	for _, name := range []string{"", "acme", "acme/web/site", "acme/../orgs", "acme/web site"} {
		body := fmt.Sprintf(`{"action":"created","repository":{"full_name":%q},"issue":{"number":42},"comment":{"body":"hi","user":{"login":"alice"}}}`, name)
		req := httptest.NewRequest(http.MethodPost, "/webhooks/github", strings.NewReader(body))
		req.Header.Set("X-GitHub-Event", "issue_comment")
		rec := httptest.NewRecorder()

		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusBadRequest {
			t.Errorf("full_name %q: status = %d, want %d", name, rec.Code, http.StatusBadRequest)
		}
	}
}

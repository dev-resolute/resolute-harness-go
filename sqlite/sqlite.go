// Package sqlite provides the batteries-included durable Store
// (modernc.org/sqlite — pure Go, no cgo, per ADR-0006). It passes the same
// exported conformance suite as the memory backend.
package sqlite

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	_ "modernc.org/sqlite" // database/sql driver

	harness "github.com/dev-resolute/resolute-harness-go"
)

// schemaVersion is stamped into PRAGMA user_version on initialization and
// checked on every open. Opening a database from a newer build fails with
// harness.ErrUnsupportedSchema instead of corrupting it.
const schemaVersion = 5

const schema = `
CREATE TABLE IF NOT EXISTS conversations (
	key         TEXT PRIMARY KEY,
	id          TEXT NOT NULL UNIQUE,
	agent       TEXT NOT NULL,
	instance    TEXT NOT NULL,
	session     TEXT NOT NULL,
	created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS records (
	seq             INTEGER PRIMARY KEY AUTOINCREMENT,
	id              TEXT NOT NULL UNIQUE,
	conversation_id TEXT NOT NULL,
	kind            TEXT NOT NULL,
	json            BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS records_by_conversation ON records(conversation_id, id);
CREATE TABLE IF NOT EXISTS submissions (
	seq              INTEGER PRIMARY KEY AUTOINCREMENT,
	id               TEXT NOT NULL UNIQUE,
	session_key      TEXT NOT NULL,
	agent            TEXT NOT NULL,
	instance         TEXT NOT NULL,
	session          TEXT NOT NULL,
	conversation_id  TEXT NOT NULL,
	status           TEXT NOT NULL,
	input_json       BLOB NOT NULL,
	attempt_count    INTEGER NOT NULL DEFAULT 0,
	attempt_id       TEXT NOT NULL DEFAULT '',
	owner_id         TEXT NOT NULL DEFAULT '',
	lease_expires_ns INTEGER NOT NULL DEFAULT 0,
	last_error       TEXT NOT NULL DEFAULT '',
	last_error_code  TEXT NOT NULL DEFAULT '',
	parent_submission_id TEXT NOT NULL DEFAULT '',
	parent_call_id   TEXT NOT NULL DEFAULT '',
	depth            INTEGER NOT NULL DEFAULT 0,
	pending_resume   INTEGER NOT NULL DEFAULT 0,
	wait_until_ns    INTEGER NOT NULL DEFAULT 0,
	cancel_requested INTEGER NOT NULL DEFAULT 0,
	execution_budget_json BLOB NOT NULL DEFAULT '{}',
	created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS submissions_by_session ON submissions(session_key, seq);
CREATE INDEX IF NOT EXISTS submissions_by_status ON submissions(status);
CREATE INDEX IF NOT EXISTS submissions_by_parent ON submissions(parent_submission_id);
CREATE TABLE IF NOT EXISTS attempts (
	seq           INTEGER PRIMARY KEY AUTOINCREMENT,
	id            TEXT NOT NULL,
	submission_id TEXT NOT NULL,
	owner_id      TEXT NOT NULL,
	started_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS attempts_by_submission ON attempts(submission_id, seq);
CREATE TABLE IF NOT EXISTS attachments (
	digest     TEXT PRIMARY KEY,
	media_type TEXT NOT NULL,
	size       INTEGER NOT NULL,
	data       BLOB NOT NULL
);
`

// Store is the SQLite implementation of harness.Store.
type Store struct {
	db *sql.DB
}

var _ harness.Store = (*Store)(nil)

// Open opens (creating if needed) the database at path and verifies the
// schema version. When path is an existing directory, the database file is
// "harness.db" inside it.
func Open(path string) (*Store, error) {
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		path = filepath.Join(path, "harness.db")
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, fmt.Errorf("open sqlite %s: %w", path, err)
	}
	// One writer connection keeps every statement serialized, which is all a
	// single-process v1 needs; WAL keeps readers cheap.
	db.SetMaxOpenConns(1)
	if _, err := db.Exec("PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000;"); err != nil {
		db.Close()
		return nil, fmt.Errorf("configure sqlite %s: %w", path, err)
	}

	var version int
	if err := db.QueryRow("PRAGMA user_version").Scan(&version); err != nil {
		db.Close()
		return nil, fmt.Errorf("read schema version of %s: %w", path, err)
	}
	switch version {
	case 0:
		if _, err := db.Exec(schema); err != nil {
			db.Close()
			return nil, fmt.Errorf("initialize schema in %s: %w", path, err)
		}
		if _, err := db.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion)); err != nil {
			db.Close()
			return nil, fmt.Errorf("stamp schema version in %s: %w", path, err)
		}
	case 1, 2, 3, 4:
		if err := migrateToV5(db, path, version); err != nil {
			db.Close()
			return nil, err
		}
	case schemaVersion:
		// Supported.
	default:
		db.Close()
		return nil, fmt.Errorf("%s has schema version %d, this build supports %d: %w",
			path, version, schemaVersion, harness.ErrUnsupportedSchema)
	}
	return &Store{db: db}, nil
}

// migrateToV5 upgrades older databases to the current schema inside one
// transaction, preserving the existing sequential migration chain.
func migrateToV5(db *sql.DB, path string, from int) error {
	tx, err := db.Begin()
	if err != nil {
		return fmt.Errorf("begin schema migration in %s: %w", path, err)
	}
	defer tx.Rollback()
	if from == 1 {
		// v1 -> v2: submissions gained last_error (HARNESS-12).
		if _, err := tx.Exec("ALTER TABLE submissions ADD COLUMN last_error TEXT NOT NULL DEFAULT ''"); err != nil {
			return fmt.Errorf("migrate schema v1->v2 in %s: %w", path, err)
		}
	}
	if from <= 2 {
		// v2 -> v3: submissions gained the parent-link and waiting-state
		// columns (HARNESS-15).
		for _, stmt := range []string{
			"ALTER TABLE submissions ADD COLUMN parent_submission_id TEXT NOT NULL DEFAULT ''",
			"ALTER TABLE submissions ADD COLUMN parent_call_id TEXT NOT NULL DEFAULT ''",
			"ALTER TABLE submissions ADD COLUMN depth INTEGER NOT NULL DEFAULT 0",
			"ALTER TABLE submissions ADD COLUMN pending_resume INTEGER NOT NULL DEFAULT 0",
			"ALTER TABLE submissions ADD COLUMN wait_until_ns INTEGER NOT NULL DEFAULT 0",
			"ALTER TABLE submissions ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0",
			"CREATE INDEX IF NOT EXISTS submissions_by_parent ON submissions(parent_submission_id)",
		} {
			if _, err := tx.Exec(stmt); err != nil {
				return fmt.Errorf("migrate schema v2->v3 in %s: %w", path, err)
			}
		}
	}
	if from <= 3 {
		if _, err := tx.Exec("ALTER TABLE submissions ADD COLUMN execution_budget_json BLOB NOT NULL DEFAULT '{}'"); err != nil {
			return fmt.Errorf("migrate schema v3->v4 in %s: %w", path, err)
		}
	}
	// v4 -> v5: submissions gained last_error_code.
	if _, err := tx.Exec("ALTER TABLE submissions ADD COLUMN last_error_code TEXT NOT NULL DEFAULT ''"); err != nil {
		return fmt.Errorf("migrate schema v4->v5 in %s: %w", path, err)
	}
	// user_version participates in the transaction (unlike journal_mode),
	// so the stamp commits or rolls back with the ALTERs.
	if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion)); err != nil {
		return fmt.Errorf("stamp schema version in %s: %w", path, err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit schema migration in %s: %w", path, err)
	}
	return nil
}

// Close releases the underlying database.
func (s *Store) Close() error {
	return s.db.Close()
}

// EnsureConversation implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) EnsureConversation(ctx context.Context, candidate harness.Conversation) (harness.Conversation, bool, error) {
	res, err := s.db.ExecContext(ctx, `
		INSERT INTO conversations (key, id, agent, instance, session, created_at)
		VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(key) DO NOTHING`,
		candidate.Key.String(), candidate.ID, candidate.Key.Agent,
		string(candidate.Key.Instance), candidate.Key.Session,
		candidate.CreatedAt.UTC().Format(time.RFC3339Nano))
	if err != nil {
		return harness.Conversation{}, false, fmt.Errorf("ensure conversation: %w", err)
	}
	inserted, err := res.RowsAffected()
	if err != nil {
		return harness.Conversation{}, false, fmt.Errorf("ensure conversation rows: %w", err)
	}
	if inserted == 1 {
		return candidate, true, nil
	}
	existing, err := s.GetConversation(ctx, candidate.Key)
	if err != nil {
		return harness.Conversation{}, false, err
	}
	return existing, false, nil
}

// GetConversation implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) GetConversation(ctx context.Context, key harness.SessionKey) (harness.Conversation, error) {
	var conv harness.Conversation
	var createdAt string
	err := s.db.QueryRowContext(ctx, `
		SELECT id, agent, instance, session, created_at FROM conversations WHERE key = ?`,
		key.String()).Scan(&conv.ID, &conv.Key.Agent, &conv.Key.Instance, &conv.Key.Session, &createdAt)
	if errors.Is(err, sql.ErrNoRows) {
		return harness.Conversation{}, harness.ErrConversationNotFound
	}
	if err != nil {
		return harness.Conversation{}, fmt.Errorf("get conversation %s: %w", key, err)
	}
	conv.CreatedAt, err = time.Parse(time.RFC3339Nano, createdAt)
	if err != nil {
		return harness.Conversation{}, fmt.Errorf("parse conversation created_at: %w", err)
	}
	return conv, nil
}

// AppendRecords implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) AppendRecords(ctx context.Context, conversationID string, recs []harness.Record) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin append: %w", err)
	}
	defer tx.Rollback()
	for _, rec := range recs {
		blob, err := json.Marshal(rec)
		if err != nil {
			return fmt.Errorf("marshal record %s: %w", rec.ID, err)
		}
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO records (id, conversation_id, kind, json) VALUES (?, ?, ?, ?)`,
			rec.ID, conversationID, string(rec.Kind), blob); err != nil {
			return fmt.Errorf("append record %s: %w", rec.ID, err)
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit append: %w", err)
	}
	return nil
}

// ReadRecords implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ReadRecords(ctx context.Context, conversationID string, afterID string) ([]harness.Record, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT json FROM records WHERE conversation_id = ? AND id > ? ORDER BY seq`,
		conversationID, afterID)
	if err != nil {
		return nil, fmt.Errorf("read records of %s: %w", conversationID, err)
	}
	defer rows.Close()
	var out []harness.Record
	for rows.Next() {
		var blob []byte
		if err := rows.Scan(&blob); err != nil {
			return nil, fmt.Errorf("scan record: %w", err)
		}
		var rec harness.Record
		if err := json.Unmarshal(blob, &rec); err != nil {
			return nil, fmt.Errorf("unmarshal record: %w", err)
		}
		out = append(out, rec)
	}
	return out, rows.Err()
}

// AdmitSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) AdmitSubmission(ctx context.Context, sub harness.Submission) (harness.Submission, error) {
	inputJSON, err := json.Marshal(sub.Input)
	if err != nil {
		return harness.Submission{}, fmt.Errorf("marshal input: %w", err)
	}
	budgetJSON, err := json.Marshal(sub.ExecutionBudget)
	if err != nil {
		return harness.Submission{}, fmt.Errorf("marshal execution budget: %w", err)
	}
	res, err := s.db.ExecContext(ctx, `
		INSERT INTO submissions (id, session_key, agent, instance, session, conversation_id,
			status, input_json, execution_budget_json, attempt_count, created_at,
			parent_submission_id, parent_call_id, depth, pending_resume, wait_until_ns, cancel_requested)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING`,
		sub.ID, sub.SessionKey.String(), sub.SessionKey.Agent, string(sub.SessionKey.Instance),
		sub.SessionKey.Session, sub.ConversationID, string(sub.Status), inputJSON, budgetJSON,
		sub.AttemptCount, sub.CreatedAt.UTC().Format(time.RFC3339Nano),
		sub.ParentSubmissionID, sub.ParentCallID, sub.Depth, sub.PendingResume,
		unixNanoOrZero(sub.WaitUntil), sub.CancelRequested)
	if err != nil {
		return harness.Submission{}, fmt.Errorf("admit submission %s: %w", sub.ID, err)
	}
	inserted, err := res.RowsAffected()
	if err != nil {
		return harness.Submission{}, fmt.Errorf("admit submission rows: %w", err)
	}
	existing, err := s.GetSubmission(ctx, sub.ID)
	if err != nil {
		return harness.Submission{}, err
	}
	if inserted == 0 {
		existingInput, err := json.Marshal(existing.Input)
		if err != nil {
			return harness.Submission{}, fmt.Errorf("marshal existing input: %w", err)
		}
		existingBudget, err := json.Marshal(existing.ExecutionBudget)
		if err != nil {
			return harness.Submission{}, fmt.Errorf("marshal existing execution budget: %w", err)
		}
		if string(existingInput) != string(inputJSON) || string(existingBudget) != string(budgetJSON) {
			return harness.Submission{}, harness.ErrDispatchConflict
		}
	}
	return existing, nil
}

const submissionColumns = `id, agent, instance, session, conversation_id, status,
	input_json, execution_budget_json, attempt_count, attempt_id, owner_id, lease_expires_ns, last_error, created_at,
	parent_submission_id, parent_call_id, depth, pending_resume, wait_until_ns, cancel_requested, last_error_code`

func scanSubmission(row interface{ Scan(...any) error }) (harness.Submission, error) {
	var sub harness.Submission
	var inputJSON, budgetJSON []byte
	var leaseNS, waitUntilNS int64
	var createdAt string
	err := row.Scan(&sub.ID, &sub.SessionKey.Agent, &sub.SessionKey.Instance, &sub.SessionKey.Session,
		&sub.ConversationID, &sub.Status, &inputJSON, &budgetJSON, &sub.AttemptCount, &sub.AttemptID,
		&sub.OwnerID, &leaseNS, &sub.LastError, &createdAt,
		&sub.ParentSubmissionID, &sub.ParentCallID, &sub.Depth, &sub.PendingResume,
		&waitUntilNS, &sub.CancelRequested, &sub.LastErrorCode)
	if err != nil {
		return harness.Submission{}, err
	}
	if err := json.Unmarshal(inputJSON, &sub.Input); err != nil {
		return harness.Submission{}, fmt.Errorf("unmarshal input of %s: %w", sub.ID, err)
	}
	if err := json.Unmarshal(budgetJSON, &sub.ExecutionBudget); err != nil {
		return harness.Submission{}, fmt.Errorf("unmarshal execution budget of %s: %w", sub.ID, err)
	}
	if leaseNS != 0 {
		sub.LeaseExpiresAt = time.Unix(0, leaseNS)
	}
	if waitUntilNS != 0 {
		sub.WaitUntil = time.Unix(0, waitUntilNS)
	}
	sub.CreatedAt, err = time.Parse(time.RFC3339Nano, createdAt)
	if err != nil {
		return harness.Submission{}, fmt.Errorf("parse created_at of %s: %w", sub.ID, err)
	}
	return sub, nil
}

// unixNanoOrZero encodes a timestamp as Unix nanoseconds, mapping the zero
// time to 0; scanSubmission decodes 0 back to the zero time.
func unixNanoOrZero(t time.Time) int64 {
	if t.IsZero() {
		return 0
	}
	return t.UnixNano()
}

// GetSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) GetSubmission(ctx context.Context, id string) (harness.Submission, error) {
	row := s.db.QueryRowContext(ctx,
		`SELECT `+submissionColumns+` FROM submissions WHERE id = ?`, id)
	sub, err := scanSubmission(row)
	if errors.Is(err, sql.ErrNoRows) {
		return harness.Submission{}, harness.ErrSubmissionNotFound
	}
	if err != nil {
		return harness.Submission{}, fmt.Errorf("get submission %s: %w", id, err)
	}
	return sub, nil
}

func (s *Store) querySubmissions(ctx context.Context, query string, args ...any) ([]harness.Submission, error) {
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []harness.Submission
	for rows.Next() {
		sub, err := scanSubmission(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, sub)
	}
	return out, rows.Err()
}

// ListRunnable implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ListRunnable(ctx context.Context) ([]harness.Submission, error) {
	subs, err := s.querySubmissions(ctx, `
		SELECT `+submissionColumns+` FROM submissions s
		WHERE s.status = 'queued' AND s.seq = (
			SELECT MIN(s2.seq) FROM submissions s2
			WHERE s2.session_key = s.session_key AND s2.status != 'settled')
		ORDER BY s.seq`)
	if err != nil {
		return nil, fmt.Errorf("list runnable: %w", err)
	}
	return subs, nil
}

// ListByStatus implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ListByStatus(ctx context.Context, status harness.SubmissionStatus) ([]harness.Submission, error) {
	subs, err := s.querySubmissions(ctx, `
		SELECT `+submissionColumns+` FROM submissions WHERE status = ? ORDER BY seq`,
		string(status))
	if err != nil {
		return nil, fmt.Errorf("list by status %s: %w", status, err)
	}
	return subs, nil
}

// ClaimSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ClaimSubmission(ctx context.Context, claim harness.SubmissionClaim) (harness.Submission, error) {
	// Capture PendingResume before the claim consumes it: the returned row
	// carries it so the drive branches Resume vs Prompt on it; the stored
	// row clears it (see the memory store for the rationale).
	var pendingResume bool
	err := s.db.QueryRowContext(ctx, `SELECT pending_resume FROM submissions WHERE id = ?`, claim.SubmissionID).Scan(&pendingResume)
	if errors.Is(err, sql.ErrNoRows) {
		return harness.Submission{}, harness.ErrSubmissionNotFound
	}
	if err != nil {
		return harness.Submission{}, fmt.Errorf("read pending resume for claim %s: %w", claim.SubmissionID, err)
	}
	// A resume claim (pending_resume set) does not increment attempt_count:
	// it re-drives a parked parent, not a failed attempt (see the memory
	// store). SET expressions evaluate against the pre-update row.
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET status = 'running', attempt_id = ?, owner_id = ?,
			lease_expires_ns = ?, attempt_count = attempt_count + CASE WHEN pending_resume = 0 THEN 1 ELSE 0 END,
			pending_resume = 0
		WHERE id = ? AND status = 'queued'`,
		claim.AttemptID, claim.OwnerID, claim.LeaseExpiresAt.UnixNano(), claim.SubmissionID)
	if err != nil {
		return harness.Submission{}, fmt.Errorf("claim %s: %w", claim.SubmissionID, err)
	}
	if err := casApplied(res, s.submissionExists(ctx, claim.SubmissionID)); err != nil {
		return harness.Submission{}, err
	}
	sub, err := s.GetSubmission(ctx, claim.SubmissionID)
	if err != nil {
		return harness.Submission{}, err
	}
	sub.PendingResume = pendingResume
	return sub, nil
}

// casApplied maps a zero-row UPDATE to the right sentinel: the submission is
// either missing or in the wrong state.
func casApplied(res sql.Result, exists error) error {
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("cas rows affected: %w", err)
	}
	if affected == 1 {
		return nil
	}
	if exists != nil {
		return exists
	}
	return harness.ErrClaimLost
}

// submissionExists returns nil when the submission exists,
// ErrSubmissionNotFound when it does not, or the error of a failed check.
func (s *Store) submissionExists(ctx context.Context, id string) error {
	var one int
	err := s.db.QueryRowContext(ctx, `SELECT 1 FROM submissions WHERE id = ?`, id).Scan(&one)
	if errors.Is(err, sql.ErrNoRows) {
		return harness.ErrSubmissionNotFound
	}
	if err != nil {
		return fmt.Errorf("check submission %s exists: %w", id, err)
	}
	return nil
}

// StartAttempt implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) StartAttempt(ctx context.Context, attempt harness.Attempt) error {
	if err := s.submissionExists(ctx, attempt.SubmissionID); err != nil {
		return err
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO attempts (id, submission_id, owner_id, started_at) VALUES (?, ?, ?, ?)`,
		attempt.ID, attempt.SubmissionID, attempt.OwnerID,
		attempt.StartedAt.UTC().Format(time.RFC3339Nano))
	if err != nil {
		return fmt.Errorf("start attempt %s: %w", attempt.ID, err)
	}
	return nil
}

// ListAttempts implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ListAttempts(ctx context.Context, submissionID string) ([]harness.Attempt, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT id, submission_id, owner_id, started_at FROM attempts
		WHERE submission_id = ? ORDER BY seq`, submissionID)
	if err != nil {
		return nil, fmt.Errorf("list attempts of %s: %w", submissionID, err)
	}
	defer rows.Close()
	var out []harness.Attempt
	for rows.Next() {
		var att harness.Attempt
		var startedAt string
		if err := rows.Scan(&att.ID, &att.SubmissionID, &att.OwnerID, &startedAt); err != nil {
			return nil, fmt.Errorf("scan attempt: %w", err)
		}
		att.StartedAt, err = time.Parse(time.RFC3339Nano, startedAt)
		if err != nil {
			return nil, fmt.Errorf("parse attempt started_at: %w", err)
		}
		out = append(out, att)
	}
	return out, rows.Err()
}

// RenewLease implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) RenewLease(ctx context.Context, renewal harness.LeaseRenewal) error {
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET lease_expires_ns = ?
		WHERE id = ? AND status = 'running' AND attempt_id = ?`,
		renewal.LeaseExpiresAt.UnixNano(), renewal.SubmissionID, renewal.AttemptID)
	if err != nil {
		return fmt.Errorf("renew lease of %s: %w", renewal.SubmissionID, err)
	}
	return casApplied(res, s.submissionExists(ctx, renewal.SubmissionID))
}

// ListExpiredLeases implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ListExpiredLeases(ctx context.Context, now time.Time) ([]harness.Submission, error) {
	subs, err := s.querySubmissions(ctx, `
		SELECT `+submissionColumns+` FROM submissions
		WHERE status = 'running' AND lease_expires_ns <= ? ORDER BY seq`,
		now.UnixNano())
	if err != nil {
		return nil, fmt.Errorf("list expired leases: %w", err)
	}
	return subs, nil
}

// ReleaseSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ReleaseSubmission(ctx context.Context, release harness.SubmissionRelease) error {
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET status = 'queued', attempt_id = '', owner_id = '', lease_expires_ns = 0,
			last_error_code = CASE WHEN ? = '' THEN last_error_code ELSE ? END,
			last_error = CASE WHEN ? = '' THEN last_error ELSE ? END
		WHERE id = ? AND status = 'running' AND attempt_id = ?`,
		release.LastError, release.LastErrorCode, release.LastError, release.LastError, release.SubmissionID, release.AttemptID)
	if err != nil {
		return fmt.Errorf("release %s: %w", release.SubmissionID, err)
	}
	return casApplied(res, s.submissionExists(ctx, release.SubmissionID))
}

// WaitSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) WaitSubmission(ctx context.Context, wait harness.SubmissionWait) error {
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET status = 'waiting', attempt_id = '', owner_id = '',
			lease_expires_ns = 0, pending_resume = 1, wait_until_ns = ?
		WHERE id = ? AND status = 'running' AND attempt_id = ?`,
		unixNanoOrZero(wait.WaitUntil), wait.SubmissionID, wait.AttemptID)
	if err != nil {
		return fmt.Errorf("wait %s: %w", wait.SubmissionID, err)
	}
	return casApplied(res, s.submissionExists(ctx, wait.SubmissionID))
}

// ResumeSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ResumeSubmission(ctx context.Context, submissionID string) error {
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET status = 'queued', wait_until_ns = 0
		WHERE id = ? AND status = 'waiting'`,
		submissionID)
	if err != nil {
		return fmt.Errorf("resume %s: %w", submissionID, err)
	}
	return casApplied(res, s.submissionExists(ctx, submissionID))
}

// ListChildSubmissions implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ListChildSubmissions(ctx context.Context, parentSubmissionID string) ([]harness.Submission, error) {
	subs, err := s.querySubmissions(ctx, `
		SELECT `+submissionColumns+` FROM submissions WHERE parent_submission_id = ? ORDER BY seq`,
		parentSubmissionID)
	if err != nil {
		return nil, fmt.Errorf("list children of %s: %w", parentSubmissionID, err)
	}
	return subs, nil
}

// ListExpiredWaits implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ListExpiredWaits(ctx context.Context, now time.Time) ([]harness.Submission, error) {
	subs, err := s.querySubmissions(ctx, `
		SELECT `+submissionColumns+` FROM submissions
		WHERE status = 'waiting' AND wait_until_ns != 0 AND wait_until_ns <= ? ORDER BY seq`,
		now.UnixNano())
	if err != nil {
		return nil, fmt.Errorf("list expired waits: %w", err)
	}
	return subs, nil
}

// CancelSubmission implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) CancelSubmission(ctx context.Context, submissionID, reason string) (wasRunning bool, err error) {
	// The settle-or-flag decision must be linearizable: a concurrent
	// WaitSubmission landing between a status read and the UPDATEs must not
	// make a live submission look terminal. One BEGIN IMMEDIATE transaction
	// holds the write lock across the read-decide-write (safe: the pool is a
	// single connection).
	conn, err := s.db.Conn(ctx)
	if err != nil {
		return false, fmt.Errorf("cancel %s conn: %w", submissionID, err)
	}
	defer conn.Close()
	if _, err := conn.ExecContext(ctx, "BEGIN IMMEDIATE"); err != nil {
		return false, fmt.Errorf("cancel %s begin: %w", submissionID, err)
	}
	committed := false
	defer func() {
		if !committed {
			if _, rbErr := conn.ExecContext(context.Background(), "ROLLBACK"); rbErr != nil && err == nil {
				err = fmt.Errorf("cancel %s rollback: %w", submissionID, rbErr)
			}
		}
	}()

	var status harness.SubmissionStatus
	err = conn.QueryRowContext(ctx, `SELECT status FROM submissions WHERE id = ?`, submissionID).Scan(&status)
	if errors.Is(err, sql.ErrNoRows) {
		return false, harness.ErrSubmissionNotFound
	}
	if err != nil {
		return false, fmt.Errorf("cancel %s read: %w", submissionID, err)
	}
	switch status {
	case harness.StatusQueued, harness.StatusWaiting:
		if _, err := conn.ExecContext(ctx, `
			UPDATE submissions SET status = 'settled', last_error = ?,
				pending_resume = 0, wait_until_ns = 0
			WHERE id = ?`,
			reason, submissionID); err != nil {
			return false, fmt.Errorf("cancel %s: %w", submissionID, err)
		}
	case harness.StatusRunning:
		// A running submission is only flagged; the owning coordinator
		// cancels the run context and settles it. Retain the first reason so
		// recovery can reproduce the same bounded terminal cause.
		if _, err := conn.ExecContext(ctx, `
			UPDATE submissions SET cancel_requested = 1,
				last_error = CASE WHEN cancel_requested = 0 THEN ? ELSE last_error END
			WHERE id = ?`,
			reason, submissionID); err != nil {
			return false, fmt.Errorf("cancel %s: %w", submissionID, err)
		}
		wasRunning = true
	default: // terminalizing or settled — already terminal
		return false, harness.ErrClaimLost
	}
	if _, err := conn.ExecContext(ctx, "COMMIT"); err != nil {
		return false, fmt.Errorf("cancel %s commit: %w", submissionID, err)
	}
	committed = true
	return wasRunning, nil
}

// ReserveSettlement implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) ReserveSettlement(ctx context.Context, submissionID, attemptID string) error {
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET status = 'terminalizing'
		WHERE id = ? AND status = 'running' AND attempt_id = ?`,
		submissionID, attemptID)
	if err != nil {
		return fmt.Errorf("reserve settlement of %s: %w", submissionID, err)
	}
	return casApplied(res, s.submissionExists(ctx, submissionID))
}

// FinalizeSettlement implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) FinalizeSettlement(ctx context.Context, submissionID string) error {
	res, err := s.db.ExecContext(ctx, `
		UPDATE submissions SET status = 'settled'
		WHERE id = ? AND status IN ('terminalizing', 'settled')`,
		submissionID)
	if err != nil {
		return fmt.Errorf("finalize settlement of %s: %w", submissionID, err)
	}
	return casApplied(res, s.submissionExists(ctx, submissionID))
}

// PutAttachment implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) PutAttachment(ctx context.Context, mediaType string, data []byte) (harness.AttachmentRef, error) {
	sum := sha256.Sum256(data)
	ref := harness.AttachmentRef{
		Digest:    "sha256:" + hex.EncodeToString(sum[:]),
		MediaType: mediaType,
		Size:      int64(len(data)),
	}
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO attachments (digest, media_type, size, data) VALUES (?, ?, ?, ?)
		ON CONFLICT(digest) DO NOTHING`,
		ref.Digest, ref.MediaType, ref.Size, data)
	if err != nil {
		return harness.AttachmentRef{}, fmt.Errorf("put attachment: %w", err)
	}
	return ref, nil
}

// GetAttachment implements the corresponding harness.Store method; semantics
// are specified on the contract and pinned by the conformance suite.
func (s *Store) GetAttachment(ctx context.Context, digest string) (harness.Attachment, error) {
	var att harness.Attachment
	err := s.db.QueryRowContext(ctx, `
		SELECT digest, media_type, size, data FROM attachments WHERE digest = ?`, digest).
		Scan(&att.Ref.Digest, &att.Ref.MediaType, &att.Ref.Size, &att.Data)
	if errors.Is(err, sql.ErrNoRows) {
		return harness.Attachment{}, harness.ErrAttachmentNotFound
	}
	if err != nil {
		return harness.Attachment{}, fmt.Errorf("get attachment %s: %w", digest, err)
	}
	return att, nil
}

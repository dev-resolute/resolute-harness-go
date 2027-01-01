# Changelog

## [0.9.1] - 2027-01-01

### Changed

- **A turn's end says when no thinking control was sent.**
  `TurnEndedPayload.ThinkingSent` is now a `*string`. A turn whose message
  ended always records `thinkingSent`, empty when the request carried none
  (the model takes none, or thinking is off), so a reader can tell that from
  a record that does not say. It stays absent when the provider call failed.
  0.9.0 left it out in both cases.

## [0.9.0] - 2027-01-01

### Added

- **A turn's end records the thinking control the provider was sent.**
  `TurnEndedPayload.ThinkingSent` (`thinkingSent` in the record) is what the
  provider reports: a level (`low`), a token budget (`4000 tokens`) or a
  switch (`on`, `off`). It can differ from `AgentRuntimeConfig.Thinking`,
  which a provider fits to the model. It is absent when the request carried
  none or the call failed.

### Changed

- Requires `resolute-llm-go` v0.17.0 and `resolute-agent-core-go` v0.15.0.

## [0.8.1] - 2026-12-28

> This section also holds what was released as 0.8.0.

> Needs the llm-go release that adds `llm.CauseOf`; the dependency is not
> bumped yet.

### Added

- **Settled error codes that name the model failure.** `model_key_rejected`
  (the provider refused the key or credentials) and `model_not_found` (no such
  model or endpoint) settle on the first attempt. `model_unreachable` (the
  provider's address did not resolve, refused the connection or timed out) is
  still retried, and replaces `attempt_budget_exhausted` when the last
  attempt failed that way. The settled `error` text keeps the provider's own
  answer.
- **`Submission.LastErrorCode` and `SubmissionRelease.LastErrorCode`.** The
  code travels with the durable last error, so the cause survives re-claims
  and restarts. The store conformance suite checks it.

### Changed

- **A wrong key or model name on an OpenAI-compatible provider no longer
  burns the attempt budget.** With the llm-go change, 401, 403 and 404 are
  fatal there: such a run settled as `attempt_budget_exhausted` after every
  attempt and now settles on the first, as `model_key_rejected`,
  `model_not_found`, or `run_failed` for a 403 that is not in the provider's
  own error format.
- **Some `run_failed` settlements have a more specific code.** Gemini's
  rejected-key and unknown-model failures were `run_failed` and are now
  `model_key_rejected` / `model_not_found`. Callers that branch on
  `run_failed` for these need the new codes.
- **SQLite schema version 5.** `submissions` gains `last_error_code`; older
  databases migrate on open. A database opened by this build can no longer be
  opened by an older one.
- **Custom `Store` implementations must persist `LastErrorCode`** with
  `LastError` on release. One that does not still works, but exhausted
  budgets keep settling as `attempt_budget_exhausted`.
- **A result schema that does not compile is refused at dispatch**
  (`ErrInvalidDispatch`) instead of after the run.
- **The HTTP transport refuses request bodies over 8 MiB.**
- **`AppendRecords` rejects a record ID that was already appended**, on the
  memory store too. Custom `Store` implementations should do the same; the
  conformance suite checks it.
- **Examples.** The keyless providers put the tool name and arguments on the
  tool-call end event, so their tools run. `github-bot` ignores its own
  comments (`GITHUB_BOT_LOGIN`), requires `GITHUB_BOT_LOGIN` and
  `GITHUB_WEBHOOK_SECRET` when `GITHUB_TOKEN` is set, checks the repository
  name, and names instances `owner_repo-42` so two repositories never share
  one.

### Fixed

- **A submission for an agent that is no longer registered settles failed**
  (`run_failed`, `unknown agent`) instead of crashing the process on every
  restart.
- **A settlement that fails after its reservation is retried** by the running
  process with the run's real outcome, instead of staying `terminalizing`
  until the next restart.
- **Children cancelled by an expired wait get their settled record**, so
  `Wait` on them returns. Startup repairs any cancelled row that lost its
  record, not only operator cancels, and no longer announces an
  already-recorded cancellation again.
- **One spawned call gets one `tool_outcome`.** The settlement wake and wait
  expiry no longer race inside one process.
- **Cancelling a queued submission no longer closes another submission's
  live turn.**
- **A transient provider error on a result-correction turn is retried** like
  the first prompt.
- **An interceptor's own error after the model call is the turn's outcome**,
  and calling `next` twice returns an error instead of panicking.
- **SQLite: a failed existence check returns its error** instead of
  `ErrClaimLost`, and claiming an unknown submission returns
  `ErrSubmissionNotFound`, as the memory store does.

## [0.7.1] - 2026-12-24

### Fixed

- **A tool call with cut-off arguments no longer crashes the process.** A
  provider that passed on arguments that aren't valid JSON made the engine
  panic while recording the call, which took every session in the process down.
  With agent-core v0.14.1, only that call fails, and the model is told why. The
  record has `{}` in place of the arguments.
- **A refused call gets its `tool_outcome`.** Calls that agent-core turns down
  before executing them, such as those to an unknown tool, had none. The next
  submission then took them for interrupted ones. Observers get a
  `ToolCallEndedEvent` for them too.
- **A slow store no longer costs records.** agent-core v0.14.1 waits for the
  engine instead of dropping tool calls, their results and answers.

## [0.6.3] - 2026-10-14

### Changed

- **agent-core v0.13.1 / llm-go v0.14.0.** Picks up Gemini 4 (argon)
  support: `gemini/gemini-4-argon` now classifies correctly (thinkingLevel
  enum, strict tool sampling, signed-replay tool-call IDs, vision).
  Live-gate verified against argon (coder example, all three scenarios).

## [0.6.2] - 2026-09-20

### Added

- **`AgentRuntimeConfig.Thinking`.** The reasoning level forwarded to
  agent-core as `DefaultThinking` and sent on every `LLMRequest` from both
  the prompt engine and the `Compact` path. Previously the harness never set
  it, so every request left as `llm.ThinkingOff` regardless of the model. The
  zero value keeps that behaviour; agent-core still downgrades to off for a
  provider whose `Capabilities` report no thinking support.

## [0.6.1] - 2026-09-20

### Changed

- **`resolute-agent-core-go` v0.12.0 → v0.13.0, `resolute-llm-go` v0.12.0 →
  v0.13.0.** Dependency bump only — no harness code changes. The upstream
  0.84.2–0.86.0 port triage found no harness-side items: steer/follow-up
  bypassing input handlers (#8718) presupposes pi's extension `input` hook,
  which has no resolute equivalent (all injection paths route uniformly
  through agent-core's prompt), `user_bash` is a pi-extension concept, and
  session stores here already read metadata only (#9601). Consumers pick up
  the per-model compaction budgets, truncated-summary guard, tool-schema
  registration validation, and provider fixes through the bump.

## [0.6.0] - 2026-08-09

> **Requires migration (SQLite):** the store schema moves to v3 — six new
> `submissions` columns (parent link, depth, pending-resume, wait bound,
> cancel flag). `sqlite.Open` migrates v1/v2 databases in place on first
> open; the migration is one-way, so builds older than v0.6.0 refuse a
> migrated database. Requires `resolute-agent-core-go` **v0.11.0** (the
> `ToolResult.Suspend` / `Agent.Resume` suspension primitives, AGENT-25).

### Added

- **Durable subagents (HARNESS-15): the `task` tool.** An agent with a
  `Config.Subagents` policy entry gets an injected `task` tool; calling it
  admits one durable child submission of a policy-allowed definition
  (`SubagentPolicy` maps parent name → spawnable names, validated at
  `NewRuntime`) and suspends the parent at the transcript level via
  agent-core's `ToolResult.Suspend`. Spawn is exactly-once via
  `DispatchID = parentSubmissionID + ":" + callID`. `SubagentLimits` bound
  the fan-out: `MaxChildrenPerRun` (default 8; overflow is an immediate
  error result, never a suspension), `MaxDepth` (default 1 — children get
  no task tool), `MaxWait` (default 0 = unbounded), and `OnParentTerminal`
  (v1: `CancelChildren`). `AgentDefinition` gains an optional `Description`
  field, surfaced to parent models in the task tool's schema as routing
  metadata.
- **`waiting` submission state.** A suspended parent CAS-transitions
  running→waiting: the lease is released, no heartbeat runs, and the
  startup reconciler's interrupted-running reclaim skips it. Resume drives
  are new attempts that do not consume the failure-attempt budget.
- **The settlement wake.** A settling child appends the parent's pending
  `tool_outcome` — the child's final answer, its validated structured
  result, or on failure an `isError` outcome carrying the child's error,
  error code, and partial final text — and requeues the parent once its
  last child settles. The wake is the second sanctioned out-of-band record
  author after the dangling-call reconciler, and is replayed on the
  recovery path when the in-reservation wake was missed.
- **Resume drives.** A woken parent is re-driven via agent-core's
  `Agent.Resume`, continuing the turn with the landed outcome in context;
  a resumed turn can suspend again. Observers see `OperationStarted/Ended`
  with operation `"resume"`.
- **Records: `task_spawned` and `ConversationCreatedPayload.ParentRef`.**
  The parent conversation records every spawn (`task_spawned`, authored
  after the `assistant_tool_call` by construction, with park-time and
  wake-time repair from durable child state); the child conversation's
  `conversation_created` carries the upward `ParentRef` link. `Submission`
  gains `ParentSubmissionID`/`ParentCallID`/`Depth`/`PendingResume`, and
  `Dispatch` gains a `Parent *SpawnParent` for admission-time linking.
- **Observer events:** `SubmissionSpawnedEvent` (a task call admitted a
  child), `SubmissionWaitingEvent` (a run parked), `SubmissionResumedEvent`
  (a wake requeued a parent).
- **Reconciler suspension exemption.** The dangling-call reconciler no
  longer error-synthesizes an outcome for a pending `assistant_tool_call`
  that names a spawned task call — that call is a suspension point, not a
  crash remnant.
- **Wait expiry.** `MaxWait`-bounded suspensions are scanned on the claim
  ticker; a lapsed wait lands an error `tool_outcome` for the pending call,
  cancels the children still in flight, and resumes the parent.
- **Orphan cascade.** A parent that settles terminally with live children
  cancels them (`OnParentTerminal: CancelChildren`): queued/waiting
  children settle cancelled directly, running children get
  `CancelRequested` and are cancelled by their owning coordinator.
- **Store contract additions:** `WaitSubmission` (running→waiting CAS),
  `ResumeSubmission` (waiting→queued CAS), `ListChildSubmissions`,
  `ListExpiredWaits`, and `CancelSubmission` (queued/waiting settle
  directly; running get `CancelRequested`). Memory and SQLite implement
  them; the exported conformance suite pins them, so third-party adapters
  must too.

### Changed

- **`ClaimSubmission` consumes `PendingResume`.** A wake sets
  `PendingResume` before requeueing; the flag survives the requeue, the
  claiming row carries it (the drive branches resume vs prompt on it), and
  the stored row clears it on claim — exactly one claimed drive sees the
  resume marker.

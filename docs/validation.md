# Validation

Run validation from the repository root with the Python environment at
`api/.venv`. Use repository-local or disposable data only; never point these
commands at production state or credentials.

## Supported commands

| Command | Purpose |
| --- | --- |
| `make dev-lint` | Runs Ruff against the API source and tests. |
| `make dev-test` | Runs the complete pytest suite in the local environment. |
| `make dev-check` | Runs lint followed by the complete pytest suite. |
| `make replay-test` | Runs deterministic runtime scenarios against disposable SQLite databases. |
| `make process-naming-check` | Checks added source text for reserved internal naming. |
| `make smoke` | Exercises an already-running service through its local HTTP API. |

## Deterministic replay

`make replay-test` loads the repository-local scenarios in
[`api/replay/runtime/v1`](../api/replay/runtime/v1). Each scenario uses clean
SQLite files under a temporary directory, normalizes generated identifiers and
timestamps, and compares the result with its stored structural snapshot.

Replay requires no deployed stack, external provider, network service, or
credentials. Temporary databases are removed when the run finishes.

## Local smoke validation

`make smoke` expects Cognitive Runtime to be running. It uses
`http://127.0.0.1:4371` by default; override the base URL with `CR_BASE`:

```bash
CR_BASE=http://127.0.0.1:4371 make smoke
```

The smoke command checks health, interaction governance, persona containment,
restraint, and a runtime turn/session integration path. It uses fixed local
payloads and requires `curl` and `jq`; it does not start the service.

## Operator checks

- Check `GET /healthz` before evaluating deeper behavior.
- Verify the companion SQLite path and mounted directory are writable.
- Exercise each enabled policy endpoint directly with bounded non-production
  inputs.
- Verify `POST /v1/companion/profile/compile` when companion composition is in
  use.
- When Cognitive Runtime is consumed by Chat Orchestrator, inspect the related
  bounded request trace through Basic Memory Store at
  `GET /v1/traces/{request_id}`.

## Privacy and failure expectations

Persisted runtime event payloads must not contain raw user text, private
memory, hidden reasoning, credentials, raw exception text, or internal
delivery identifiers. Validation must not use production data, databases, or
credentials.

Optional integration failures must remain bounded and must fail closed or
degrade according to their documented contract. Validation output should not
include unrestricted dependency responses or stack traces.

## MCP write proposals

Run the focused synthetic contract tests with:

```bash
api/.venv/bin/python -m pytest -q api/tests/test_mcp_write_proposals.py
```

The suite exercises spreadsheet row append, GitHub issue comment, and an
unfamiliar nested operation through the same proposal endpoint. It covers
complete Unicode/long payload readback after reopening storage, schema
validation and missing fields, correction and stale revisions, cancellation,
expiry, scope isolation, legacy-confirmation rejection, concurrent revision and
dispatch requests, terminal outcome retries, unsupported verification, additive
schema upgrade, retention, and argument exclusion from runtime events.
It also covers ID-free lookup, empty and ambiguous results, exact-scope and
current-turn isolation, accepted approval binding, and competing lookup,
revision, cancellation and confirmation requests.

`test_http_process_restart_lookup_and_concurrent_dispatch` starts and stops real
local Uvicorn processes against the disposable test databases. It recovers a
clarification-required proposal without an ID, corrects it, restarts again,
and checks exact revision-2 Unicode descriptor readback. Four competing HTTP
dispatch requests grant exactly one reservation; a further process restart
preserves the unknown effect and prevents repeat dispatch. No MCP tool executes.

For a disposable HTTP proof, start the existing API with both
`COGNITIVE_RUNTIME_DB_PATH` and `COMPANION_CONTRACTS_DB_PATH` pointing into a new
temporary directory, then run `CR_BASE=http://127.0.0.1:<port> make smoke`.
Prepare a synthetic proposal, stop that local process, and restart it against
the same temporary databases. Read the exact descriptor back, complete the
originating turn, start a confirmation turn, and confirm that revision. Race
several identical dispatch requests: exactly one may return
`dispatch_allowed: true`; subsequent reads must say `dispatch_unknown` until an
outcome is reported. Report `unknown` and verify a repeated dispatch is rejected.
Do not execute a real MCP tool during this proof. Stop the disposable service
and remove its temporary state afterward.

The proposal contract tests and HTTP proof establish runtime behavior only.
They do not demonstrate live voice transcription, provider tool selection, or
real Sheets/GitHub effects. Tool-specific verification is unsupported; tests
must not treat an executor's completed report as independently verified state.

`test_http_all_supported_surfaces_require_exact_confirmation` exercises all 23
documented conversation surface identifiers and any additional registered
surface through a real disposable HTTP process. It resolves each persona from
the runtime instead of supplying a developer identity. For GitHub comments,
spreadsheet appends and an unfamiliar nested tool, it checks pending lookup,
preparation, revision, stale and same-turn approval rejection, cancellation,
single dispatch reservation and unknown-effect no-retry behavior. No external
tool executes. Unknown and unregistered surfaces retain their rejection tests.
An existing-storage test verifies that missing bindings are added at startup
without replacing a customized binding. MCP policy uses the surface and persona
registries, rather than maintaining a second subset of supported identities.

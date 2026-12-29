---
name: test-changes
description: Check a Fed-BioMed change is tested (unit, functional, e2e), doesn't break dependent components (researcher ↔ node ↔ GUI) and bumps format versions. Use for "test my changes", "is this covered", "does this break the node", or before a PR.
---

# Test changes (Fed-BioMed)

Rules: `AGENTS.md` (cite, don't repeat). `fedbiomed/...` = `packages/fedbiomed/src/fedbiomed/`.
Write tests; don't fix product code unless asked, report it. Ask before running e2e.

## Steps

1. **Scope:** `git diff develop...HEAD` + `git diff HEAD` (PR: `gh pr diff <N>`; base `master` for `hotfix/*`).
2. **Map:** for each changed message field, public API, config key, DB field or REST route,
   grep all packages for producer and consumer. Both sides must agree.
3. **Chains** (must stay consistent):
   - Messages: `common/message.py` ↔ `transport/protocols/researcher.proto` (`python scripts/protoc.py`) ↔ researcher builders (`researcher/requests/`, `federated_workflows/`, `secagg/`) ↔ node consumers (`node/node.py`, `round.py`, `jobs/`, `secagg/`, n2n `requests/`) ↔ reply parsed by researcher.
   - Training args: `common/training_args.py` ↔ `common/training_plans/` ↔ `Experiment` ↔ `node/round.py`.
   - Payloads: `common/serializer.py` types ↔ params, aux vars, analytics results.
   - Config: `*/config.py` keys ↔ `migrate()` ↔ CLI/GUI.
   - Node DB: `node/db_entries.py`, `common/db.py`, dataset/secagg/channel/state managers ↔ `packages/node-api/` ↔ `packages/node-ui/ui/`.
   - Breakpoints: saved state ↔ `load_breakpoint`.
   - Plan approval: hash input in `node/training_plan_security_manager.py` ↔ approved plans (security-sensitive).

   Report each break as producer `file:line` → consumer `file:line` + runtime failure.
4. **Versions** (`common/constants.py`; semantics in `common/utils/_versions.py`: major halts, minor warns):
   - Message/proto → `__messaging_protocol_version__` (always major) + regenerated `_pb2` + `docs/user-guide/deployment/versions.md`.
   - Config → `__node_config_version__` / `__researcher_config_version__` + `migrate()`.
   - Breakpoints → `__breakpoints_version__`. Node state → `__node_state_version__`.
   - Secagg/n2n DB element → `__secagg_element_version__` / `__n2n_channel_element_version__`.
   - DB tables (`*Entry` models) → revision in `{node,researcher}/migrations/versions/`, none in a hotfix (`docs/developer/database-migrations.md`); run `packages/node-api/tests/test_database_schema.py`.
   - Release → `fedbiomed/__init__.py` + pins (`release-version-check.yml`).

   On a bump, test both: old major rejected, old minor loads.
5. **Needed tests:**
   - Unit (`packages/<pkg>/tests/`, `tests/README.md`, `testsupport/`): new code, bug fixes, error paths, message round-trip (`test_message.py`, `test_serializer.py`).
   - Functional (`packages/fedbiomed/tests/functional/`, when present): node behaviour reachable by a request. Harness API only, no patching internals; validation changes → `test_protocol.py`.
   - E2E (`tests/end2end/e2e_*.py`): user-visible researcher+node workflow. Extend existing files.
   - Compatibility (`tests/compatibility/`): packaging, imports, entry points.
6. **Write** missing tests, one behaviour each. Chain tests use the real builder → serializer → handler; mocking one side proves nothing.
7. **Run:** changed test files one at a time, then `python -m pytest packages/fedbiomed/tests/functional`, then `ruff check` + `ruff format --check` on touched files. Name e2e files and ask before running.

## Report

```text
## Test check: <branch> (base: develop)
### Chains: ok / N broken
- `node/round.py:210` reads `foo` ← `_experiment.py:530` never sends it: round fails.
### Versions
- messaging protocol 8 → 9 needed (TrainRequest.foo); not bumped.
### Coverage
| Change | Unit | Functional | E2E |
### Tests added
### Checks run (and skipped)
```

## Maintaining this skill

If during a task you find a path, chain, version constant or test level here is wrong, moved
or missing, propose the edit and **ask the user to validate before writing it**. Edits must
be concise and token-light: one line per fact, no examples or prose that the code already shows.

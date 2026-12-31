# AGENTS.md — Fed-BioMed

Guidance for AI coding agents working in this repository. For full details, see
`CODING_RULES.md`, `CONTRIBUTING.md`, `tests/README.md` and `docs/developer/`.

## Project overview

Fed-BioMed is an open-source federated learning framework for healthcare. A **researcher** executes federated requests for analytics and data discovery, writes training plans and runs experiments. **Nodes** (hospitals) hold the data locally and run approved training plans. Only model updates leave the node.

Monorepo managed as a pdm workspace. Source code lives in three packages under `packages/`;
paths below marked `fedbiomed/...` are relative to `packages/fedbiomed/src/`.

| Path | What it contains |
|---|---|
| `fedbiomed/common/` | Shared code: messages, exceptions, constants, datasets/dataloaders, training plans, optimizers, secagg, privacy (DP), logger, DB |
| `fedbiomed/node/` | Node runtime: request handling, rounds, dataset manager, training plan approval (`training_plan_security_manager.py`), secagg |
| `fedbiomed/researcher/` | `Experiment` / federated workflows, aggregators (`fedavg`, `scaffold`), strategies, monitor |
| `fedbiomed/transport/` | gRPC client/server; protocol in `protocols/researcher.proto` |
| `packages/node-ui/` | Node GUI: Flask server (`src/fedbiomed_gui/server/`) and React UI (`ui/`, yarn) |
| `packages/node-api/` | REST API used by the GUI (`src/fedbiomed_node_api/`) |
| `packages/<pkg>/tests/` | Unit tests for each package; core fakes and helpers in `packages/fedbiomed/tests/testsupport/` |
| `tests/` | Cross-package tests: `tests/end2end/` (E2E), `tests/compatibility/` (builds, imports) |
| `docs/` | mkdocs site; API reference in `docs/developer/api/` |
| `notebooks/`, `docker/`, `scripts/` | Examples, container images, dev scripts |

CLI entry point: `fedbiomed` → `fedbiomed.cli:run`.

## Design priorities

When a change involves a trade-off, follow this order. If a change weakens a higher priority
to serve a lower one, stop and tell the user.

1. **Node governance:** the node operator stays in control of their data and of what runs on
   the node (dataset access, training plan approval, permissions). Never add a path that
   bypasses node approval.
2. **Privacy:** patient data never leaves the node. Only model updates or aggregated results
   are shared.
3. **Security:** treat everything from the researcher as untrusted (see Security-sensitive areas).
4. **Researcher flexibility:** let data scientists explore freely, within the limits above.

**Users**
- Data scientists: run analytics and experiments from the researcher (federation server) side.
- Clinicians and data managers: manage data, federated operations and permissions on the node.
- Technical staff: deploy and maintain nodes.

**Domain:** medical data. Medical imaging is the main focus, but other medical domains are supported.

## Setup

- Python `>=3.11,<3.15`
- Dependencies are managed with **pdm**: `pdm install` (groups: `test`, `dev`, `docs`;
  extras: `node`, `researcher`, `gui`).
- pre-commit hooks (ruff and codespell) are installed automatically after `pdm install`.

## Commands

```bash
# Lint / format (config in pyproject.toml, line length 88, rules E4 E7 E9 F B I)
ruff check packages tests
ruff format packages tests

# Unit tests: run from the repo root, ONE FILE at a time when possible
python -m pytest packages/fedbiomed/tests/test_message.py
python -m pytest packages/fedbiomed/tests/test_message.py::test_fa_request_message_creation
python -m pytest packages/node-api/tests
python -m pytest packages/node-ui/tests

# End-to-end tests: slow, they start real nodes. Run only when asked.
python -m pytest -s -v tests/end2end/e2e_mnist_pytorch.py

# Regenerate gRPC code after editing fedbiomed/transport/protocols/researcher.proto
python scripts/protoc.py
```

Tests use singletons, so the full suite may need separate processes. If a test fails only
in a full run, check for shared state before changing code.

## Code rules (summary of CODING_RULES.md)

- **Lint:** fix what ruff reports. Use `# noqa: <code>` only with a valid reason and always
  name the rule code (never a bare `# noqa`).
- **Exceptions**
  - Raise `Fedbiomed*Error` from `fedbiomed.common.exceptions` (or a new one defined
    there), never native Python errors.
  - Start messages with an `ErrorNumbers` code from `fedbiomed/common/constants.py`, used as
    a category plus details: `f"{ErrorNumbers.FBxxx.value}: details"`.
  - When converting an exception, chain it: `raise FedbiomedXxxError(msg) from e`.
  - Catch specific exceptions when meaningful. Use `except Exception` only to re-raise as a
    `Fedbiomed*Error` or in top-level code. Never use bare `except:`. Keep `try` blocks small.
  - Don't catch a `FedbiomedError` only to re-raise another `FedbiomedError`.
  - **Node:** must not crash on a researcher request. Catch at the top level and send the
    researcher an error **without the full exception text** (avoids leaking information).
  - **Researcher:** let exceptions propagate to the top level, which shows a friendly message.
- **Logging:** don't log *and* re-raise. Log only where the error is caught and handled, once, at the level that owns the execution flow; don't log every exception along the way.
- **Imports:** inside a package, import its private modules (`_name.py`) relatively:
  `from ._store import JobStore`, not `from fedbiomed.common.jobs._store import JobStore`.
  Don't import a private name (e.g. `_CURRENT`) from another module: expose a public
  function instead.
- **Typing:** Make sure that arguments are typed correctly. 
- **Argument checking:** only at external or security boundaries (user input, network messages, files), as close as possible to where the data is acquired. Don't check argument types in private or internal methods unless the check is very critical.
- **Database:** node, CLI and GUI share one SQLite file and a transaction locks all of it.
  Keep `with self._database.transaction()` blocks short: no dataset loading, training,
  network calls or user input inside them.
- **Database tables:** a change to an `*Entry` model needs an Alembic revision: generate it, then check it as described in `docs/developer/database-migrations.md`. Never change the tables in a hotfix.
- **Model modules:** a new module defining `*Entry` models goes in `MODELS` of `fedbiomed/common/db_migrations.py`, or Alembic and the schema test ignore its tables.
- **Docstrings:** Google style. For a `tuple`/`list` return, describe each element in `Returns:` (one line per element, e.g. "As `y_true`, ..."). Use mkdocs `!!! info` admonitions and `[Class][module.path]` links where helpful.
- Don't write long comments and long doc strings, be direct and concise. 
- `TODO` and `FIXME` must reference an issue (`issue #1234`) before merging to `develop`.

## Security-sensitive areas

The node must treat everything from the researcher as untrusted. Take extra care when you
touch:

- Training plan approval and hashing (`fedbiomed/node/training_plan_security_manager.py`)
- Request handling and message parsing (`fedbiomed/node/requests/`, `fedbiomed/common/message.py`)
- Secure aggregation and certificates (`*/secagg/`, `fedbiomed/common/certificate_manager.py`)
- Dataset paths and file access (anything that resolves a path received over the network)
- GUI and API authentication, and network exposure (`packages/node-ui/`, `packages/node-api/`)
- Never log secrets, keys or patient data.
- Never expose raw patient data, credentials, private keys or sensitive payloads.
- Follow `docs/developer/security-logging.md` for structured audit events and required operation identifiers.

## Definition of done

- Add a unit test for every bug fix and for any new code (see the unittest and mock conventions in `packages/fedbiomed/tests/README.md`).
- Check changes are covered in end-to-end test, if not add a case where it is covered. 
- Use the `test-changes` skill (`.agents/skills/test-changes/`) to check unit, functional and end-to-end coverage, dependency chains between components and version bumps.
- Update the docs in `docs/` when behaviour or the API changes. Add an API reference page in `docs/developer/api/` for any new module. Ask always verification for docs changes. 
- Add an entry to `CHANGELOG.md` for the next release.
- ruff and codespell pass. CI passes, including the docs build.

## Git

- Base branch: `develop`. Hotfix branches are `hotfix/*`; feature branches are `feature/*`.
- Commit message format: a one-line summary, a blank line, then bullet-point details.
- Squash micro-commits before pushing. Update feature branches with `git rebase develop`
  (not merge); push rewritten branches with `--force-with-lease`. Never rebase `develop`
  or `master`.
- Fix codespell findings rather than bypassing; `git commit --no-verify` only when hooks
  flag code unrelated to the change.
- Don't edit generated files by hand (`fedbiomed/transport/protocols/*_pb2*.py`).

---
name: review-changes
description: Review a Fed-BioMed PR, branch or uncommitted changes against project rules, security areas and definition of done. Use for "review PR <N>", "review my changes", or a check before opening or merging a PR.
---

# Review changes (Fed-BioMed)

Review only: no edits, commits, pushes or GitHub approvals unless asked. The rules come from
`AGENTS.md` (Code rules, Security-sensitive areas, Definition of done). Read it if it isn't
already in context. Don't repeat its rules in the report; cite them.

## Steps

1. **Scope.** PR: `gh pr view <N> --json title,body,baseRefName,files` + `gh pr diff <N>`.
   Branch: `git diff origin/develop...<branch>`. None given: `git diff develop...HEAD` +
   `git diff HEAD`. Base is `master` for `hotfix/*`. Skip generated files (`*_pb2*.py`,
   `ui/build/`, lock files), but check they were regenerated when their source changed.
2. **Intent.** State in one sentence what the change should do. Flag unrelated changes.
3. **Read beyond the hunks.** Open the files the diff changes, and grep for the callers and
   callees of the changed functions. Most bugs are in how new code meets unchanged code.
4. **Check, most important first:**
   - *Correctness:* logic, None/empty, resource leaks, async/thread safety in `transport/`
     and `node/`, broken backward compatibility (configs, breakpoints, older peers).
   - *Security:* AGENTS.md areas, plus `common/serializer.py` and mTLS. Look for secrets or
     patient data in logs or in errors sent to the researcher, `eval`/`exec`/`pickle` on
     untrusted input, `0.0.0.0` binds, and missing audit events
     (`docs/developer/security-logging.md`).
   - *Code rules* from AGENTS.md.
   - *Version bumps* (`common/constants.py`): message or proto format →
     `__messaging_protocol_version__` + `scripts/protoc.py`; breakpoints →
     `__breakpoints_version__`; config → `__*_config_version__` + `Config.migrate()`;
     node state, secagg or n2n element formats → their constants; `*Entry` models → database
     revision, none in a hotfix (`docs/developer/database-migrations.md`). For the full check of
     version bumps and of researcher ↔ node ↔ GUI dependency chains, follow steps 3–4 of the
     `test-changes` skill.
   - *Definition of done* from AGENTS.md. Also check the commits: no WIP or micro-commits.
5. **Cheap checks** on changed files only: `ruff check`, `ruff format --check`, `codespell`,
   and the matching unit test files, one at a time. No E2E unless asked. Report checks that
   couldn't run.
6. **Verify** each finding: give the exact line and the input or state that triggers it.
   Drop anything speculative and anything ruff already catches.

## Report

```text
## Review: <title or branch> (base: develop)
Intent: <one sentence>
Verdict: ready / ready after fixes / needs rework
### Blocking
- `path/file.py:123`: <problem>. <trigger>. Fix: <suggestion>.
### Should fix
### Nits
### Definition of done
- [x] tests  [ ] CHANGELOG  [ ] docs  [x] version bumps (n/a)
### Checks run
- ruff: pass · codespell: not installed · pytest test_x.py: 12 passed
```

Most severe first. Write "No issues found" for an empty section. To post, only if asked:
`gh pr review <N> --comment --body-file <file>`. Never `--approve` or `--request-changes`
unless told to.

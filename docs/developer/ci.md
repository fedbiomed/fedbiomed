# Continuous integration

Fed-BioMed uses [GitHub Actions](https://github.com/fedbiomed/fedbiomed/actions)
for pull-request checks, scheduled compatibility testing, package validation,
Docker testing, and releases.

The supported Python range is Python 3.11 through Python 3.14. The CI strategy
uses two complementary levels:

- Fast pull-request gates test the oldest and newest supported Python versions.
- Scheduled jobs test every supported Python version on the complete runner
  matrix.

This keeps pull-request feedback reasonably fast while still detecting
compatibility problems in intermediate Python versions.

## Runner labels

Workflow files use the following runner labels:

| Label | Ownership | Purpose |
| --- | --- | --- |
| `ubuntu-latest` | GitHub-hosted | Primary Linux pull-request runner |
| `ubuntu-24.04` | GitHub-hosted | Oldest supported Ubuntu, pinned for compatibility testing |
| `ubuntu-26.04` | GitHub-hosted | Newest supported Ubuntu, a preview image |
| `macos-latest` | GitHub-hosted | Primary macOS pull-request and compatibility runner |
| `macos-m1` | Self-hosted | Apple Silicon compatibility runner |

`ubuntu-latest` currently resolves to the same image as `ubuntu-24.04`. The
compatibility matrices name the version explicitly so a future move of the
`-latest` alias cannot change what they test.

GitHub publishes `ubuntu-26.04` as a preview image: it carries no availability
guarantee and its contents can change without the notice a stable image gets. A
job that stalls in the queue or fails only on that label should be checked
against [actions/runner-images](https://github.com/actions/runner-images) before
anything in this repository is suspected.

## Workflow ownership

All workflow definitions are under `.github/workflows`.

| Workflow file | Responsibility | Triggers |
| --- | --- | --- |
| `build-test.yml` | Unit tests, the MNIST test, and documentation: the endpoint interpreters on hosted runners for a pull request, every interpreter on every runner on a schedule | Non-draft pull requests targeting `develop` or `master`, and Monday to Friday at 18:00 UTC |
| `fbm-generic-test.yml` | Base implementation, used by the other workflows for documentation, unit, MNIST, and ordinary E2E jobs; also provides the configurable manual test UI | Called by other workflows or started manually |
| `end-to-end.yml` | Ordinary E2E testing, with optional manually supplied JSON matrices | Monday to Friday at 23:00 UTC, push to `master`, or manual |
| `endurance-tests.yml` | Long-running endurance tests on the Python endpoints | Saturday at 09:00 UTC or manual |
| `package-compatibility.yml` | Builds and tests all three package distributions across the supported matrix | Monday at 03:00 UTC, manual, or called by the release workflow |
| `test-docker.yml` | Tests if public docker images can be build for all python versions | Monday to Friday at 20:00 UTC or manual |
| `deploy.yml` | Validates unified versions, tests release artifacts, publishes packages in dependency order to PyPi, creates the GitHub release, and triggers documentation deployment | Version tag push |
| `docker-deploy.yml` | Builds public base, node, and researcher docker images, and publishes them to Docker Hub when a version tag triggered the run | Version tag or manual |
| `build-and-deploy-documentation.yml` | Builds and publishes versioned documentation | Called after a successful GitHub release, or manual |
| `codespell.yml` | Checks repository spelling and annotates errors | Pull requests targeting `develop` or `master` |
| `runner-maintenance.yml` | Bounded cleanup of the pip cache, Homebrew downloads, cached interpreters, and end-to-end datasets on the self-hosted runner | Monday at 01:00 UTC or manual |

The workflow filename identifies the owner of a CI lane. The reusable
`fbm-generic-test.yml` file owns the test implementation, while small caller
workflows such as `build-test.yml` and `end-to-end.yml` define when
and with which matrix it runs.

## Test strategy

### Build test

`build-test.yml` owns the same three suites for both of its triggers, and only
the matrix changes between them. It calls `fbm-generic-test.yml` with the
complete unit-test suite, the MNIST E2E smoke test, and one documentation build
on Python 3.11 and `ubuntu-latest`.

For a non-draft pull request targeting `develop` or `master`:

- Python 3.11 and Python 3.14
- `ubuntu-latest` and `macos-latest`

Monday to Friday at 18:00 UTC:

- Python 3.11, 3.12, 3.13, and 3.14
- `ubuntu-24.04`, `ubuntu-26.04`, `macos-latest`, and `macos-m1`

The endpoint versions provide early warning for both the oldest and newest
supported interpreters on a pull request. Intermediate versions, the second
Ubuntu, and the self-hosted runner are covered by the scheduled run, within a
day.

Superseded runs for the same pull request are cancelled. Pushing another commit
to the pull-request branch therefore replaces an obsolete run. Scheduled runs
share a group keyed on the ref, so a run still in flight is replaced by the next
evening's.

Ordinary E2E tests are sharded by test file. Each file receives its own job,
tox environment, timeout, logs, and dependency snapshot. A failure in one file
does not prevent unrelated shards from reporting their results.

Datasets are not sharded. `get_data_folder` caches them under
`~/.cache/fedbiomed/e2e-data`, so a self-hosted runner fetches MNIST, MedNIST,
and IXI once and later jobs reuse them; a hosted runner starts empty each time.
`FEDBIOMED_E2E_DATA_PATH` overrides that root and no workflow sets it.
`runner-maintenance.yml` prunes the cache.

The matrix uses `fail-fast: false`, so all Python and runner combinations can
report compatibility failures in a single workflow run.

### E2E testing

`end-to-end.yml` owns ordinary E2E coverage. It runs Monday to Friday at
23:00 UTC and on a push to `master`. Its automatic default is Python
3.11 and 3.14 across the four compatibility runners.

For a manual run, `python-version` and `os` accept JSON arrays. For example:

```text
python-version: ["3.12"]
os: ["ubuntu-24.04"]
```

This workflow does not collect endurance files. Ordinary E2E environments
select `e2e_*.py` and exclude `endurance_*.py`.

Runs are superseded per ref, so a scheduled run replaces one still in flight on
the same branch and consecutive pushes to `master` do not stack multi-hour jobs
on the self-hosted queue. E2E therefore reports for the current tip of a branch,
not for every intermediate commit.

### Endurance testing

`endurance-tests.yml` is deliberately separate from ordinary E2E testing. It
runs once per week, on Saturday morning, with:

- Python 3.11 and Python 3.14
- `ubuntu-24.04` and `ubuntu-26.04`
- only `endurance_*.py`
- a six-hour job timeout
- explicit process-group cleanup

It has no pull-request or branch-push trigger because endurance tests are too
expensive for frequent development feedback.

## Reusable test workflow

`fbm-generic-test.yml` is the central implementation for the regular Python
test lanes. Callers provide:

- `python-versions`: JSON array of Python versions, `["3.11","3.14"]` by default
- `os-list`: JSON array of runner labels, `["ubuntu-latest","macos-latest"]` by
  default
- `run-docs`: enable the documentation build
- `run-unit`: enable unit tests
- `run-mnist`: enable the MNIST smoke test
- `run-e2e`: enable the ordinary E2E shards

Every `run-` switch is off by default, so a caller lists only what it enables.

It creates exact tox environment names such as:

```text
py3.11-unit
py3.14-e2e-mnist
py3.12-e2e
```

Using an exact environment ensures that a matrix job cannot accidentally run
tests under a different interpreter.

The workflow uploads failure diagnostics for the enabled suite, including:

- JUnit XML reports
- tox logs
- E2E output
- test logs
- coverage XML where applicable
- the installed dependency snapshot

Unit-test coverage is uploaded to
[Codecov](https://app.codecov.io/gh/fedbiomed/fedbiomed/). A Codecov upload
failure does not fail the test job.

### Manual test selection

The Actions page exposes `fbm-generic-test.yml` as **Fed-BioMed Tests
(Reusable)**. Its manual form takes the same inputs as a workflow call, but
defaults `os-list` to all four compatibility runners rather than the two
pull-request ones:

- `python-versions`: JSON list, for example `["3.11","3.14"]`
- `os-list`: JSON list of runner labels, drawn from `ubuntu-24.04`,
  `ubuntu-26.04`, `macos-latest`, and `macos-m1`
- `run-docs`, `run-unit`, `run-mnist`, `run-e2e`: one checkbox each

Both lists must be valid JSON arrays; the matrices consume them through
`fromJSON`, so a malformed value fails the run before any job starts. An empty
array produces no jobs for that matrix. Documentation ignores both lists
because it has a fixed Python and runner configuration.

## Python setup

`.github/actions/setup-fbm-env/action.yml` installs the interpreter requested by
the matrix and exports its resolved executable as `FEDBIOMED_PYTHON_BIN`.

The action handles:

- self-hosted macOS with Homebrew
- runners providing `dnf`, such as Fedora and its derivatives
- every other runner with `actions/setup-python`
- exact interpreter-version validation
- CPU-only PyTorch selection on Linux
- tox installation inside an isolated virtual environment

The isolated tox environment avoids modifying Homebrew-managed Python
installations and avoids the PEP 668 `externally-managed-environment` error.

On Linux the action exports
`PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu`, which replaces about
3.8 GB of CUDA runtime wheels with a 190 MB CPU build. The tests never run on a
GPU: the node selects a CUDA device only when it is started with `--gpu` or
`--gpu-only`, and no test does that. Exporting `PIP_EXTRA_INDEX_URL` before the
action runs keeps the CUDA wheels. Other platforms are unaffected, because
PyTorch publishes no CUDA build for them.

## Package compatibility and releases

### Unified package versioning

Fed-BioMed distributes three Python packages:

- `fedbiomed`
- `fedbiomed-node-api`
- `fedbiomed-gui`

The packages follow a unified versioning strategy. Every release publishes all three distributions with the same version.

A single Git tag, following the `vX.Y.Z` format, identifies the release of the complete package stack.

### Package compatibility testing

`package-compatibility.yml` separates building the packages from testing their installation:

1. Build one source distribution and one wheel for each package using Python 3.11.
2. Validate the six distributions using Twine.
3. Upload all distributions as a single GitHub Actions artifact.
4. Download the same artifact using its artifact ID in every matrix job.
5. Install the three wheels and their dependencies in a clean virtual environment.
6. Verify the installed packages.

The installation matrix covers Python 3.11 through Python 3.14 on all four compatibility runners.

The verification includes:

- Dependency consistency using `pip check`.
- CLI entry points for the core, API and GUI packages.
- Consistency of the installed package versions.
- The Python interpreter used by the virtual environment.
- Package metadata and optional dependencies.
- Imports from installed distributions rather than the repository checkout.
- Shared notebooks, tutorials and environment files.
- Compiled React frontend assets.

A temporary workaround handles malformed ITK wheel compatibility tags during `pip check`. The original ITK metadata is restored immediately afterwards. Other dependency and compatibility errors continue to fail the test.

### Release workflow

A version tag triggers `deploy.yml`, which performs the following steps:

1. Validate the release tag and the versions of all three packages.
2. Validate exact internal dependency pins.
3. Build and test the release distributions using `package-compatibility.yml`.
4. Publish the Python packages and Docker images in parallel:
    - Publish the core Fedbiomed package, followed by the Node API and Node GUI packages, to PyPI.
    - Build and publish the base, node and researcher images to Docker Hub.
5. Create the GitHub release using the latest changes extracted from `CHANGELOG.md`.
6. Build and deploy the versioned documentation.

All PyPI publishing jobs download their distributions from the original build artifact. Packages are not rebuilt between compatibility testing and PyPI publication.

Both PyPI and Docker publication require successful package compatibility testing.

The GitHub release is created only after all Python packages and Docker images have been successfully published.

### Trusted publishing

PyPI publication uses GitHub Actions OIDC through PyPI Trusted Publishing. No long-lived PyPI API token is required.

All three PyPI projects must configure a trusted publisher for the `fedbiomed/fedbiomed` repository, the `deploy.yml` workflow and the `production` GitHub environment.

### Recovering from a partial release

Publishing multiple packages is not atomic. A release can be partially published if one publishing job fails after an earlier job has succeeded.

To resume a partial release:

1. Identify and resolve the publishing failure.
2. Open the original GitHub Actions release run.
3. Select **Re-run failed jobs**.
4. Verify that all remaining packages have been published successfully.

The publishing jobs reuse the original build artifact and skip distribution files that already exist on PyPI.

Do not rebuild or replace previously published distribution files when resuming the same release. If the original artifact is no longer available, investigate the partial release before attempting a new publication.

## Docker strategy

### Public-image build smoke

The `hosted-build-smoke` job in `test-docker.yml` runs on a fresh
`ubuntu-latest` runner for Python 3.11 through Python 3.14. It:

- builds `docker/base/Dockerfile`
- builds `docker/node/Dockerfile`
- builds `docker/researcher/Dockerfile`
- checks the selected Python inside each image
- checks the Fed-BioMed command entry points
- removes only the images created by that job

These images are test-only and are not pushed.

### Docker publication

`docker-deploy.yml` owns publication of the public base, node and researcher images.

Published images use Python 3.14, as defined by the default `PYTHON_VERSION` in `docker/base/Dockerfile`.

For a unified release, `deploy.yml` calls the Docker deployment workflow after successful version validation and package compatibility testing.

Docker images are built and published sequentially, starting with the base image, followed by the node and researcher images.

Docker publication runs in parallel with PyPI publication. Both must succeed before the GitHub release is created.

The Docker workflow can also be started manually to test-build images or publish images under an explicitly specified tag. Manual publication requires successful package compatibility testing.

## Schedule

GitHub cron expressions use UTC and have five fields:

```text
┌──────── minute
│ ┌────── hour
│ │ ┌──── day of month
│ │ │ ┌── month
│ │ │ │ ┌ day of week, where Sunday is 0
│ │ │ │ │
37 0 * * 0
```

| Cron | Workflow | Meaning |
| --- | --- | --- |
| `0 20 * * 1-5` | `test-docker.yml` | Monday to Friday at 20:00 UTC |
| `0 23 * * 1-5` | `end-to-end.yml` | Monday to Friday at 23:00 UTC |
| `0 9 * * 6` | `endurance-tests.yml` | Saturday at 09:00 UTC |
| `0 18 * * 1-5` | `build-test.yml` | Monday to Friday at 18:00 UTC |
| `0 1 * * 1` | `runner-maintenance.yml` | Monday at 01:00 UTC |
| `0 3 * * 1` | `package-compatibility.yml` | Monday at 03:00 UTC |

Scheduled workflows always execute from the repository's default branch.
Changing a cron entry on a feature branch does not make that schedule active
until the change reaches the default branch.

## Inspecting and rerunning CI

To inspect a failure:

1. Open the pull request or the repository **Actions** page.
2. Select the workflow run.
3. Select the failing matrix job.
4. Inspect the first failing step rather than only the final cleanup error.
5. Download the diagnostic artifact when one is available.

Pushing a new commit reruns pull-request workflows. A completed job can also be
rerun from its workflow page.

You can use the `fbm-generic-test.yml` workflow to run a manual job for a targeted Python/test/runner
combination instead of rerunning the complete scheduled matrix.

## Self-hosted runner requirements

The Apple Silicon runner labelled `macos-m1` is the only self-hosted machine in
the matrices. It must provide the tools required by its jobs:

- a supported shell and Git
- passwordless access for the package-manager commands used by the setup action
- enough disk space for tox environments and test artifacts
- Homebrew, which the setup action uses to install interpreters

Runner labels are part of the workflow interface. If a runner is renamed or
relabelled, update every matrix that refers to its old label.

GitHub cannot address several self-hosted runners in one job, so
`runner-maintenance.yml` names its target. An additional runner is cleaned only
once a job for it is added to that workflow. A runner that is offline when the
workflow starts keeps its job queued until GitHub cancels it, so a failing job
means the machine needs attention.

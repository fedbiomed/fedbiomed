# Node functional tests

These tests run a real node and check what it answers to the requests it receives.

The node is real: component directory, SQLite database, dataset and training plan
managers, training, analytics, preprocessing, secure aggregation and node-to-node
encryption. Only the gRPC transport to the researcher is replaced, by an in-process
fake (`node/harness/researcher.py`). Every message is serialized in both directions,
as on the wire. Node-to-node traffic is played by a scripted fake peer
(`node/harness/peer.py`); no second node is started.

The tests need no network, no running researcher and no e2e data. Each test works in
its own temporary folder. The whole suite takes about 20 seconds.

## Requirements

The development environment with the node dependencies installed (see
[the development environment](../../../../docs/developer/development-environment.md)),
including `torch` and `sqlalchemy`.

## Running the tests

If your shell has Fed-BioMed settings, run `tox -e py3.11-functional` from the
repository root. The functional tox environment filters out those settings.

**Before running pytest directly**, use a shell with no exported `FBM_*`
environment variable. Each test creates a temporary node, but environment variables can
override its configuration.

From the repository root:

```sh
# The functional tests only
python -m pytest packages/fedbiomed/tests/functional

# One file, or one test
python -m pytest packages/fedbiomed/tests/functional/node/test_training.py
python -m pytest packages/fedbiomed/tests/functional/node/test_training.py::test_next_round_resumes_from_the_returned_state

# Tests whose name matches an expression
python -m pytest packages/fedbiomed/tests/functional -k secagg
```

From `packages/fedbiomed`, use the same commands with paths starting at `tests/`.

### Markers and tox

Every test under this folder carries the `functional` marker, added automatically by
`conftest.py`.

```sh
# Everything, functional tests included
python -m pytest packages/fedbiomed/tests

# Only the functional tests, anywhere under tests/
python -m pytest packages/fedbiomed/tests -m functional

# Unit tests without the functional tests
python -m pytest packages/fedbiomed/tests -m "not functional"
```

The tox unit environment excludes them (`tox -e py3.11-unit` passes
`-m "not functional"`). They have their own environment, one per Python version:

```sh
tox -e py3.11-functional
tox -e py3.11-functional -- packages/fedbiomed/tests/functional/node/test_secagg.py
```

It writes `tests/coverage-functional.xml` and `.tox/py3.11-functional-junit.xml`.

### In CI

The `Functional (<os>, <python>)` job of `.github/workflows/fbm-generic-test.yml`
runs `tox -e py<version>-functional`. The build test workflow turns it on with
`run-functional: true`, on every pull request to `develop` or `master` and in the
weekday schedule, on the same matrix as the unit tests. Coverage goes to Codecov under
the `functional-<os>-py<version>` flag. The job can also be started by hand from the
reusable workflow's manual form.

## When a test fails

- A test waiting for a message fails after a timeout (10 s for quick requests, 60 s
  for training) and prints every message the node sent, so you can see what came
  instead.
- An exception raised while the node handles a message fails the test at teardown,
  even if the test itself passed.
- Add `-s` to see the node's logs, and `--durations=10` to find slow tests.

## Layout

```
functional/
  conftest.py                  adds the `functional` marker
  node/
    conftest.py                fixtures: node, researcher, csv_dataset, approved_tp, peer
    harness/                   fake transport, running node, fake peer, request builders,
                               training plans, test data
    test_protocol.py           malformed and unsupported messages
    test_datasets.py           ping, search, list
    test_training_plan_approval.py
    test_training.py
    test_analytics.py
    test_preprocessing.py
    test_secagg.py             secure aggregation setup and delete, with the fake peer
    test_node_to_node.py       messages from other nodes
    test_scheduling.py         answers during a training, order of trainings
```

Test files use only the harness API: `researcher.ask(request)`,
`researcher.wait_for(...)`, `researcher.feedback(...)`, `peer.received(...)`, and the
operator actions of `node` (add a dataset, approve or reject a plan). They do not
patch node internals, so they keep working when the node's internals change.

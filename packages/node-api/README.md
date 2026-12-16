# Node HTTP API

The API backend builds as the separate `fedbiomed-node-api` distribution and
depends on the matching `fedbiomed` version. Core's `node-api` extra selects it; `gui` selects the GUI distribution, which also depends on the API.

Build from the repository root with `pdm build -p packages/node-api`, or use `pdm sync -G local` to install `node`, `node-api` and the node `gui` packages and their dependencies all in one command.

No frontend assets or Yarn are required for this package's build. For local
editable installation and PDM group selection, see the
[development guide](../../docs/developer/development-environment.md#using-pdm).

Run the API without frontend assets against an existing node:

```sh
FBM_NODE_COMPONENT_ROOT=/path/to/node DATA_PATH=/path/to/data \
  python -m gunicorn --workers 1 --bind 127.0.0.1:8484 fedbiomed_node_api.wsgi:app
```

The existing `fedbiomed node ... gui` command and
`fedbiomed_gui.server.wsgi:app` continue to serve both the GUI and API.

Existing `config_gui.ini` files, GUI environment variables, user databases, and
HTTP routes remain compatible. The default configuration template that was previously in the `fedbiomed_gui` package, is now in API `fedbiomed_node_api`.

## Tests

Run all Node API tests from the repository root in the development environment.
The project's unit CI job collects the same directory.

```sh
python -m pytest packages/node-api/tests
```

Each route test makes one request through the Flask test client. Tests that
use `node_app_factory` create a temporary node with real Core services and
SQLite storage. These include the dataset, medical folder, repository,
certificate and training plan route tests. Only `test_api_workflows.py`
exercises sequences of HTTP requests.

To run individual suites, select their files:

```sh
python -m pytest packages/node-api/tests/test_api_core_integration.py
python -m pytest packages/node-api/tests/test_dataset_routes.py packages/node-api/tests/test_repository_routes.py
python -m pytest packages/node-api/tests/test_api_workflows.py
```

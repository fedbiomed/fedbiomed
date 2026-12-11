# Node HTTP API

The API backend builds as the separate `fedbiomed-node-api` distribution and
depends on the matching `fedbiomed` version. Core's `node-api` extra selects it; `gui` selects the GUI distribution, which also depends on the API.

Build from the repository root with `pdm build -p packages/node-api`, or use `pdm sync -G local` to install `node`, `node-api` and the node `gui` packages and their dependencies all in one command.

No frontend assets or Yarn are required for this package's build. For local
editable installation and PDM group selection, see the
[development guide](../docs/developer/development-environment.md#using-pdm).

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

The project unit CI command collects the entire `packages/node-api/tests` tree.
Run the suites individually from the repository root in the development environment.

```sh
python -m pytest -c packages/fedbiomed/pyproject.toml packages/node-api/tests/test_*.py
python -m pytest -c packages/fedbiomed/pyproject.toml packages/node-api/tests/integration
python -m pytest -c packages/fedbiomed/pyproject.toml packages/node-api/tests/e2e
```

The route unit tests use the Flask test client with isolated dependencies.
Integration tests exercise specific API and Core interactions. The API end-to-end
tests run workflows through the Flask test client with real node persistence.

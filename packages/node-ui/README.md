# Fed-BioMed Node GUI

This distribution contains the GUI server and React frontend. The HTTP API
belongs to `fedbiomed-node-api`; node and dataset operations belong to `fedbiomed`.

Build from the repository root with `pdm build -p packages/node-ui`, or use `pdm sync -G local` to install `node`, `node-api` and the node `gui` packages and their dependencies all in one command. The GUI build requires Yarn and compiles the frontend. To package an existing `ui/build`
directory instead, set `FBM_SKIP_FRONTEND_BUILD=1`.

This package depends on the matching `fedbiomed-node-api` version, which depends
on core. Core's `gui` extra selects this distribution. See the
[development guide](../docs/developer/development-environment.md#using-pdm)
for local editable installation and dependency groups.

Start the GUI and API together against your node:

```sh
pdm run fedbiomed node --path /path/to/node gui start
```

The default is HTTP on `localhost:8484`. Supply both `--cert-file` and
`--key-file` for HTTPS. See the [GUI guide](../docs/user-guide/nodes/node-gui.md)
for configuration.

## Frontend unit tests

The React and Redux tests use Jest and React Testing Library through
`react-scripts`. They run independently of pytest. You do not need to start
the UI or the Node API.

### Running the unit tests locally

Install Node.js and Yarn Classic (CI uses Node.js 24 and Yarn 1.22.22).
From the repository root, install the locked dependencies and run all tests once:

```sh
cd packages/node-ui/ui
yarn install --frozen-lockfile
CI=true yarn test --watchAll=false --runInBand
```

Run the following commands from `packages/node-ui/ui/`.

To run only selected tests:

```sh
yarn test --watchAll=false --runInBand --runTestsByPath src/pages/node-manager/Configuration.test.js
```

For interactive watch mode, run `yarn test`. Press `a` to run all tests or
`q` to quit.

To measure coverage across the frontend:

```sh
CI=true yarn test --watchAll=false --runInBand --coverage
```

Open `coverage/lcov-report/index.html` for the per-file report.

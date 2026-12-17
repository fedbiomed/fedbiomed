# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import os
from argparse import Namespace

import pytest
from fedbiomed.common.constants import NODE_DATA_FOLDER
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed_node_api.cli import main, start_server


@pytest.fixture
def args(tmp_path):
    (tmp_path / NODE_DATA_FOLDER).mkdir()
    return Namespace(
        path=str(tmp_path),
        data_folder="",
        key_file=None,
        cert_file=None,
        development=False,
        debug=False,
        host="127.0.0.1",
        port="9000",
    )


def test_cli_default_data_tls_and_gunicorn(args, mocker):
    args.key_file = "key.pem"
    args.cert_file = "cert.pem"
    popen = mocker.patch("fedbiomed_node_api.cli.subprocess.Popen", autospec=True)
    start_server(args)
    command = popen.call_args.args[0]
    env = popen.call_args.kwargs["env"]
    assert env["DATA_PATH"] == os.path.join(args.path, NODE_DATA_FOLDER)
    assert env["FBM_NODE_COMPONENT_ROOT"] == args.path
    assert command[0] == "gunicorn"
    assert command[-1] == "fedbiomed_node_api.wsgi:app"
    assert command[command.index("--keyfile") + 1] == args.key_file
    assert command[command.index("--certfile") + 1] == args.cert_file
    assert command[command.index("-b") + 1] == "127.0.0.1:9000"


def test_invalid_data_path_does_not_launch(args, mocker):
    args.data_folder = os.path.join(args.path, "missing")
    popen = mocker.patch("fedbiomed_node_api.cli.subprocess.Popen", autospec=True)
    with pytest.raises(FedbiomedError, match="not a folder"):
        start_server(args)
    popen.assert_not_called()


def test_subprocess_failure_is_wrapped(args, mocker):
    mocker.patch(
        "fedbiomed_node_api.cli.subprocess.Popen",
        autospec=True,
        side_effect=OSError("test failure"),
    )
    with pytest.raises(FedbiomedError, match="Could not start the Node server"):
        start_server(args)


def test_start_server_supports_flask_debug(args, mocker):
    args.development = True
    args.debug = True
    popen = mocker.patch("fedbiomed_node_api.cli.subprocess.Popen", autospec=True)

    start_server(args)

    command = popen.call_args.args[0]
    assert command[:3] == ["flask", "--app", "fedbiomed_node_api.wsgi:app"]
    assert "--debug" in command


def test_standalone_command_parses_start_options(mocker):
    start = mocker.patch("fedbiomed_node_api.cli.start_server", autospec=True)
    mocker.patch("sys.argv", ["fedbiomed-node-api", "start", "--port", "9000"])

    main()

    assert start.call_args.args[0].port == "9000"

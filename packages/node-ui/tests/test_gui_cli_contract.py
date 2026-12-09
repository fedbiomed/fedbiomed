from argparse import Namespace

import pytest
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed_gui.cli import main, start_server


@pytest.fixture
def assets(tmp_path, mocker):
    assets = tmp_path / "build"
    assets.mkdir()
    (assets / "index.html").touch()
    mocker.patch("fedbiomed_gui.cli.frontend_assets", return_value=assets)
    return assets


@pytest.fixture
def args(tmp_path, assets):
    return Namespace(
        path=str(tmp_path),
        data_folder="data",
        key_file="key.pem",
        cert_file="cert.pem",
        development=True,
        debug=True,
        host="127.0.0.1",
        port="9000",
    )


def test_gui_starts_api_server_with_all_arguments(args, mocker):
    start = mocker.patch("fedbiomed_gui.cli.start_api_server")

    start_server(args)

    start.assert_called_once_with(args, "fedbiomed_gui.server.wsgi:app")


def test_missing_frontend_explains_how_to_build(args, assets, mocker):
    (assets / "index.html").unlink()
    start = mocker.patch("fedbiomed_gui.cli.start_api_server")

    with pytest.raises(FedbiomedError, match="yarn install && yarn build"):
        start_server(args)

    start.assert_not_called()


def test_gui_propagates_api_launcher_errors(args, mocker):
    mocker.patch(
        "fedbiomed_gui.cli.start_api_server",
        side_effect=FedbiomedError("launch failure"),
    )
    with pytest.raises(FedbiomedError, match="launch failure"):
        start_server(args)


def test_standalone_command_accepts_server_options(mocker):
    start = mocker.patch("fedbiomed_gui.cli.start_server")
    mocker.patch("sys.argv", ["fedbiomed-ui", "start", "--port", "5001"])

    main()

    assert start.call_args.args[0].port == "5001"

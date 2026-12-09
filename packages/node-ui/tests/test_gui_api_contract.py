import pytest
from fedbiomed.common.constants import NODE_DATA_FOLDER
from fedbiomed.node.config import node_component
from fedbiomed_gui.server.application import create_app as create_gui
from fedbiomed_node_api.application import create_app as create_api
from flask_jwt_extended import create_access_token


@pytest.fixture
def gui_apps(tmp_path, monkeypatch):
    root = tmp_path / "node"
    node_component.initiate(str(root))
    monkeypatch.setenv("DATA_PATH", str(root / NODE_DATA_FOLDER))
    assets = tmp_path / "build"
    assets.mkdir()
    (assets / "index.html").write_text("<html>GUI</html>")
    (assets / "main.js").write_text("window.test = true;")
    (assets / "static").mkdir()
    (assets / "static" / "main.js").write_text("window.test = true;")
    (assets / "static" / "main.css").write_text("body {}")
    config = {
        "TESTING": True,
        "SECRET_KEY": "test-only-key-for-gui-contract-0123456789",
    }
    return create_api(root, config), create_gui(root, config, build_dir=assets)


def test_gui_exposes_same_api_routes(gui_apps):
    api, gui = gui_apps

    def routes(app):
        return {
            (rule.rule, frozenset(rule.methods))
            for rule in app.url_map.iter_rules()
            if rule.rule.startswith("/api/")
        }

    assert routes(api)
    assert routes(gui) == routes(api)


def test_gui_api_authentication_parity(gui_apps):
    api, gui = gui_apps
    path = "/api/config/node-id"
    with api.app_context():
        headers = {"Authorization": "Bearer " + create_access_token(identity="test")}
    first = api.test_client()
    second = gui.test_client()

    assert first.get(path).status_code == second.get(path).status_code == 401
    response = first.get(path, headers=headers)
    composed = second.get(path, headers=headers)
    assert response.status_code == composed.status_code == 200
    assert response.json == composed.json


def test_gui_nested_spa_route_and_asset_types(gui_apps):
    _, gui = gui_apps
    client = gui.test_client()

    assert client.get("/").data == b"<html>GUI</html>"
    assert client.get("/datasets").data == b"<html>GUI</html>"
    assert client.get("/datasets/preview/dataset_test").data == b"<html>GUI</html>"
    assert client.get("/main.js").data == b"window.test = true;"
    assert client.get("/build/main.js").data == b"window.test = true;"
    assert client.get("/static/main.js").mimetype in (
        "application/javascript",
        "text/javascript",
    )
    assert client.get("/static/main.css").mimetype == "text/css"
    assert client.get("/build/missing.js").status_code == 404


@pytest.mark.parametrize(
    "bundled, level", [(True, 1), (False, 3)], ids=["package", "checkout"]
)
def test_frontend_assets_prefer_package_over_checkout(monkeypatch, bundled, level):
    from fedbiomed_gui.server import application

    monkeypatch.setattr(application.Path, "is_dir", lambda path: bundled)
    module = application.Path(application.__file__).resolve()
    assert application.frontend_assets() == module.parents[level] / "ui/build"

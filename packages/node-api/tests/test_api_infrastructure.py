import os
import subprocess
import sys
from pathlib import Path

import pytest
from fedbiomed.common.constants import NODE_DATA_FOLDER
from fedbiomed.node.config import node_component
from fedbiomed_node_api.application import create_app
from fedbiomed_node_api.cache import RepositoryCache, cached
from fedbiomed_node_api.db import UserDatabase
from fedbiomed_node_api.schemas import AddDataSetRequest, ListDataFolder
from fedbiomed_node_api.utils import file_stats, parse_size
from flask_jwt_extended import create_access_token
from jsonschema import ValidationError


def test_api_has_no_frontend_and_requires_authentication(app, client, admin_headers):
    assert app.static_folder is None
    assert client.get("/").status_code == 404
    assert client.get("/static/missing.js").status_code == 404
    assert client.get("/api/config/node-id").status_code == 401
    response = client.get("/api/config/node-id", headers=admin_headers)
    assert response.status_code == 200
    assert response.json["result"]["node_id"] == app.config["ID"]
    assert "DEFAULT_ADMIN_CREDENTIAL" not in app.config


def test_two_apps_keep_node_state_separate(tmp_path, monkeypatch):
    def make_app(root):
        node_component.initiate(str(root))
        monkeypatch.setenv("DATA_PATH", str(root / NODE_DATA_FOLDER))
        return create_app(root, {"TESTING": True})

    first = make_app(tmp_path / "first")
    second = make_app(tmp_path / "second")

    assert first.config["ID"] != second.config["ID"]
    for current in (first, second, first):
        with current.app_context():
            token = create_access_token(identity="test")
        response = current.test_client().get(
            "/api/config/node-id", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.json["result"]["node_id"] == current.config["ID"]

    services = first.extensions["node_api_services"]
    other = second.extensions["node_api_services"]
    services["user_database"].table("Users").insert({"user_email": "first-only"})
    assert len(services["user_database"].table("Users")) == 2
    assert len(other["user_database"].table("Users")) == 1
    services["repository_file_sizes"]["test"] = 12
    assert not other["repository_file_sizes"]


def test_import_does_not_initialize_node(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from fedbiomed_node_api.application import create_app; "
                "import fedbiomed_node_api.routes; "
                "assert not any(n.startswith('fedbiomed_gui') for n in sys.modules)"
            ),
        ],
        env={**os.environ, "FBM_NODE_COMPONENT_ROOT": str(tmp_path / "missing")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "missing").exists()


def test_default_admin_creation_is_idempotent(tmp_path):
    database = UserDatabase(str(tmp_path / "users.json"))
    credential = {"email": "admin@example.org", "password": "Test1234"}
    database.add_default_admin_user(credential)
    database.add_default_admin_user(credential)
    records = database.table("Users").all()
    assert len(records) == 1
    assert records[0]["user_email"] == credential["email"]
    assert records[0]["password_hash"] != credential["password"]


def test_configuration_uses_component_data_and_db_paths(app, data_dir):
    assert Path(app.config["DATA_PATH_SAVE"]) == data_dir
    assert Path(app.config["NODE_DB_PATH"]).is_relative_to(
        Path(app.config["NODE_FEDBIOMED_ROOT"])
    )
    assert "DEFAULT_ADMIN_CREDENTIAL" not in app.config


def test_repository_defaults_are_inserted():
    body = {}
    ListDataFolder.schema(body)
    assert body == {"path": [], "refresh": False}


@pytest.mark.parametrize(
    "body",
    [{}, {"name": "test", "path": [], "tags": [], "desc": "test", "type": "csv"}],
)
def test_invalid_dataset_schema(body):
    with pytest.raises(ValidationError):
        AddDataSetRequest.schema(body)


@pytest.mark.parametrize(
    "size,expected", [(0, "0.0 B"), (1024, "1.0 KB"), (1536, "1.5 KB")]
)
def test_parse_size(size, expected):
    assert parse_size(size) == expected


def test_file_stats_cache(app, tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"abc")
    with app.app_context():
        assert file_stats(str(path))[1] == "3.0 B"
        path.write_bytes(b"abcdef")
        assert file_stats(str(path))[1] == "3.0 B"
        assert file_stats(str(path), refresh=True)[1] == "6.0 B"
        RepositoryCache.clear_all()
        assert not RepositoryCache.file_sizes
        assert file_stats(str(tmp_path / "missing")) == (None, "N/A")


def test_cached_decorator_is_keyed_by_request(app):
    calls = []

    @cached(key="dataset_id", prefix="unit-test")
    def compute():
        calls.append(True)
        return len(calls)

    with app.test_request_context(json={"dataset_id": "first"}):
        assert compute() == compute() == 1
    with app.test_request_context(json={"dataset_id": "second"}):
        assert compute() == 2
    assert len(calls) == 2

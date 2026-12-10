import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fedbiomed_node_api import utils
from fedbiomed_node_api.cache import RepositoryCache, cached
from fedbiomed_node_api.db import UserDatabase
from fedbiomed_node_api.schemas import AddDataSetRequest, ListDataFolder
from fedbiomed_node_api.utils import file_stats, parse_size
from jsonschema import ValidationError
from tinydb import TinyDB
from tinydb.storages import MemoryStorage


@pytest.mark.parametrize("path", ["/", "/static/missing.js"])
def test_api_has_no_frontend(client, path):
    assert client.get(path).status_code == 404


def test_node_id_requires_authentication(client):
    response = client.get("/api/config/node-id")
    assert response.status_code == 401
    assert response.json["success"] is False


def test_node_id_uses_active_app(app, client, user_headers):
    response = client.get("/api/config/node-id", headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == {"node_id": app.config["ID"]}


def test_node_id_uses_second_app(app, app_factory, headers_for, normal_user):
    second = app_factory("second_node")
    response = second.test_client().get(
        "/api/config/node-id", headers=headers_for(normal_user, target_app=second)
    )
    assert response.status_code == 200
    assert response.json["result"] == {"node_id": second.config["ID"]}
    assert response.json["result"]["node_id"] != app.config["ID"]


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


def test_default_admin_creation_is_idempotent(mocker):
    mocker.patch(
        "fedbiomed_node_api.db.TinyDB", return_value=TinyDB(storage=MemoryStorage)
    )
    database = UserDatabase("users.json")
    credential = {"email": "admin@example.org", "password": "Test1234"}
    database.add_default_admin_user(credential)
    database.add_default_admin_user(credential)
    records = database.table("Users").all()
    assert len(records) == 1
    assert records[0]["user_email"] == credential["email"]
    assert records[0]["password_hash"] != credential["password"]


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


def test_disk_usage_of_file(mocker):
    path = mocker.patch.object(utils, "Path").return_value
    path.is_file.return_value = True
    path.stat.return_value.st_size = 1536

    assert utils.get_disk_usage("sample.bin") == "1.5 KB"


def test_disk_usage_of_directory(mocker):
    path = mocker.patch.object(utils, "Path").return_value
    path.is_file.return_value = False
    path.is_dir.return_value = True
    entry = mocker.Mock(spec=os.DirEntry)
    entry.is_symlink.return_value = False
    entry.is_file.return_value = True
    entry.stat.return_value.st_size = 1024
    filesystem = mocker.patch.object(utils, "os", wraps=os)
    filesystem.scandir.return_value = nullcontext([entry])
    mocker.patch.object(utils, "time").time.return_value = 0

    assert utils.get_disk_usage("sample") == "1.0 KB"


@pytest.mark.parametrize(
    "cached_size,refresh,expected",
    [(None, False, "6.0 B"), ("3.0 B", False, "3.0 B"), ("3.0 B", True, "6.0 B")],
)
def test_file_stats_cache(app, mocker, cached_size, refresh, expected):
    stat = mocker.patch.object(utils, "os", wraps=os)
    stat.stat.return_value = SimpleNamespace(st_ctime=0)
    mocker.patch.object(utils, "get_disk_usage", return_value="6.0 B")
    path = "sample.bin"
    with app.app_context():
        if cached_size is not None:
            RepositoryCache.file_sizes[path] = cached_size
        assert file_stats(path, refresh=refresh)[1] == expected


def test_missing_file_stats(app, mocker):
    stat = mocker.patch.object(utils, "os", wraps=os)
    stat.stat.side_effect = FileNotFoundError
    with app.app_context():
        assert file_stats("missing") == (None, "N/A")


def test_clear_repository_cache(app):
    with app.app_context():
        RepositoryCache.file_sizes["sample.bin"] = "3.0 B"
        RepositoryCache.clear_all()
        assert not RepositoryCache.file_sizes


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

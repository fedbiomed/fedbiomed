from pathlib import Path

import pytest
from fedbiomed_node_api.routes import node_management


@pytest.fixture
def log_dir(app):
    directory = Path(app.config["NODE_FEDBIOMED_ROOT"]) / "log"
    directory.mkdir(exist_ok=True)
    return directory


def test_application_log_pagination(tmp_path):
    path = tmp_path / "sample.log"
    path.write_text("first\nsecond\nthird\nfourth\n", encoding="utf-8")
    page = node_management._read_application_log_page(str(path), page_size=2)
    assert [item["raw"] for item in page["items"]] == ["third", "fourth"]
    assert page["has_more"] is True
    older = node_management._read_application_log_page(
        str(path), page_size=2, cursor=page["next_cursor"]
    )
    assert [item["raw"] for item in older["items"]] == ["first", "second"]
    assert older["has_more"] is False
    assert {item["id"] for item in page["items"]}.isdisjoint(
        item["id"] for item in older["items"]
    )


def test_log_files_and_download(client, user_headers, log_dir):
    name = node_management._APPLICATION_LOG_BASENAME
    (log_dir / name).write_text("hello\n")
    (log_dir / (name + ".1")).write_text("older\n")
    (log_dir / "unrelated.txt").write_text("not a log")
    result = client.get("/api/node/logs/files", headers=user_headers)
    assert result.status_code == 200
    names = [entry["name"] for entry in result.json["result"]["files"]]
    assert names[0] == name
    assert name + ".1" in names
    assert "unrelated.txt" not in names
    result = client.get(
        "/api/node/logs/download", query_string={"file": name}, headers=user_headers
    )
    assert result.status_code == 200
    assert result.data == b"hello\n"
    assert "attachment" in result.headers["Content-Disposition"]


@pytest.mark.parametrize(
    "params", [{"page_size": "bad"}, {"file": "../outside.txt"}, {"cursor": "bad"}]
)
def test_invalid_log_request(client, user_headers, log_dir, params):
    (log_dir / node_management._APPLICATION_LOG_BASENAME).write_text("line\n")
    assert (
        client.get(
            "/api/node/logs", query_string=params, headers=user_headers
        ).status_code
        == 400
    )


def test_download_missing_log(client, user_headers):
    name = node_management._APPLICATION_LOG_BASENAME + ".missing"
    assert (
        client.get(
            "/api/node/logs/download", query_string={"file": name}, headers=user_headers
        ).status_code
        == 404
    )

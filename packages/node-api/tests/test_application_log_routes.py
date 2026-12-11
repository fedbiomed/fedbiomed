# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import pytest
from fedbiomed_node_api.routes import node_management


@pytest.fixture
def application_log(log_dir):
    path = log_dir / node_management._APPLICATION_LOG_BASENAME
    path.write_text("first\nsecond\nthird\nfourth\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "cursor,lines,has_more,next_cursor",
    [(None, ["third", "fourth"], True, 13), (13, ["first", "second"], False, 0)],
)
def test_application_log_pagination(
    client, user_headers, application_log, cursor, lines, has_more, next_cursor
):
    params = {"page_size": 2}
    if cursor is not None:
        params["cursor"] = cursor
    response = client.get("/api/node/logs", query_string=params, headers=user_headers)

    assert response.status_code == 200
    page = response.json["result"]
    assert [item["raw"] for item in page["items"]] == lines
    assert page["has_more"] is has_more
    assert page["next_cursor"] == next_cursor


def test_lists_log_files(client, user_headers, log_dir, application_log):
    name = application_log.name
    (log_dir / (name + ".1")).write_text("older\n", encoding="utf-8")
    (log_dir / "unrelated.txt").write_text("not a log", encoding="utf-8")
    result = client.get("/api/node/logs/files", headers=user_headers)
    assert result.status_code == 200
    assert [entry["name"] for entry in result.json["result"]["files"]] == [
        name,
        name + ".1",
    ]


def test_download_log(client, user_headers, application_log):
    result = client.get(
        "/api/node/logs/download",
        query_string={"file": application_log.name},
        headers=user_headers,
    )
    assert result.status_code == 200
    assert result.data == b"first\nsecond\nthird\nfourth\n"
    assert "attachment" in result.headers["Content-Disposition"]


@pytest.mark.parametrize(
    "params", [{"page_size": "bad"}, {"file": "../outside.txt"}, {"cursor": "bad"}]
)
def test_invalid_log_request(client, user_headers, application_log, params):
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

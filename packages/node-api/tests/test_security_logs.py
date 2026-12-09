import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fedbiomed_node_api.routes import security_logs


@pytest.fixture
def audit_log(app):
    directory = Path(app.config["NODE_FEDBIOMED_ROOT"]) / "log"
    directory.mkdir(exist_ok=True)
    entries = [
        {
            "timestamp": "2026-01-01T10:00:00Z",
            "operation": "first",
            "status": "ok",
            "researcher_id": None,
        },
        {
            "timestamp": "2026-01-01T11:00:00Z",
            "operation": "second",
            "status": "error",
            "researcher_id": "researcher_test",
        },
        {
            "timestamp": "2026-01-01T12:00:00Z",
            "operation": "third",
            "status": "ok",
            "researcher_id": None,
        },
    ]
    path = directory / security_logs._SECURITY_LOG_BASENAME
    path.write_text("\n".join(json.dumps(item) for item in entries) + "\nmalformed\n")
    return entries


@pytest.mark.parametrize("value", ["2026-01-01T00:00:00Z", 1767225600, 1767225600000])
def test_parse_timestamp(value):
    assert security_logs._parse_timestamp(value) == datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )


def test_security_log_pagination(client, admin_headers, audit_log):
    endpoint = "/api/admin/security/logs"
    first = client.get(endpoint, query_string={"page_size": 2}, headers=admin_headers)
    second = client.get(
        endpoint,
        query_string={"page_size": 2, "current_page": 1},
        headers=admin_headers,
    )
    assert first.status_code == second.status_code == 200
    assert first.json["result"]["items"] == audit_log[:0:-1]
    assert second.json["result"]["items"] == audit_log[:1]


def test_security_log_filters(client, admin_headers, audit_log):
    response = client.get(
        "/api/admin/security/logs",
        query_string={"status": "ok", "researcher_id": "__none__"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json["result"]["items"] == [audit_log[2], audit_log[0]]


@pytest.mark.parametrize(
    "params",
    [
        {"page_size": "bad"},
        {"current_page": -1},
        {"start_ts": "invalid"},
        {"start_ts": "2026-01-02T00:00:00Z", "end_ts": "2026-01-01T00:00:00Z"},
    ],
)
def test_invalid_security_log_query(client, admin_headers, params):
    assert (
        client.get(
            "/api/admin/security/logs", query_string=params, headers=admin_headers
        ).status_code
        == 400
    )


def test_security_log_date_filter():
    start = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
    end = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    filters = {"start_dt": start, "end_dt": end}
    assert security_logs._matches_filters(
        {"timestamp": "2026-01-01T10:00:00Z"}, filters
    )
    assert security_logs._matches_filters(
        {"timestamp": "2026-01-01T12:00:00Z"}, filters
    )
    assert not security_logs._matches_filters(
        {"timestamp": "2026-01-01T12:01:00Z"}, filters
    )
    assert not security_logs._matches_filters({"timestamp": "bad"}, filters)

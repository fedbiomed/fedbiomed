# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import json
from datetime import datetime, timezone

import pytest
from fedbiomed_node_api.routes import security_logs


@pytest.mark.parametrize("value", ["2026-01-01T00:00:00Z", 1767225600, 1767225600000])
def test_parse_timestamp(value):
    assert security_logs._parse_timestamp(value) == datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )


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


@pytest.mark.parametrize(
    "timestamp,expected",
    [
        ("2026-01-01T09:59:00Z", False),
        ("2026-01-01T10:00:00Z", True),
        ("2026-01-01T12:00:00Z", True),
        ("2026-01-01T12:01:00Z", False),
        ("bad", False),
    ],
)
def test_security_log_date_filter(timestamp, expected):
    filters = {
        "start_dt": datetime(2026, 1, 1, 10, tzinfo=timezone.utc),
        "end_dt": datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
    }
    assert security_logs._matches_filters({"timestamp": timestamp}, filters) is expected


@pytest.fixture
def audit_log(log_dir):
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
            "status": "ok",
            "researcher_id": "researcher_test",
        },
        {
            "timestamp": "2026-01-01T12:00:00Z",
            "operation": "third",
            "status": "ok",
            "researcher_id": None,
        },
        {
            "timestamp": "2026-01-01T13:00:00Z",
            "operation": "fourth",
            "status": "error",
            "researcher_id": None,
        },
    ]
    path = log_dir / security_logs._SECURITY_LOG_BASENAME
    path.write_text("\n".join(json.dumps(item) for item in entries) + "\nmalformed\n")
    return entries


@pytest.mark.parametrize("page,indices", [(0, [3, 2]), (1, [1, 0])])
def test_security_log_pagination(client, admin_headers, audit_log, page, indices):
    response = client.get(
        "/api/admin/security/logs",
        query_string={"page_size": 2, "current_page": page},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json["result"]["items"] == [audit_log[index] for index in indices]


def test_security_log_filters(client, admin_headers, audit_log):
    response = client.get(
        "/api/admin/security/logs",
        query_string={"status": "ok", "researcher_id": "__none__"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json["result"]["items"] == [audit_log[2], audit_log[0]]

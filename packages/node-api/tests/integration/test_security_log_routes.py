# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from fedbiomed_node_api.routes import security_logs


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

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

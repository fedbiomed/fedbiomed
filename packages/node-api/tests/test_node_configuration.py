from types import SimpleNamespace

import pytest
from fedbiomed_node_api.helpers.config_schema import infer_config_field_type


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("True", "boolean"),
        ("false", "boolean"),
        ("0", "boolean"),
        ("32", "integer"),
        ("example", "string"),
    ],
)
def test_infer_config_field_type(raw, expected):
    assert infer_config_field_type(raw) == expected


def test_config_schema(client, user_headers):
    response = client.get("/api/node/config", headers=user_headers)
    assert response.status_code == 200
    fields = response.json["result"]["sections"]
    assert fields["default"]["fields"]["id"]["editable"] is False
    assert fields["security"]["fields"]["minimum_samples"]["type"] == "integer"
    assert fields["security"]["fields"]["training_plan_approval"]["type"] == "boolean"


@pytest.mark.parametrize(
    "section,values",
    [
        ("unknown", {"x": 1}),
        ("default", {"id": "new-id"}),
        ("security", {"minimum_samples": -1}),
        ("security", {"minimum_samples": "not-a-number"}),
        ("security", {"training_plan_approval": "invalid"}),
        ("security", {"hashing_algorithm": "unsupported"}),
    ],
)
def test_invalid_configuration(client, admin_headers, section, values):
    response = client.patch(
        "/api/node/config",
        json={"sections": {section: {"values": values}}},
        headers=admin_headers,
    )
    assert response.status_code == 400, response.json


def test_config_conflict_preserves_all_sections(app, client, admin_headers):
    config = app.extensions["node_api_config"].node_config
    config.set("security", "minimum_samples", "8")
    config.write()
    original_name = config.get("default", "name")
    sections = {
        "default": {"values": {"name": "New node name"}},
        "security": {
            "values": {"minimum_samples": 9},
            "base_values": {"minimum_samples": 7},
        },
    }
    response = client.patch(
        "/api/node/config", json={"sections": sections}, headers=admin_headers
    )
    assert response.status_code == 409, response.json
    config.read()
    assert config.getint("security", "minimum_samples") == 8
    assert config.get("default", "name") == original_name
    response = client.patch(
        "/api/node/config",
        json={"sections": sections, "force": True},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.json
    config.read()
    assert config.getint("security", "minimum_samples") == 9
    assert config.get("default", "name") == "New node name"


def test_running_node_requires_restart(client, admin_headers, services, mocker):
    mocker.patch.object(
        services["node_process_manager"],
        "get_status",
        return_value=SimpleNamespace(value="running"),
    )
    response = client.patch(
        "/api/node/config",
        json={"sections": {"security": {"values": {"minimum_samples": 7}}}},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.json
    assert response.json["result"]["requires_restart"] is True

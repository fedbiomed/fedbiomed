import pytest
from fedbiomed.node.node_pm import NodeProcessManager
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


@pytest.mark.parametrize("force,status", [(False, 409), (True, 200)])
def test_config_conflict_and_force(client, admin_headers, force, status):
    sections = {
        "default": {"values": {"name": "New node name"}},
        "security": {
            "values": {"minimum_samples": 9},
            "base_values": {"minimum_samples": 7},
        },
    }
    response = client.patch(
        "/api/node/config",
        json={"sections": sections, "force": force},
        headers=admin_headers,
    )
    assert response.status_code == status, response.json
    result = response.json["result"]["sections"]
    if force:
        assert result["security"]["minimum_samples"] == 9
        assert result["default"]["name"] == "New node name"
    else:
        assert set(result) == {"security"}
        assert "minimum_samples" in result["security"]["conflicts"]


def test_running_node_requires_restart(client, admin_headers, process_manager):
    process_manager.get_status.return_value = NodeProcessManager.State.RUNNING
    response = client.patch(
        "/api/node/config",
        json={"sections": {"security": {"values": {"minimum_samples": 7}}}},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.json
    assert response.json["result"]["requires_restart"] is True

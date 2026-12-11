import pytest
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.node.node_pm import NodeProcessManager


@pytest.mark.parametrize("action", ["start", "restart"])
def test_node_start_and_restart(client, user_headers, process_manager, action):
    process_manager.get_status.return_value = NodeProcessManager.State.RUNNING
    response = client.post(
        f"/api/node/{action}",
        json={"gpu_only": True, "gpu_num": -1, "debug": True},
        headers=user_headers,
    )
    assert response.status_code == 200
    call = getattr(process_manager, action).call_args.kwargs
    assert call["background"] is True
    assert call["node_args"] == {
        "gpu": True,
        "gpu_num": 0,
        "gpu_only": True,
        "debug": True,
    }
    assert call["reason"] == f"{action}_requested_from_gui"
    assert response.json["result"] == {
        "state": "running",
        "node_args": call["node_args"],
    }


def test_stop_node(client, user_headers, process_manager):
    response = client.post("/api/node/stop", json={}, headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"] == {"state": "stopped"}
    process_manager.stop.assert_called_once()
    assert process_manager.stop.call_args.kwargs["reason"] == "stop_requested_from_gui"


def test_node_status(app, client, user_headers, process_manager):
    process_manager.get_status.return_value = NodeProcessManager.State.RUNNING
    response = client.get("/api/node/status", headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"]["node_id"] == app.config["ID"]
    assert response.json["result"]["state"] == "running"


@pytest.mark.parametrize("action", ["start", "stop", "restart"])
def test_process_error(client, user_headers, process_manager, action):
    getattr(process_manager, action).side_effect = FedbiomedError("test failure")
    response = client.post(f"/api/node/{action}", json={}, headers=user_headers)
    assert response.status_code == 500
    assert "test failure" in response.json["message"]


def test_process_state_serialization(client, user_headers, process_manager):
    process_manager.get_process_state.return_value.to_dict.return_value = {
        "state": "stopped",
        "pid": None,
    }
    response = client.get("/api/node/process-state", headers=user_headers)
    assert response.status_code == 200
    assert response.json["result"]["state"] == "stopped"
    assert response.json["result"]["pid"] is None
    assert response.json["result"]["config_modified_after_startup"] is False

import pytest
from fedbiomed.common.exceptions import FedbiomedError
from fedbiomed.node.node_pm import NodeProcessManager
from fedbiomed_node_api.routes import certificates


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/api/certificates", {}),
        ("/api/certificates", {"certificate": "sample", "component_id": 42}),
        ("/api/certificates/inspect", {"certificate": "not a certificate"}),
        ("/api/certificates/replace", {"certificate": "sample"}),
    ],
)
def test_certificate_invalid_input(client, admin_headers, endpoint, body):
    assert client.post(endpoint, json=body, headers=admin_headers).status_code == 400


def test_register_certificate_delegates(client, admin_headers, mocker, process_manager):
    register = mocker.patch.object(
        certificates, "_register", return_value="researcher_test"
    )
    process_manager.get_status.return_value = NodeProcessManager.State.RUNNING
    response = client.post(
        "/api/certificates",
        json={"certificate": "mock PEM", "component_id": "researcher_test"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    register.assert_called_once_with("mock PEM", "researcher_test")
    assert response.json["result"] == {
        "component_id": "researcher_test",
        "requires_restart": True,
    }


def test_register_certificate_manager_error(client, admin_headers, mocker):
    mocker.patch.object(
        certificates, "_register", side_effect=FedbiomedError("invalid certificate")
    )
    assert (
        client.post(
            "/api/certificates", json={"certificate": "mock PEM"}, headers=admin_headers
        ).status_code
        == 400
    )


@pytest.mark.parametrize("found,status", [(True, 200), (False, 404)])
def test_delete_certificate_closes_manager(
    client, admin_headers, mocker, found, status
):
    manager = mocker.Mock()
    manager.get.return_value = {"component_id": "researcher_test"} if found else None
    mocker.patch.object(certificates, "_certificate_manager", return_value=manager)
    result = client.delete("/api/certificates/researcher_test", headers=admin_headers)
    assert result.status_code == status
    manager.close.assert_called_once_with()
    if found:
        manager.delete.assert_called_once_with(component_id="researcher_test")
    else:
        manager.delete.assert_not_called()


def test_export_only_public_certificate(client, admin_headers, mocker):
    public = "public certificate"
    mocker.patch.object(certificates, "read_file", return_value=public)
    response = client.get("/api/certificates/export", headers=admin_headers)

    assert response.status_code == 200
    assert response.json["result"]["certificate"] == public
    assert set(response.json["result"]) == {"component_id", "filename", "certificate"}
    assert "PRIVATE KEY" not in response.get_data(as_text=True)


def test_invalid_pair_does_not_replace_files(client, admin_headers, mocker):
    write = mocker.patch.object(certificates, "write_certificate_pair")
    response = client.post(
        "/api/certificates/replace",
        json={"certificate": "invalid", "private_key": "invalid"},
        headers=admin_headers,
    )

    assert response.status_code == 400
    assert response.json["success"] is False
    write.assert_not_called()


def test_replace_certificate_passes_pair_to_core(
    client, admin_headers, mocker, process_manager
):
    validate = mocker.patch.object(certificates, "validate_certificate_pair")
    write = mocker.patch.object(
        certificates, "write_certificate_pair", return_value={"public": "backup"}
    )
    mocker.patch.object(
        certificates, "_own_certificate", return_value={"certificate": "new PEM"}
    )
    process_manager.get_status.return_value = NodeProcessManager.State.RUNNING
    response = client.post(
        "/api/certificates/replace",
        json={"certificate": "new PEM", "private_key": "new key"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert validate.call_args.args[:2] == ("new PEM", "new key")
    assert write.call_args.args[1:] == ("new PEM", "new key")
    assert response.json["result"]["requires_restart"] is True
    assert "new key" not in response.get_data(as_text=True)


def test_certificate_status(app, client, admin_headers, process_manager, mocker):
    mocker.patch.object(certificates, "_registered_certificates", return_value=[])
    mocker.patch.object(certificates, "certificate_diagnostics", return_value=[])
    mocker.patch.object(certificates, "read_file", return_value="public certificate")
    process_manager.get_status.return_value = NodeProcessManager.State.RUNNING
    response = client.get("/api/certificates/status", headers=admin_headers)
    assert response.status_code == 200
    result = response.json["result"]
    assert result["node_id"] == app.config["ID"]
    assert result["registered"] == []
    assert result["mtls_enabled"] is False
    assert result["node_state"] == "running"
    assert result["certificate"]["certificate"] == "public certificate"
    assert "PRIVATE KEY" not in response.get_data(as_text=True)


def test_generate_certificate_delegates_to_core(client, admin_headers, mocker):
    mocker.patch.object(
        certificates,
        "generate_component_certificate",
        return_value=("key.pem", "cert.pem"),
    )
    mocker.patch.object(
        certificates, "read_file", side_effect=["mock certificate", "mock private key"]
    )
    write = mocker.patch.object(certificates, "write_certificate_pair", return_value={})
    mocker.patch.object(
        certificates,
        "_own_certificate",
        return_value={"certificate": "mock certificate"},
    )
    response = client.post("/api/certificates/generate", json={}, headers=admin_headers)
    assert response.status_code == 200, response.json
    assert write.call_args.args[1:] == ("mock certificate", "mock private key")
    assert response.json["result"]["requires_restart"] is False
    assert "mock private key" not in response.get_data(as_text=True)


def test_connection_state_marks_stopped_node_stale(client, admin_headers, mocker):
    manager = mocker.patch.object(
        certificates, "NodeConnectionStateManager"
    ).return_value
    manager.get_connection_state.return_value.to_dict.return_value = {
        "state": "connected"
    }
    manager.get_connection_history.return_value = []
    response = client.get("/api/certificates/connection", headers=admin_headers)
    assert response.status_code == 200
    assert response.json["result"]["stale"] is True
    assert response.json["result"]["state"] == {"state": "connected"}

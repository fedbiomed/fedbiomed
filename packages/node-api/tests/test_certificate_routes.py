from pathlib import Path
from types import SimpleNamespace

import pytest
from fedbiomed.common.exceptions import FedbiomedError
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


def test_register_certificate_delegates(client, admin_headers, mocker):
    register = mocker.patch.object(
        certificates, "_register", return_value="researcher_test"
    )
    mocker.patch.object(certificates, "_restart_required", return_value=True)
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
    mocker.patch.object(certificates, "_restart_required", return_value=False)
    result = client.delete("/api/certificates/researcher_test", headers=admin_headers)
    assert result.status_code == status
    manager.close.assert_called_once_with()
    if found:
        manager.delete.assert_called_once_with(component_id="researcher_test")
    else:
        manager.delete.assert_not_called()


def test_export_only_public_certificate(app, client, admin_headers):
    cfg = app.extensions["node_api_config"].node_config
    public = Path(cfg.getpath("certificate", "public_key")).read_text()
    response = client.get("/api/certificates/export", headers=admin_headers)
    assert response.status_code == 200
    assert response.json["result"]["certificate"] == public
    assert set(response.json["result"]) == {"component_id", "filename", "certificate"}
    assert "PRIVATE KEY" not in response.get_data(as_text=True)


def test_invalid_pair_does_not_replace_files(app, client, admin_headers, mocker):
    config = app.extensions["node_api_config"].node_config
    public_path = Path(config.getpath("certificate", "public_key"))
    original = public_path.read_bytes()
    write = mocker.patch.object(certificates, "write_certificate_pair")
    response = client.post(
        "/api/certificates/replace",
        json={"certificate": "invalid", "private_key": "invalid"},
        headers=admin_headers,
    )
    assert response.status_code == 400
    write.assert_not_called()
    assert public_path.read_bytes() == original


def test_replace_certificate_passes_pair_to_core(client, admin_headers, mocker):
    validate = mocker.patch.object(certificates, "validate_certificate_pair")
    write = mocker.patch.object(
        certificates, "write_certificate_pair", return_value={"public": "backup"}
    )
    mocker.patch.object(
        certificates, "_own_certificate", return_value={"certificate": "new PEM"}
    )
    mocker.patch.object(certificates, "_restart_required", return_value=True)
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


def test_certificate_status(app, client, admin_headers, services, mocker):
    mocker.patch.object(certificates, "_registered_certificates", return_value=[])
    mocker.patch.object(certificates, "certificate_diagnostics", return_value=[])
    mocker.patch.object(
        services["node_process_manager"],
        "get_status",
        return_value=SimpleNamespace(value="running"),
    )
    response = client.get("/api/certificates/status", headers=admin_headers)
    assert response.status_code == 200
    result = response.json["result"]
    assert result["node_id"] == app.config["ID"]
    assert result["registered"] == []
    assert isinstance(result["mtls_enabled"], bool)
    assert "PRIVATE KEY" not in response.get_data(as_text=True)


def test_inspect_own_public_certificate(app, client, admin_headers):
    cfg = app.extensions["node_api_config"].node_config
    public = Path(cfg.getpath("certificate", "public_key")).read_text()
    result = client.post(
        "/api/certificates/inspect",
        json={"certificate": public},
        headers=admin_headers,
    )
    assert result.status_code == 200, result.json
    assert result.json["result"]["fingerprint"]


def test_generate_certificate_delegates_to_core(client, admin_headers, mocker):
    def generate(**kwargs):
        directory = Path(kwargs["folder"])
        private = directory / "key.pem"
        public = directory / "cert.pem"
        private.write_text("mock private key")
        public.write_text("mock certificate")
        return str(private), str(public)

    mocker.patch.object(
        certificates, "generate_component_certificate", side_effect=generate
    )
    write = mocker.patch.object(certificates, "write_certificate_pair", return_value={})
    mocker.patch.object(
        certificates,
        "_own_certificate",
        return_value={"certificate": "mock certificate"},
    )
    mocker.patch.object(certificates, "_restart_required", return_value=False)
    response = client.post("/api/certificates/generate", json={}, headers=admin_headers)
    assert response.status_code == 200, response.json
    assert write.call_args.args[1:] == ("mock certificate", "mock private key")
    assert response.json["result"]["requires_restart"] is False
    assert "mock private key" not in response.get_data(as_text=True)


def test_connection_state_marks_stopped_node_stale(
    client, admin_headers, services, mocker
):
    manager = mocker.patch.object(
        certificates, "NodeConnectionStateManager"
    ).return_value
    manager.get_connection_state.return_value.to_dict.return_value = {
        "state": "connected"
    }
    manager.get_connection_history.return_value = []
    mocker.patch.object(
        services["node_process_manager"],
        "get_status",
        return_value=SimpleNamespace(value="stopped"),
    )
    response = client.get("/api/certificates/connection", headers=admin_headers)
    assert response.status_code == 200
    assert response.json["result"]["stale"] is True
    assert response.json["result"]["state"] == {"state": "connected"}

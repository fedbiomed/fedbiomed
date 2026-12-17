# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Certificate route integration tests with a temporary node and SQLite registry."""

from pathlib import Path

import pytest
from fedbiomed.common.certificate_manager import (
    CertificateManager,
    generate_component_certificate,
    validate_certificate_pair,
)
from fedbiomed.node.node_pm import NodeConnectionStateManager, NodeProcessManager
from fedbiomed.transport.client import ClientStatus


@pytest.fixture
def app(node_app_factory):
    return node_app_factory()


@pytest.fixture
def registry(app):
    return CertificateManager(app.config["NODE_DB_PATH"], component_type="NODE")


@pytest.fixture
def researcher_certificate(tmp_path):
    _, pem = generate_component_certificate(
        component_type="RESEARCHER",
        component_id="researcher_test",
        folder=str(tmp_path),
        name="researcher",
        host="localhost",
    )
    return Path(pem).read_text()


@pytest.fixture
def running_node(process_manager, mocker):
    """Report a running process without starting a node subprocess."""
    mocker.patch.object(
        process_manager,
        "get_status",
        autospec=True,
        return_value=NodeProcessManager.State.RUNNING,
    )


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/api/certificates", {}),
        ("/api/certificates", {"certificate": "sample", "component_id": 42}),
        ("/api/certificates/inspect", {}),
        ("/api/certificates/inspect", {"certificate": "not a certificate"}),
        ("/api/certificates/replace", {"private_key": "invalid"}),
        ("/api/certificates/replace", {"certificate": "sample"}),
    ],
)
def test_certificate_invalid_input(client, admin_headers, endpoint, body):
    response = client.post(endpoint, json=body, headers=admin_headers)
    assert response.status_code == 400
    assert response.json["success"] is False
    assert response.json["message"]


def test_register_certificate_delegates(
    client, admin_headers, running_node, registry, researcher_certificate
):
    response = client.post(
        "/api/certificates",
        json={"certificate": researcher_certificate, "component_id": "researcher_test"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert response.json["result"] == {
        "component_id": "researcher_test",
        "requires_restart": True,
    }
    assert registry.get("researcher_test")["certificate"] == researcher_certificate


def test_register_certificate_rejects_mismatched_identity(
    client, admin_headers, registry, researcher_certificate
):
    response = client.post(
        "/api/certificates",
        json={
            "certificate": researcher_certificate,
            "component_id": "researcher_other",
        },
        headers=admin_headers,
    )
    assert response.status_code == 400
    assert "does not match the certificate identity" in response.json["message"]
    assert registry.list() == []


def test_register_certificate_manager_error(client, admin_headers, registry):
    response = client.post(
        "/api/certificates", json={"certificate": "invalid PEM"}, headers=admin_headers
    )
    assert response.status_code == 400
    assert "not a PEM encoded certificate" in response.json["message"]
    assert registry.list() == []


@pytest.mark.parametrize("target,status", [("researcher_test", 200), ("missing", 404)])
def test_delete_certificate(
    client, admin_headers, registry, researcher_certificate, target, status
):
    registry.register(researcher_certificate)

    response = client.delete(f"/api/certificates/{target}", headers=admin_headers)

    assert response.status_code == status
    if status == 200:
        assert response.json["result"]["component_id"] == target
        assert registry.get(target) is None
    else:
        assert response.json["message"] == f"No certificate is registered for {target}"
        assert registry.get("researcher_test")["certificate"] == researcher_certificate


@pytest.fixture
def certificate_paths(app):
    cfg = app.extensions["node_api_config"].node_config
    return Path(cfg.getpath("certificate", "public_key")), Path(
        cfg.getpath("certificate", "private_key")
    )


def test_invalid_pair_does_not_replace_files(client, admin_headers, certificate_paths):
    public, key = certificate_paths
    original = public.read_text()
    response = client.post(
        "/api/certificates/replace",
        json={"certificate": "invalid", "private_key": "invalid"},
        headers=admin_headers,
    )

    assert response.status_code == 400
    assert response.json["success"] is False
    assert public.read_text() == original
    validate_certificate_pair(original, key.read_text())


def test_replace_certificate_passes_pair_to_core(
    app, client, admin_headers, tmp_path, running_node, certificate_paths
):
    key, pem = generate_component_certificate(
        component_type="NODE",
        component_id=app.config["ID"],
        folder=str(tmp_path),
        name="replacement",
    )
    replacement = Path(pem).read_text()
    response = client.post(
        "/api/certificates/replace",
        json={"certificate": replacement, "private_key": Path(key).read_text()},
        headers=admin_headers,
    )
    assert response.status_code == 200
    assert "PRIVATE KEY" not in response.get_data(as_text=True)
    assert response.json["result"]["requires_restart"] is True
    public, stored_key = certificate_paths
    assert public.read_text() == replacement
    validate_certificate_pair(replacement, stored_key.read_text(), app.config["ID"])


def test_certificate_status(
    app,
    client,
    admin_headers,
    running_node,
    certificate_paths,
    registry,
    researcher_certificate,
):
    registry.register(researcher_certificate)
    response = client.get("/api/certificates/status", headers=admin_headers)
    assert response.status_code == 200
    result = response.json["result"]
    assert result["node_id"] == app.config["ID"]
    [registered] = result["registered"]
    assert registered["component_id"] == "researcher_test"
    assert registered["certificate"] == researcher_certificate
    assert result["mtls_enabled"] is False
    assert result["node_state"] == "running"
    assert result["certificate"]["certificate"] == certificate_paths[0].read_text()


def test_certificate_status_with_malformed_pem(
    client, admin_headers, certificate_paths
):
    public, _ = certificate_paths
    public.write_text("invalid PEM")

    response = client.get("/api/certificates/status", headers=admin_headers)

    assert response.status_code == 200
    summary = response.json["result"]["certificate"]
    assert summary["fingerprint"] is None
    assert summary["expires_in_days"] is None
    assert summary["expiring_soon"] is False


def test_generate_certificate_delegates_to_core(
    app, client, admin_headers, certificate_paths
):
    public, key = certificate_paths
    original = public.read_text()
    response = client.post("/api/certificates/generate", json={}, headers=admin_headers)
    assert response.status_code == 200
    assert "PRIVATE KEY" not in response.get_data(as_text=True)
    result = response.json["result"]
    assert result["requires_restart"] is False
    assert result["certificate"]["certificate"] == public.read_text() != original
    assert Path(result["backups"]["certificate"]).read_text() == original
    validate_certificate_pair(public.read_text(), key.read_text(), app.config["ID"])


@pytest.mark.parametrize(
    "state,stale",
    [
        (NodeProcessManager.State.STOPPED, True),
        (NodeProcessManager.State.RUNNING, False),
    ],
)
def test_connection_state_marks_stopped_node_stale(
    app, client, admin_headers, process_manager, mocker, state, stale
):
    mocker.patch.object(
        process_manager, "get_status", autospec=True, return_value=state
    )
    manager = NodeConnectionStateManager(app.extensions["node_api_config"].node_config)
    manager.set_state(
        state=ClientStatus.CONNECTED, host="localhost", port="50051", mtls=False
    )
    response = client.get("/api/certificates/connection", headers=admin_headers)
    assert response.status_code == 200
    result = response.json["result"]
    assert result["stale"] is stale
    assert result["state"]["state"] == "connected"
    assert result["node_state"] == state.value

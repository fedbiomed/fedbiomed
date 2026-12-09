import pytest
from fedbiomed.common.constants import NODE_DATA_FOLDER, UserRoleType
from fedbiomed.node.config import node_component
from fedbiomed_node_api.application import create_app
from fedbiomed_node_api.helpers.auth_helpers import set_password_hash
from flask_jwt_extended import create_access_token


@pytest.fixture
def app(tmp_path, monkeypatch):
    root = tmp_path / "node"
    monkeypatch.setenv("FBM_SECURITY_MINIMUM_SAMPLES", "2")
    node_component.initiate(str(root))
    monkeypatch.setenv("DATA_PATH", str(root / NODE_DATA_FOLDER))
    return create_app(root, {"TESTING": True})


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def services(app):
    return app.extensions["node_api_services"]


@pytest.fixture
def users(services):
    return services["user_database"].table("Users")


@pytest.fixture
def admin_user(users):
    return next(user for user in users.all() if user["user_role"] == UserRoleType.ADMIN)


@pytest.fixture
def normal_user(users):
    user = {
        "user_id": "user_test",
        "user_email": "test@example.org",
        "user_name": "Test",
        "user_surname": "User",
        "user_role": UserRoleType.USER,
        "password_hash": set_password_hash("TestPass123"),
    }
    users.insert(user)
    return user


@pytest.fixture
def headers_for(app):
    def make(user, **overrides):
        claims = {
            "role": user["user_role"],
            "email": user["user_email"],
            "name": user["user_name"],
            "surname": user["user_surname"],
        }
        claims.update(overrides)
        with app.app_context():
            jwt = create_access_token(
                identity=user["user_id"], additional_claims=claims
            )
        return {"Authorization": f"Bearer {jwt}"}

    return make


@pytest.fixture
def admin_headers(headers_for, admin_user):
    return headers_for(admin_user)


@pytest.fixture
def user_headers(headers_for, normal_user):
    return headers_for(normal_user)


@pytest.fixture
def data_dir(app):
    from pathlib import Path

    return Path(app.config["DATA_PATH_RW"])


@pytest.fixture
def dataset_body(data_dir):
    (data_dir / "sample.csv").write_text("feature,target\n1,0\n2,1\n3,0\n")
    return {
        "name": "Sample dataset",
        "type": "csv",
        "tags": ["sample"],
        "desc": "Synthetic CSV fixture",
        "path": ["sample.csv"],
    }


@pytest.fixture
def saved_dataset(client, user_headers, dataset_body):
    response = client.post("/api/datasets/add", json=dataset_body, headers=user_headers)
    assert response.status_code == 200, response.get_json()
    return response.json["result"]

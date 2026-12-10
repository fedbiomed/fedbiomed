from configparser import ConfigParser
from pathlib import Path
from unittest.mock import patch

import pytest
from cachelib import SimpleCache
from fedbiomed.common.constants import NODE_DATA_FOLDER, UserRoleType
from fedbiomed.common.logger import logger
from fedbiomed.node.config import NodeConfig, node_component
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed.node.node_pm import NodeProcessManager
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager
from fedbiomed_node_api import application
from fedbiomed_node_api.config import Config
from fedbiomed_node_api.db import UserDatabase
from fedbiomed_node_api.helpers.auth_helpers import set_password_hash
from flask_jwt_extended import create_access_token, create_refresh_token
from tinydb import TinyDB
from tinydb.storages import MemoryStorage


@pytest.fixture
def app_factory(tmp_path, mocker):
    """Build the real Flask application with isolated node dependencies."""

    def make(node_id="node_test"):
        root = tmp_path / node_id
        data = root / NODE_DATA_FOLDER
        data.mkdir(parents=True)
        parser = ConfigParser()
        parser.read_dict(
            {
                "default": {"id": node_id, "name": "Test node", "db": "node.sqlite"},
                "security": {
                    "minimum_samples": "2",
                    "training_plan_approval": "false",
                    "hashing_algorithm": "SHA256",
                },
                "researcher": {"ip": "localhost", "port": "50051"},
                "authentication": {"mutual_authentication": "false"},
                "certificate": {
                    "public_key": "certificate.pem",
                    "private_key": "key.pem",
                },
            }
        )
        node_config = mocker.Mock(spec=NodeConfig)
        node_config.COMPONENT_TYPE = NodeConfig.COMPONENT_TYPE
        node_config._cfg = parser
        node_config.sections.side_effect = parser.sections
        node_config.get.side_effect = parser.get
        node_config.getint.side_effect = parser.getint
        node_config.getbool.side_effect = parser.getboolean
        node_config.set.side_effect = parser.set
        node_config.getpath.side_effect = lambda section, key: str(
            root / "etc" / parser.get(section, key)
        )

        def configure(config, _root):
            config.node_config = node_config
            config.configuration.update(
                ID=node_id,
                NODE_FEDBIOMED_ROOT=str(root),
                DATA_PATH_RW=str(data),
                DATA_PATH_SAVE=str(data),
                NODE_DB_PATH=str(root / "node.sqlite"),
            )

        users = TinyDB(storage=MemoryStorage)
        user_database = mocker.Mock(spec=UserDatabase)
        user_database.table.side_effect = users.table
        users.table("Users").insert(
            {
                "user_id": "user_admin",
                "user_email": "admin@example.org",
                "user_name": "Test",
                "user_surname": "Admin",
                "user_role": UserRoleType.ADMIN,
            }
        )
        datasets = mocker.Mock(spec=DatasetManager)
        datasets.list_my_datasets.return_value = []
        datasets.search_conflicting_tags.return_value = []
        datasets.get_dataset.return_value = None
        process = mocker.Mock(spec=NodeProcessManager)
        process.get_status.return_value = NodeProcessManager.State.STOPPED
        process.get_process_state.return_value.to_dict.return_value = {
            "state": "stopped"
        }

        def initialize(app, _config):
            app.extensions["node_api_services"] = {
                "user_database": user_database,
                "dataset_manager": datasets,
                "node_process_manager": process,
                "training_plan_manager": mocker.Mock(spec=TrainingPlanSecurityManager),
                "cache": SimpleCache(),
                "repository_file_sizes": {},
            }

        with (
            patch.object(
                Config, "generate_config", autospec=True, side_effect=configure
            ),
            patch.object(application, "init_services", side_effect=initialize),
        ):
            return application.create_app(
                root,
                {
                    "TESTING": True,
                    "SECRET_KEY": "test-signing-key-only-for-node-api-tests",
                },
            )

    return make


@pytest.fixture
def app(app_factory):
    return app_factory()


@pytest.fixture
def node_app_factory(tmp_path, monkeypatch, mocker):
    """Create on-disk node state for integration and full API workflows."""
    mocker.patch.object(logger, "set_application_logs")
    mocker.patch.object(logger, "set_security_logs")

    def make(name="node"):
        root = tmp_path / name
        with monkeypatch.context() as environment:
            environment.setenv("FBM_SECURITY_MINIMUM_SAMPLES", "2")
            environment.setenv("DATA_PATH", str(root / NODE_DATA_FOLDER))
            node_component.initiate(str(root))
            return application.create_app(root, {"TESTING": True})

    return make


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
def registration_form():
    """Return a fresh valid payload for account creation or registration."""
    password = "Strong123"
    return {
        "email": "new@example.org",
        "name": "New",
        "surname": "User",
        "password": password,
        "confirm": password,
    }


@pytest.fixture
def headers_for(app):
    def make(user, *, target_app=app, refresh=False, **token_options):
        claims = {
            "role": user["user_role"],
            "email": user["user_email"],
            "name": user["user_name"],
            "surname": user["user_surname"],
        }
        create_token = create_refresh_token if refresh else create_access_token
        with target_app.app_context():
            jwt = create_token(
                identity=user["user_id"], additional_claims=claims, **token_options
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
    return Path(app.config["DATA_PATH_RW"])


@pytest.fixture
def dataset_body():
    return {
        "name": "Sample dataset",
        "type": "csv",
        "tags": ["sample"],
        "desc": "Synthetic CSV fixture",
        "path": ["sample.csv"],
    }


@pytest.fixture
def sample_csv(data_dir):
    path = data_dir / "sample.csv"
    path.write_text("feature,target\n1,0\n2,1\n3,0\n", encoding="utf-8")
    return path


@pytest.fixture
def dataset_manager(services):
    return services["dataset_manager"]


@pytest.fixture
def process_manager(services):
    return services["node_process_manager"]


@pytest.fixture
def dataset_record(data_dir, dataset_body):
    """Provide dataset metadata for route tests."""
    return {
        "dataset_id": "dataset_test",
        "name": dataset_body["name"],
        "description": dataset_body["desc"],
        "tags": dataset_body["tags"],
        "path": str(data_dir / dataset_body["path"][0]),
    }


@pytest.fixture
def log_dir(app):
    directory = Path(app.config["NODE_FEDBIOMED_ROOT"]) / "log"
    directory.mkdir()
    return directory

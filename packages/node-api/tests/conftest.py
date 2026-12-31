# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

from configparser import ConfigParser
from pathlib import Path
from unittest.mock import patch

import pytest
from cachelib import SimpleCache
from fedbiomed.common.constants import NODE_DATA_FOLDER
from fedbiomed.common.db_migrations import upgrade_database
from fedbiomed.common.logger import logger
from fedbiomed.node.config import NodeConfig, node_component
from fedbiomed.node.db_entries import NodeProcessStateEntry
from fedbiomed.node.node_pm import NodeProcessManager
from fedbiomed_node_api import application
from fedbiomed_node_api import services as api_services
from fedbiomed_node_api.config import Config
from fedbiomed_node_api.db_entries import UserEntry
from flask_jwt_extended import create_access_token, create_refresh_token


@pytest.fixture
def node_db_path(tmp_path):
    """Path of the database of a node, with its tables."""
    path = str(tmp_path / "node.sqlite")
    upgrade_database(path, "NODE")
    return path


@pytest.fixture
def app_factory(tmp_path, mocker):
    """Build the real Flask application with isolated node dependencies."""

    def make(node_id="node_test"):
        root = tmp_path / node_id
        data = root / NODE_DATA_FOLDER
        data.mkdir(parents=True)
        (root / "etc").mkdir()
        parser = ConfigParser()
        parser.read_dict(
            {
                "default": {"id": node_id, "name": "Test node", "db": "node.sqlite"},
                "security": {
                    "minimum_samples": "2",
                    "training_plan_approval": "false",
                },
                "researcher": {"ip": "localhost", "port": "50051"},
                "authentication": {"mutual_authentication": "false"},
                "certificate": {
                    "public_key": "certificate.pem",
                    "private_key": "key.pem",
                },
            }
        )
        node_config = mocker.create_autospec(NodeConfig, instance=True)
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

        # As loading the configuration does
        upgrade_database(node_config.getpath("default", "db"), "NODE")

        def configure(config, _root):
            config.node_config = node_config
            config.configuration.update(
                ID=node_id,
                ENABLE_NODE_MANAGEMENT=True,
                NODE_FEDBIOMED_ROOT=str(root),
                DATA_PATH_RW=str(data),
                DATA_PATH_SAVE=str(data),
                NODE_DB_PATH=node_config.getpath("default", "db"),
                DEFAULT_ADMIN_CREDENTIAL={
                    "email": "admin@example.org",
                    "password": "Test1234",
                },
            )

        with (
            patch.object(
                Config, "generate_config", autospec=True, side_effect=configure
            ),
            patch.object(api_services, "DatasetManager", autospec=True),
            patch.object(api_services, "NodeProcessManager", autospec=True) as process,
            patch.object(api_services, "TrainingPlanSecurityManager", autospec=True),
            patch.object(
                api_services,
                "FileSystemCache",
                autospec=True,
                return_value=SimpleCache(),
            ),
        ):
            process.return_value.get_status.return_value = (
                NodeProcessManager.State.STOPPED
            )
            process.return_value.get_process_state.return_value = NodeProcessStateEntry(
                node_id=node_id,
                node_name="Test node",
                state="stopped",
                action="stop",
                pid=123,
            )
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
def minimum_samples():
    """Default for on-disk nodes, overridable by individual test cases."""
    return 2


@pytest.fixture
def node_app_factory(tmp_path, monkeypatch, mocker, minimum_samples):
    """Create on-disk node state for integration and full API workflows."""
    # Core resolves these overrides on every read, including certificate replacement.
    for key in (
        "FBM_DEFAULT_DB",
        "FBM_CERTIFICATE_PUBLIC_KEY",
        "FBM_CERTIFICATE_PRIVATE_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    mocker.patch.object(logger, "set_application_logs", autospec=True)
    mocker.patch.object(logger, "set_security_logs", autospec=True)

    def make(name="node"):
        root = tmp_path / name
        with monkeypatch.context() as environment:
            environment.setenv("FBM_SECURITY_MINIMUM_SAMPLES", str(minimum_samples))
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
    return services["user_manager"]


@pytest.fixture
def admin_user(users):
    return next(
        user for user in users.list_users() if user["user_role"] == UserEntry.Role.ADMIN
    )


@pytest.fixture
def normal_user(users):
    return users.add_user("test@example.org", "TestPass123", "Test", "User")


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
def core_dataset(dataset_manager, sample_csv):
    """Register a real CSV through Core without sending a setup request."""
    return dataset_manager.add_database(
        name="Sample",
        data_type="csv",
        tags=["sample"],
        description="API integration test",
        path=str(sample_csv),
    )


@pytest.fixture
def log_dir(app):
    directory = Path(app.config["NODE_FEDBIOMED_ROOT"]) / "log"
    directory.mkdir()
    return directory

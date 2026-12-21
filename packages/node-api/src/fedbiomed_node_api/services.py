"""Node services owned by an API application, resolved within its context."""

from pathlib import Path

from cachelib import FileSystemCache
from fedbiomed.node.dataset_manager import DatasetManager
from fedbiomed.node.node_pm import NodeProcessManager
from fedbiomed.node.training_plan_security_manager import TrainingPlanSecurityManager
from flask import current_app
from werkzeug.local import LocalProxy

from .user_manager import UserManager


def service_proxy(name):
    """Resolve a service for the current application without import-time I/O."""
    return LocalProxy(lambda: current_app.extensions["node_api_services"][name])


def init_services(app, config):
    users = UserManager(config["NODE_DB_PATH"])
    admin = config.configuration.pop("DEFAULT_ADMIN_CREDENTIAL")
    users.add_default_admin(admin["email"], admin["password"])
    app.extensions["node_api_services"] = {
        "user_manager": users,
        "dataset_manager": DatasetManager(
            config["NODE_DB_PATH"],
            min_samples=config.node_config.getint("security", "minimum_samples"),
        ),
        "node_process_manager": NodeProcessManager(config.node_config),
        "training_plan_manager": TrainingPlanSecurityManager(
            db=config["NODE_DB_PATH"],
            node_name=config.node_config.get("default", "name"),
            node_id=config["ID"],
            tp_approval=config.node_config.getbool(
                "security", "training_plan_approval"
            ),
        ),
        "cache": FileSystemCache(
            str(Path(config["NODE_FEDBIOMED_ROOT"]) / "var" / "api_cache")
        ),
        "repository_file_sizes": {},
    }

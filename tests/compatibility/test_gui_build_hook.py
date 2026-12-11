import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("hatchling")


@pytest.fixture
def hook():
    path = Path(__file__).resolve().parents[2] / "packages/node-ui/hatch_build.py"
    spec = importlib.util.spec_from_file_location("gui_build_hook", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ui(tmp_path):
    directory = tmp_path / "ui"
    (directory / "build").mkdir(parents=True)
    return directory


def test_skip_build_with_existing_assets(hook, ui, monkeypatch):
    monkeypatch.setenv("FBM_SKIP_FRONTEND_BUILD", "1")
    (ui / "build/index.html").touch()
    yarn = Mock(side_effect=AssertionError("Yarn must not be needed"))
    monkeypatch.setattr(hook.shutil, "which", yarn)
    assert hook.build_frontend(ui) == ui / "build"
    yarn.assert_not_called()


def test_missing_assets_trigger_build_even_with_skip(hook, ui, monkeypatch):
    monkeypatch.setenv("FBM_SKIP_FRONTEND_BUILD", "1")
    monkeypatch.setattr(hook.shutil, "which", lambda _: "yarn")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[-1] == "build":
            (ui / "build/index.html").touch()

    monkeypatch.setattr(hook.subprocess, "run", run)
    assert hook.build_frontend(ui) == ui / "build"
    assert commands == [["yarn", "install"], ["yarn", "build"]]


def test_missing_yarn_fails(hook, ui, monkeypatch):
    monkeypatch.delenv("FBM_SKIP_FRONTEND_BUILD", raising=False)
    monkeypatch.setattr(hook.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="Yarn is required"):
        hook.build_frontend(ui)


def test_failed_build_retries_three_times(hook, ui, monkeypatch):
    monkeypatch.setattr(hook.shutil, "which", lambda _: "yarn")
    run = Mock(side_effect=subprocess.CalledProcessError(1, "yarn"))
    monkeypatch.setattr(hook.subprocess, "run", run)
    monkeypatch.setattr(hook.time, "sleep", lambda _: None)
    with pytest.raises(subprocess.CalledProcessError):
        hook.build_frontend(ui)
    assert run.call_count == 3


def test_build_without_index_fails(hook, ui, monkeypatch):
    monkeypatch.setattr(hook.shutil, "which", lambda _: "yarn")
    monkeypatch.setattr(hook.subprocess, "run", Mock())
    with pytest.raises(RuntimeError, match="did not produce"):
        hook.build_frontend(ui)

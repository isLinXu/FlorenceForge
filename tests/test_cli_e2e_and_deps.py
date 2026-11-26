"""CLI end-to-end smoke tests and dependency consistency checks."""

import json
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from florence_forge.cli.commands_serve import run_serve_task
from florence_forge.cli.main import create_parser, main

ROOT = Path(__file__).resolve().parent.parent


def _extract_pkg_name(spec: str) -> str:
    base = re.split(r"[<>=!~;\s]", spec.strip(), maxsplit=1)[0]
    return base.split("[", 1)[0].strip().lower().replace("_", "-")


@pytest.mark.unit
def test_pyproject_and_requirements_core_in_sync():
    tomllib = pytest.importorskip("tomllib", reason="Python 3.11+ tomllib") if sys.version_info < (3, 11) else __import__("tomllib")
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_pkgs = {_extract_pkg_name(dep) for dep in pyproject["project"]["dependencies"]}

    req_lines = [
        line.split("#", 1)[0].strip()
        for line in (ROOT / "requirements-core.txt").read_text(encoding="utf-8").splitlines()
    ]
    req_pkgs = {_extract_pkg_name(line) for line in req_lines if line}

    missing_in_core = pyproject_pkgs - req_pkgs
    assert not missing_in_core, (
        f"Dependencies in pyproject.toml missing from requirements-core.txt: {sorted(missing_in_core)}"
    )


@pytest.mark.unit
def test_cli_generate_and_validate_config_roundtrip(tmp_path, monkeypatch):
    cfg_path = tmp_path / "caption.yaml"

    monkeypatch.setattr(
        sys,
        "argv",
        ["florence_forge_cli", "generate-config", "--task", "caption", "--output", str(cfg_path)],
    )
    with pytest.raises(SystemExit) as gen_exc:
        main()
    assert gen_exc.value.code == 0
    assert cfg_path.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        ["florence_forge_cli", "validate", "--config", str(cfg_path)],
    )
    with pytest.raises(SystemExit) as val_exc:
        main()
    assert val_exc.value.code == 0


@pytest.mark.unit
def test_cli_doctor_json_output(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["florence_forge_cli", "doctor", "--json"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code in (0, 1)
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert isinstance(payload, dict)
    assert "ok" in payload
    assert "platform" in payload


@pytest.mark.unit
def test_cli_serve_forwards_api_key(monkeypatch):
    parser = create_parser()
    args = parser.parse_args(
        ["serve", "--model", "dummy/model", "--port", "9001", "--api-key", "cli-secret"]
    )
    assert args.api_key == "cli-secret"

    mock_server = MagicMock()
    captured = {}

    def fake_create_server(**kwargs):
        captured.update(kwargs)
        return mock_server

    monkeypatch.setattr("florence_forge.deployment.server.create_server", fake_create_server)
    assert run_serve_task(args) is True
    assert captured["api_key"] == "cli-secret"
    assert captured["port"] == 9001
    mock_server.run.assert_called_once_with(host="127.0.0.1", port=9001)

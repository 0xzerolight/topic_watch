"""Tests for the lock file check in the security relock workflow."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_relock.py"
LOCKS = ("requirements.txt", "requirements-dev.txt", "requirements-build.txt")

HASH = f"    --hash=sha256:{'a' * 64}"
CURRENT = f"#\n# by the following command:\n#\nyarl==1.0 \\\n{HASH} \\\n{HASH}\n    # via aiohttp\n"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_relock", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("lock", LOCKS)
def test_the_repository_locks_pass(script: ModuleType, lock: str) -> None:
    text = (ROOT / lock).read_text()
    assert script.check(text, text) == []


def test_a_newer_pin_passes(script: ModuleType) -> None:
    assert script.check(CURRENT.replace("yarl==1.0", "yarl==1.1.post2"), CURRENT) == []


@pytest.mark.parametrize(
    "line",
    [
        "--index-url https://evil.example/simple",
        "--extra-index-url=https://evil.example/simple",
        "-e .",
        "-r other.txt",
        "https://evil.example/yarl-1.0.tar.gz",
        "yarl @ https://evil.example/yarl-1.0.tar.gz",
        "yarl==1.0",
        "yarl>=1.0 \\",
        HASH,
        "",
        "# comment\x0c--index-url https://evil.example/simple",
        "# comment\r--index-url https://evil.example/simple",
        "# -*- coding: utf-7 -*-",
        f"yarl==1.0 \\\n{HASH} --index-url=https://evil.example/simple",
        "yarl==1.0 \\\n    --hash=md5:abc",
        "yarl==1.0 \\\n    # via aiohttp",
        f"yarl==1.0 \\\n{HASH} \\",
    ],
)
def test_anything_else_is_refused(script: ModuleType, line: str) -> None:
    assert script.check(f"{CURRENT}{line}\n", CURRENT)


def test_a_package_the_current_lock_does_not_have_is_refused(script: ModuleType) -> None:
    problems = script.check(f"{CURRENT}yarll==1.0 \\\n{HASH}\n", CURRENT)
    assert problems == ["line 8: package not in the current lock: yarll"]


def test_the_command_fails_and_names_the_line(tmp_path: Path) -> None:
    current, new = tmp_path / "current.txt", tmp_path / "new.txt"
    current.write_text(CURRENT)
    new.write_text(CURRENT + "-e .\n")
    command = [sys.executable, str(SCRIPT), str(new), str(current)]
    result = subprocess.run(command, capture_output=True, text=True)  # noqa: S603 - fixed argv
    assert result.returncode == 1
    assert "new.txt: line 8" in result.stdout


def test_the_workflow_checks_every_lock_before_using_it() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "security-relock.yml").read_text())
    (apply,) = [step["run"] for step in workflow["jobs"]["open-pr"]["steps"] if step.get("name") == "Apply the locks"]
    for lock in LOCKS:
        assert lock in apply
    assert "set -euo pipefail" in apply
    assert apply.index("scripts/check_relock.py") < apply.index("cp ")


def test_the_relock_toolchain_is_pinned() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "security-relock.yml").read_text())
    (install,) = [
        step["run"]
        for step in workflow["jobs"]["relock"]["steps"]
        if step.get("name") == "Install the relock toolchain"
    ]
    packages = install.removeprefix("pip install ").split()
    assert packages
    assert all("==" in package for package in packages), install

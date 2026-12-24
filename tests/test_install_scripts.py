"""Behavioural tests for the install and update scripts.

The real ``scripts/*.sh`` and ``scripts/*.ps1`` run against fake ``docker``, ``curl``,
``systemctl`` and ``loginctl`` executables placed first on ``PATH``, with ``HOME``
and the install directory inside ``tmp_path``. Nothing here reaches a real Docker
daemon, systemd or the network. ``test_install_hygiene.py`` holds the static
checks; this file holds what the scripts actually do.
"""

import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = _ROOT / "scripts"
_REPO = "ghcr.io/0xzerolight/topic_watch"
_OLD = f"{_REPO}@sha256:old"
_NEW = f"{_REPO}@sha256:new"
_PWSH = shutil.which("pwsh")

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fakes are POSIX executables")
needs_pwsh = pytest.mark.skipif(_PWSH is None, reason="PowerShell is not installed")

# One program behind every faked command name. It keeps a tiny model of the host in
# $FAKE_STATE: which tags were pulled, which image the container runs, whether the
# systemd unit is active. The registry's `latest` is always sha256:new. Starting a
# "migrating" image backs the database up and rewrites it, exactly the sequence
# app.database performs, and the old image refuses the rewritten database.
_FAKE = r'''#!@PYTHON@ -I
import os, re, shutil, sys
from pathlib import Path

REPO = "ghcr.io/0xzerolight/topic_watch"
state = Path(os.environ["FAKE_STATE"])
name, args = Path(sys.argv[0]).name, sys.argv[1:]
line = " ".join(args)
override = os.environ.get("TOPIC_WATCH_IMAGE")
with (state / "calls.log").open("a") as log:
    log.write(f"{name} {line}" + (f" [TOPIC_WATCH_IMAGE={override}]" if override else "") + "\n")


def flag(key):
    return os.environ.get(key, "")


def setting(key, default=""):
    """Compose's interpolation order: the process environment, then .env."""
    if os.environ.get(key):
        return os.environ[key]
    env_file = Path(".env")
    for row in env_file.read_text().splitlines() if env_file.exists() else []:
        if row.startswith(key + "="):
            value = row.split("=", 1)[1].strip()
            quoted = re.match(r"""(["'])(.*?)\1""", value)
            return (quoted.group(2) if quoted else re.sub(r"(^|\s+)#.*", "", value)) or default
    return default


def compose_image():
    row = re.search(r"^\s*image:\s*(\S+)", Path("docker-compose.yml").read_text(), re.M).group(1)
    return setting("TOPIC_WATCH_IMAGE", REPO + ":latest") if row.startswith("${TOPIC_WATCH_IMAGE") else row


def tag_file(ref):
    return state / ("tag-" + ref.rsplit(":", 1)[1])


def start_container():
    if flag("FAKE_UP_FAILS") and not (state / "up_failed").exists():
        (state / "up_failed").touch()
        sys.exit("Error response from daemon: port is already allocated")
    image = compose_image()
    if "@" not in image:
        if not tag_file(image).exists():
            tag_file(image).write_text(REPO + "@sha256:new")
        image = tag_file(image).read_text()
    if (state / "pending_down").exists():
        (state / "pending_down").unlink()
        return
    (state / "running").write_text(image)
    (state / "port").write_text(setting("TOPIC_WATCH_PORT", "8000"))
    database = Path("data/topic_watch.db")
    if image.endswith(":new") and flag("FAKE_MIGRATES") and database.exists():
        backups = Path("data/backups")
        backups.mkdir(exist_ok=True)
        steps = flag("FAKE_MIGRATES").split(",")
        for step in steps:
            shutil.copy(database, backups / f"topic_watch.{step}.db")
            database.write_text("migrated " + step)
        Path("data/topic_watch.db-wal").write_text("wal of the new schema")
        Path("data/topic_watch.db-shm").write_text("shm of the new schema")
    record_health()


def stop_container():
    (state / "running").unlink(missing_ok=True)
    (state / "health").unlink(missing_ok=True)


def record_health():
    """Write the URL that answers /health, for the shell `curl`; absent means unhealthy."""
    (state / "health").unlink(missing_ok=True)
    image = (state / "running").read_text().rsplit(":", 1)[1]
    database = Path("data/topic_watch.db")
    refuses_schema = image == "old" and database.exists() and database.read_text().startswith("migrated")
    if image not in flag("FAKE_UNHEALTHY").split(",") and not refuses_schema:
        port = (state / "port").read_text()
        address = setting("TOPIC_WATCH_BIND_ADDR", "127.0.0.1")
        host = "localhost" if address in ("127.0.0.1", "0.0.0.0") else address
        (state / "health").write_text(f"http://{host}:{port}/health\n")


if name == "docker":
    if line == "compose version":
        print("Docker Compose version v5.0.0")
    elif line == "info":
        if flag("FAKE_DOCKER_INFO"):
            print(flag("FAKE_DOCKER_INFO"), file=sys.stderr)
            sys.exit(1)
        print("Server Version: 29.0.0")
    elif line == "compose pull":
        if flag("FAKE_PULL_FAILS"):
            sys.exit("Error response from daemon: manifest unknown")
        image = compose_image()
        if "@" not in image:
            digest = "new" if image.endswith(":latest") else image.rsplit(":", 1)[1]
            tag_file(image).write_text(f"{REPO}@sha256:{digest}")
    elif line == "compose up -d":
        start_container()
    elif line == "compose stop":
        if (state / "unit").exists():
            # The attached `compose up` under systemd exits, and the unit's
            # ExecStop then takes down whatever is started next.
            (state / "pending_down").touch()
        stop_container()
    elif args[:2] == ["compose", "logs"]:
        if (state / "running").exists():
            print("logs of " + (state / "running").read_text())
    elif line == "compose ps -aq topic-watch":
        if (state / "running").exists():
            print("c0ffee")
    elif args[:2] == ["compose", "exec"]:
        # As the real one does, -T or not: forward stdin, i.e. swallow it.
        sys.stdin.read()
        if not (state / "running").exists():
            sys.exit(1)
        print("version-of-" + (state / "running").read_text().rsplit(":", 1)[1])
    elif args[0] == "port":
        if not (state / "running").exists():
            sys.exit("Error response from daemon: No such container: topic-watch")
        print("127.0.0.1:" + (state / "port").read_text())
    elif args[0] in ("inspect", "image"):
        template, ref = args[-2:]
        if template == "{{.Image}}" and ref == "c0ffee":
            print("id-of-" + (state / "running").read_text())
        elif template == "{{index .RepoDigests 0}}" and ref.startswith("id-of-"):
            print(ref.removeprefix("id-of-"))
        elif template == "{{index .RepoDigests 0}}" and tag_file(ref).exists() and not flag("FAKE_NO_DIGEST"):
            print(tag_file(ref).read_text())
        else:
            sys.exit(f"Error: No such object: {ref}")
    else:
        sys.exit(f"fake docker does not implement: {line}")
elif name == "systemctl":
    unit = state / "unit"
    if flag("FAKE_NO_USER_SYSTEMD"):
        sys.exit("Failed to connect to bus: No medium found")
    if "is-active" in args:
        sys.exit(0 if unit.exists() else 3)
    elif "show" in args:
        print(unit.read_text() if unit.exists() else "")
    elif "stop" in args:
        unit.unlink()
        stop_container()
    elif "start" in args:
        unit.write_text(os.getcwd())
        start_container()
'''

# `curl` stays in shell builtins: a health loop calls it 120 times. Downloads come from
# this checkout.
_FAKE_CURL = r"""#!/bin/sh
echo "curl $*" >> "$FAKE_STATE/calls.log"
for arg in "$@"; do
    case "$arg" in http*) url="$arg" ;; esac
    [ "$previous" = "-o" ] && target="$arg"
    previous="$arg"
done
case "$url" in
    */health)
        [ -f "$FAKE_STATE/health" ] || exit 22
        read -r answering < "$FAKE_STATE/health"
        [ "$answering" = "$url" ] || exit 22
        ;;
    *) cat "$FAKE_REPO/${url##*/}" > "$target" ;;
esac
"""

# PowerShell reaches the network through cmdlets, so those are shadowed by functions
# with the same behaviour as the fake `curl`.
_PWSH_PRELUDE = """
function global:Invoke-WebRequest {
    param($Uri, $OutFile, [switch]$UseBasicParsing, $TimeoutSec, $ErrorAction)
    if ($OutFile) { & curl -fsSL $Uri -o $OutFile; return }
    $health = Join-Path $env:FAKE_STATE "health"
    if (-not (Test-Path $health) -or (Get-Content $health) -ne $Uri) { throw "request failed: $Uri" }
    return [pscustomobject]@{ StatusCode = 200 }
}
function global:Start-Sleep { param($Seconds) }
function global:Start-Process { param($FilePath) }
"""


class Sandbox:
    """A temporary host: fake commands, a HOME and an install directory."""

    def __init__(self, tmp_path: Path) -> None:
        self.home = tmp_path / "home"
        self.install = self.home / "topic-watch"
        self.state = tmp_path / "state"
        self.bin = tmp_path / "bin"
        for directory in (self.home, self.state, self.bin):
            directory.mkdir()
        for command in ("docker", "systemctl", "loginctl", "xdg-open"):
            fake = self.bin / command
            fake.write_text(_FAKE.replace("@PYTHON@", sys.executable))
            fake.chmod(0o755)
        # The health loops wait up to two minutes of real time.
        for command, script in (("curl", _FAKE_CURL), ("sleep", "#!/bin/sh\nexit 0\n")):
            (self.bin / command).write_text(script)
            (self.bin / command).chmod(0o755)

    @property
    def env_file(self) -> Path:
        return self.install / ".env"

    @property
    def database(self) -> Path:
        return self.install / "data" / "topic_watch.db"

    @property
    def calls(self) -> list[str]:
        log = self.state / "calls.log"
        return log.read_text().splitlines() if log.exists() else []

    @property
    def running(self) -> str:
        container = self.state / "running"
        return container.read_text() if container.exists() else ""

    def dotenv(self) -> dict[str, str]:
        return dict(line.split("=", 1) for line in self.env_file.read_text().splitlines() if "=" in line)

    def environment(self, **extra: str) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.home),
            "USER": "tester",
            "FAKE_STATE": str(self.state),
            "FAKE_REPO": str(_ROOT),
            **extra,
        }

    def sh(self, script: str, **extra: str) -> subprocess.CompletedProcess[str]:
        """Run a script the documented way, `curl ... | bash`: the script is stdin."""
        return self._run(["bash"], self.environment(**extra), stdin=(_SCRIPTS / script).read_text())

    def pwsh(self, script: str, **extra: str) -> subprocess.CompletedProcess[str]:
        return self.pwsh_command(f"& '{_SCRIPTS / script}'", **extra)

    def pwsh_command(self, command: str, **extra: str) -> subprocess.CompletedProcess[str]:
        assert _PWSH is not None
        environment = self.environment(
            TOPIC_WATCH_DIR=str(self.install),
            APPDATA=str(self.home / "AppData"),
            LOCALAPPDATA=str(self.home / "LocalAppData"),
            POWERSHELL_TELEMETRY_OPTOUT="1",
            NO_COLOR="1",
            **extra,
        )
        return self._run([_PWSH, "-NoProfile", "-NonInteractive", "-Command", _PWSH_PRELUDE + command], environment)

    def lan_only(self) -> None:
        """Publish the seeded install on one LAN address, where localhost never answers."""
        env = self.env_file.read_text()
        self.env_file.write_text(env.replace("=0.0.0.0\n", "=192.168.1.20   # the LAN interface\n"))

    def release_with_a_hardcoded_image(self) -> str:
        """A download source whose compose file names its image, as before 1.5.0."""
        source = self.home.parent / "old-release"
        source.mkdir()
        (source / "docker-compose.prod.yml").write_text(_legacy_compose())
        (source / "docker-compose.override.example.yml").touch()
        return str(source)

    def _run(
        self, command: list[str], environment: dict[str, str], stdin: str = ""
    ) -> subprocess.CompletedProcess[str]:
        # A new session has no controlling terminal, so /dev/tty cannot be opened
        # and the scripts take their unattended path instead of prompting.
        return subprocess.run(  # noqa: S603 - fixed argv, sandboxed environment
            command,
            env=environment,
            cwd=self.home,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=300,
            start_new_session=True,
        )

    def seed_install(self, *, compose: str | None = None, image_in_env: str | None = _OLD) -> None:
        """An existing install running the old image with data and one old backup."""
        backups = self.install / "data" / "backups"
        backups.mkdir(parents=True)
        (backups / "topic_watch.20260101T000000Z.db").write_text("ancient")
        self.database.write_text("user data")
        (self.install / "docker-compose.yml").write_text(compose or (_ROOT / "docker-compose.prod.yml").read_text())
        pin = f"TOPIC_WATCH_IMAGE={image_in_env}\n" if image_in_env else ""
        self.env_file.write_text(f"TZ=Europe/Berlin\nTOPIC_WATCH_PORT=8123\nTOPIC_WATCH_BIND_ADDR=0.0.0.0\n{pin}")
        (self.state / "running").write_text(_OLD)
        (self.state / "port").write_text("8123")
        (self.state / "tag-latest").write_text(_OLD)


@pytest.fixture
def host(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


@pytest.fixture
def busy_port() -> Iterator[int]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        yield listener.getsockname()[1]


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def _legacy_compose() -> str:
    """The production compose file as shipped before 1.5.0, plus a user's own edit."""
    current = (_ROOT / "docker-compose.prod.yml").read_text()
    legacy = current.replace("${TOPIC_WATCH_IMAGE:-ghcr.io/0xzerolight/topic_watch:latest}", f"{_REPO}:latest")
    assert legacy != current
    return legacy + "    # my own note\n"


# --- install.sh ---


def test_install_fresh(host: Sandbox) -> None:
    result = host.sh("install.sh", TOPIC_WATCH_PORT="8099")
    assert result.returncode == 0, _output(result)
    assert "Topic Watch is running!" in result.stdout
    env = host.dotenv()
    assert env["TOPIC_WATCH_PORT"] == "8099"
    assert env["TOPIC_WATCH_BIND_ADDR"] == "127.0.0.1"
    assert env["TOPIC_WATCH_IMAGE"] == _NEW
    assert host.env_file.stat().st_mode & 0o777 == 0o600
    assert host.running == _NEW
    assert (host.install / "docker-compose.override.example.yml").exists()
    # Autostart is opt-in for an unattended run.
    assert not (host.home / ".config" / "systemd").exists()


def test_install_rerun_upgrades_and_keeps_port_and_bind(host: Sandbox) -> None:
    """O-B2, O-B3: a re-run moves the digest pin forward and keeps the answers."""
    host.seed_install()
    result = host.sh("install.sh")
    assert result.returncode == 0, _output(result)
    env = host.dotenv()
    assert env["TOPIC_WATCH_PORT"] == "8123"
    assert env["TOPIC_WATCH_BIND_ADDR"] == "0.0.0.0"  # noqa: S104 - the saved answer
    assert env["TZ"] == "Europe/Berlin"
    assert env["TOPIC_WATCH_IMAGE"] == _NEW
    assert host.running == _NEW
    assert host.database.read_text() == "user data"


def test_install_rerun_reads_a_quoted_port(host: Sandbox) -> None:
    host.seed_install()
    host.env_file.write_text('TOPIC_WATCH_PORT="8123"\n')
    result = host.sh("install.sh")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_PORT"] == "8123"


def test_install_environment_overrides_the_saved_answers(host: Sandbox) -> None:
    host.seed_install()
    result = host.sh("install.sh", TOPIC_WATCH_PORT="8124", TOPIC_WATCH_BIND_ADDR="127.0.0.1")
    assert result.returncode == 0, _output(result)
    env = host.dotenv()
    assert (env["TOPIC_WATCH_PORT"], env["TOPIC_WATCH_BIND_ADDR"]) == ("8124", "127.0.0.1")


def test_install_port_warning_ignores_our_own_container(host: Sandbox, busy_port: int) -> None:
    """O-B3: on a re-run the busy port is Topic Watch itself."""
    host.seed_install()
    host.env_file.write_text(f"TOPIC_WATCH_PORT={busy_port}\n")
    (host.state / "port").write_text(str(busy_port))
    result = host.sh("install.sh")
    assert result.returncode == 0, _output(result)
    assert "already in use" not in _output(result)


def test_install_port_warning_still_fires_for_another_program(host: Sandbox, busy_port: int) -> None:
    host.seed_install()
    host.env_file.write_text(f"TOPIC_WATCH_PORT={busy_port}\n")
    result = host.sh("install.sh")
    assert f"Port {busy_port} is already in use" in _output(result)


def test_install_one_line_env_file(host: Sandbox) -> None:
    """O-B11: `grep -v` exits 1 when it prints nothing, which `set -e` made fatal."""
    host.install.mkdir()
    host.env_file.write_text("PUID=4242\n")
    result = host.sh("install.sh")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["PUID"] != "4242"


@pytest.mark.parametrize(
    ("docker_error", "expected"),
    [
        ("Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is it running?", "not running"),
        ("permission denied while trying to connect to the docker API at unix:///var/run/docker.sock", "usermod"),
    ],
)
def test_install_names_the_docker_problem(host: Sandbox, docker_error: str, expected: str) -> None:
    """O-B6: neither failure is a registry problem, and neither may leave files."""
    result = host.sh("install.sh", FAKE_DOCKER_INFO=docker_error)
    assert result.returncode == 1
    assert expected in _output(result)
    assert "ghcr.io" not in _output(result)
    assert not host.install.exists()


def test_install_release_ref_selects_that_release_image(host: Sandbox) -> None:
    """O-B6: git tags carry a `v`, image tags do not."""
    result = host.sh("install.sh", TOPIC_WATCH_REF="v1.9.2")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == f"{_REPO}@sha256:1.9.2"
    assert any("/v1.9.2/docker-compose.prod.yml" in call for call in host.calls)


def test_install_commit_ref_pulls_latest(host: Sandbox) -> None:
    result = host.sh("install.sh", TOPIC_WATCH_REF="044c3a8")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == _NEW


def test_install_rerun_upgrades_even_without_a_digest(host: Sandbox) -> None:
    """An unresolvable digest must not start the old pin the pull just superseded."""
    host.seed_install()
    result = host.sh("install.sh", FAKE_NO_DIGEST="1")
    assert result.returncode == 0, _output(result)
    assert host.running == _NEW


def test_install_failed_pull_exits_nonzero(host: Sandbox) -> None:
    result = host.sh("install.sh", FAKE_PULL_FAILS="1")
    assert result.returncode == 1
    assert "Could not pull" in _output(result)
    assert "running!" not in _output(result)


def test_install_unhealthy_exits_nonzero(host: Sandbox) -> None:
    result = host.sh("install.sh", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert "running!" not in _output(result)


def test_install_autostart(host: Sandbox) -> None:
    result = host.sh("install.sh", TOPIC_WATCH_AUTOSTART="yes")
    assert result.returncode == 0, _output(result)
    unit = (host.home / ".config" / "systemd" / "user" / "topic-watch.service").read_text()
    assert f"WorkingDirectory={host.install}" in unit
    assert "systemctl --user enable topic-watch" in host.calls


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="autostart is Linux only")
def test_install_autostart_without_a_user_systemd(host: Sandbox) -> None:
    """O-B7: WSL, containers and `su` shells have systemctl but no user bus. The app
    is already up at that point, so a missing bus must not fail the install."""
    result = host.sh("install.sh", TOPIC_WATCH_AUTOSTART="yes", FAKE_NO_USER_SYSTEMD="1")
    assert result.returncode == 0, _output(result)
    assert "autostart" in _output(result)
    assert "Systemd service installed" not in _output(result)
    assert "Topic Watch is running!" in result.stdout


def test_install_waits_on_the_bind_address(host: Sandbox) -> None:
    """O2: a port published on one LAN address does not answer on localhost."""
    host.seed_install()
    host.lan_only()
    result = host.sh("install.sh")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_BIND_ADDR"] == "192.168.1.20"
    probes = [call for call in host.calls if call.endswith("/health")]
    assert probes
    assert all("--noproxy *" in call for call in probes)


@pytest.mark.parametrize("value", ["8123 # mine", "8123\t#mine", '"8123" # mine', "'8123'", " 8123 "])
@pytest.mark.parametrize("script", ["install.sh", "update.sh"])
def test_env_values_are_read_as_compose_reads_them(host: Sandbox, script: str, value: str) -> None:
    """O2: Compose drops quotes, surrounding space and an inline comment."""
    host.seed_install()
    host.env_file.write_text(f"TOPIC_WATCH_PORT={value}\nTOPIC_WATCH_BIND_ADDR= # default\n")
    result = host.sh(script)
    assert result.returncode == 0, _output(result)
    assert any(call.endswith("http://localhost:8123/health") for call in host.calls)


@pytest.mark.parametrize("script", ["install.sh", "update.sh"])
def test_env_file_without_a_final_newline(host: Sandbox, script: str) -> None:
    """O3: an appended setting must not join the last line."""
    host.seed_install()
    host.env_file.write_text("TOPIC_WATCH_PORT=8123\nTZ=Europe/Berlin")
    result = host.sh(script)
    assert result.returncode == 0, _output(result)
    env = host.dotenv()
    assert env["TZ"] == "Europe/Berlin"
    assert env["TOPIC_WATCH_IMAGE"] == _NEW


def test_install_refuses_a_release_that_cannot_be_pinned(host: Sandbox) -> None:
    """O4: a compose file that hardcodes `latest` would ignore the requested release."""
    host.seed_install()
    compose = (host.install / "docker-compose.yml").read_text()
    result = host.sh("install.sh", TOPIC_WATCH_REF="v1.4.0", FAKE_REPO=host.release_with_a_hardcoded_image())
    assert result.returncode == 1
    assert "v1.4.0" in _output(result)
    assert "running!" not in _output(result)
    # The install that was there is untouched.
    assert host.running == _OLD
    assert (host.install / "docker-compose.yml").read_text() == compose
    assert not list(host.install.glob("docker-compose.yml.*"))


def test_install_of_a_commit_with_a_hardcoded_image_still_works(host: Sandbox) -> None:
    result = host.sh("install.sh", TOPIC_WATCH_REF="044c3a8", FAKE_REPO=host.release_with_a_hardcoded_image())
    assert result.returncode == 0, _output(result)
    assert host.running == _NEW


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="autostart is Linux only")
@pytest.mark.parametrize("directory", ["topic-watch", "./topic-watch", "../home/topic-watch"])
def test_install_into_a_relative_directory(host: Sandbox, directory: str) -> None:
    """O8: the script changes directory, and systemd needs a plain absolute path."""
    result = host.sh("install.sh", TOPIC_WATCH_DIR=directory, TOPIC_WATCH_AUTOSTART="yes")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == _NEW
    unit = (host.home / ".config" / "systemd" / "user" / "topic-watch.service").read_text()
    assert f"WorkingDirectory={host.install}\n" in unit


# --- update.sh ---


def test_update(host: Sandbox) -> None:
    """Piped into bash, the script itself is stdin: `docker compose exec` reading it
    used to end the run after the version line, with exit code 0 and no update."""
    host.seed_install()
    result = host.sh("update.sh", FAKE_MIGRATES="20260601T000000Z")
    assert result.returncode == 0, _output(result)
    assert "version-of-old → version-of-new" in result.stdout
    assert host.running == _NEW
    env = host.dotenv()
    assert env["TOPIC_WATCH_IMAGE"] == _NEW
    assert env["TOPIC_WATCH_PORT"] == "8123"
    assert host.database.read_text() == "migrated 20260601T000000Z"


def test_update_without_an_install(host: Sandbox) -> None:
    result = host.sh("update.sh")
    assert result.returncode == 1
    assert "not found" in _output(result)


def test_failed_update_restores_the_image_and_this_updates_backup(host: Sandbox) -> None:
    """O-B4: the old image refuses a database the new one already migrated."""
    host.seed_install()
    # Two migrations with a backup each: only the first predates the update.
    result = host.sh("update.sh", FAKE_MIGRATES="20260601T000000Z,20260601T000001Z", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == _OLD
    assert host.database.read_text() == "user data"
    assert not (host.install / "data" / "topic_watch.db-wal").exists()
    assert not (host.install / "data" / "topic_watch.db-shm").exists()
    assert "previous version is running again" in _output(result)
    # What the update wrote is set aside, not destroyed.
    assert (host.install / "data" / "topic_watch.db.failed-update").read_text() == "migrated 20260601T000001Z"


def test_failed_update_without_a_migration_leaves_the_database_alone(host: Sandbox) -> None:
    """O-B4: an older backup is not this update's, so restoring it would lose data."""
    host.seed_install()
    result = host.sh("update.sh", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.database.read_text() == "user data"
    assert not (host.install / "data" / "topic_watch.db.failed-update").exists()


def test_failed_update_that_cannot_restore_says_so(host: Sandbox) -> None:
    host.seed_install()
    result = host.sh("update.sh", FAKE_MIGRATES="20260601T000000Z", FAKE_UNHEALTHY="new,old")
    assert result.returncode == 1
    assert "previous version is running again" not in _output(result)
    assert "docker compose logs" in _output(result)


def test_update_rolls_back_when_the_container_cannot_start(host: Sandbox) -> None:
    host.seed_install()
    result = host.sh("update.sh", FAKE_UP_FAILS="1")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == _OLD


def test_rollback_under_systemd_goes_through_the_unit(host: Sandbox) -> None:
    """Stopping the container under an attached `compose up` makes the unit run
    `compose down`, which would remove the container the rollback just started."""
    host.seed_install()
    (host.state / "unit").write_text(str(host.install))
    result = host.sh("update.sh", FAKE_MIGRATES="20260601T000000Z", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert (host.state / "unit").exists()
    assert host.database.read_text() == "user data"


def test_rollback_leaves_another_installs_unit_alone(host: Sandbox) -> None:
    host.seed_install()
    (host.state / "unit").write_text("/somewhere/else")
    host.sh("update.sh", FAKE_UNHEALTHY="new")
    assert "systemctl --user stop topic-watch" not in host.calls


def test_update_rewrites_a_hardcoded_image_line_in_place(host: Sandbox) -> None:
    """O-B5: with a hardcoded image the digest in .env is ignored."""
    host.seed_install(compose=_legacy_compose(), image_in_env=None)
    result = host.sh("update.sh")
    assert result.returncode == 0, _output(result)
    updated = (host.install / "docker-compose.yml").read_text()
    assert updated == (_ROOT / "docker-compose.prod.yml").read_text() + "    # my own note\n"
    assert not any("docker-compose" in call for call in host.calls if call.startswith("curl"))


def test_failed_update_of_a_hardcoded_compose_file_rolls_back(host: Sandbox) -> None:
    """O-B5: .env never recorded a digest, so the one to return to is the running one."""
    host.seed_install(compose=_legacy_compose(), image_in_env=None)
    result = host.sh("update.sh", FAKE_MIGRATES="20260601T000000Z", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.database.read_text() == "user data"


def test_update_leaves_a_hand_pinned_image_line_alone(host: Sandbox) -> None:
    pinned = _legacy_compose().replace(f"{_REPO}:latest", f"{_REPO}:1.5.0")
    host.seed_install(compose=pinned)
    (host.state / "tag-1.5.0").write_text(_OLD)
    result = host.sh("update.sh")
    assert result.returncode == 0, _output(result)
    assert (host.install / "docker-compose.yml").read_text() == pinned
    # O6: nothing was updated, so say which line holds it back and what to write there.
    output = _output(result)
    assert "Updated:" not in output
    assert f"image: {_REPO}:1.5.0" in output
    assert f"image: ${{TOPIC_WATCH_IMAGE:-{_REPO}:latest}}" in output


def test_update_failed_pull_changes_nothing(host: Sandbox) -> None:
    host.seed_install(compose=_legacy_compose())
    before = host.env_file.read_text()
    result = host.sh("update.sh", FAKE_PULL_FAILS="1")
    assert result.returncode != 0
    assert host.running == _OLD
    assert host.env_file.read_text() == before
    assert (host.install / "docker-compose.yml").read_text() == _legacy_compose()


def test_update_one_line_env_file(host: Sandbox) -> None:
    """O-B11, on the updater's copy of the helper."""
    host.seed_install()
    host.env_file.write_text(f"TOPIC_WATCH_IMAGE={_OLD}\n")
    result = host.sh("update.sh")
    assert result.returncode == 0, _output(result)
    assert host.env_file.read_text() == f"TOPIC_WATCH_IMAGE={_NEW}\n"


def test_update_waits_on_the_bind_address(host: Sandbox) -> None:
    """O2: probing localhost made every update of a LAN-bound install roll back."""
    host.seed_install()
    host.lan_only()
    result = host.sh("update.sh")
    assert result.returncode == 0, _output(result)
    assert host.running == _NEW
    probes = [call for call in host.calls if call.endswith("/health")]
    assert probes
    assert all("--noproxy *" in call for call in probes)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_rollback_reports_an_unreadable_backup_directory(host: Sandbox) -> None:
    """O5: a backup that cannot be seen is not a backup that does not exist."""
    host.seed_install()
    backups = host.install / "data" / "backups"
    backups.chmod(0)
    try:
        result = host.sh("update.sh", FAKE_UNHEALTHY="new,old")
    finally:
        backups.chmod(0o700)
    assert result.returncode == 1
    assert "Cannot read" in _output(result)
    assert "could not be restored automatically" in _output(result)


def test_rollback_does_not_write_through_a_symlink(host: Sandbox) -> None:
    """H1: `cp` onto an existing symlink overwrites whatever it points at."""
    host.seed_install()
    victim = host.home / "victim"
    victim.write_text("precious")
    (host.install / "data" / "topic_watch.db.restore").symlink_to(victim)
    result = host.sh("update.sh", FAKE_MIGRATES="20260601T000000Z", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert victim.read_text() == "precious"
    assert not host.database.is_symlink()
    assert host.database.read_text() == "user data"


def test_failed_update_shows_the_logs_before_rolling_back(host: Sandbox) -> None:
    """O7: the rollback replaces the container, and its logs go with it."""
    host.seed_install()
    result = host.sh("update.sh", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert f"logs of {_NEW}" in _output(result)
    assert host.calls.index("docker compose logs --tail 50") < host.calls.index("docker compose stop")


@pytest.mark.parametrize("directory", ["topic-watch", "../home/topic-watch"])
def test_update_of_a_relative_directory(host: Sandbox, directory: str) -> None:
    """O8: .env is written after a `cd`, and the unit names the absolute path."""
    host.seed_install()
    (host.state / "unit").write_text(str(host.install))
    result = host.sh("update.sh", TOPIC_WATCH_DIR=directory, FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == _OLD
    assert "systemctl --user stop topic-watch" in host.calls


# --- install.ps1 ---


@needs_pwsh
def test_ps1_install_fresh(host: Sandbox) -> None:
    result = host.pwsh("install.ps1", TOPIC_WATCH_PORT="8099")
    assert result.returncode == 0, _output(result)
    env = host.dotenv()
    assert (env["TOPIC_WATCH_PORT"], env["TOPIC_WATCH_BIND_ADDR"]) == ("8099", "127.0.0.1")
    assert env["TOPIC_WATCH_IMAGE"] == _NEW
    assert host.running == _NEW


@needs_pwsh
def test_ps1_install_rerun_upgrades_and_keeps_port_and_bind(host: Sandbox) -> None:
    host.seed_install()
    result = host.pwsh("install.ps1")
    assert result.returncode == 0, _output(result)
    env = host.dotenv()
    assert (env["TOPIC_WATCH_PORT"], env["TOPIC_WATCH_BIND_ADDR"]) == ("8123", "0.0.0.0")  # noqa: S104
    assert env["TZ"] == "Europe/Berlin"
    assert env["TOPIC_WATCH_IMAGE"] == _NEW
    assert host.running == _NEW


@needs_pwsh
def test_ps1_install_release_ref_selects_that_release_image(host: Sandbox) -> None:
    result = host.pwsh("install.ps1", TOPIC_WATCH_REF="v1.9.2")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == f"{_REPO}@sha256:1.9.2"


@needs_pwsh
@pytest.mark.parametrize(
    ("docker_error", "expected"),
    [
        ("error during connect: open //./pipe/dockerDesktopLinuxEngine: file not found", "not running"),
        ("permission denied while trying to connect to the docker API", "docker-users"),
    ],
)
def test_ps1_install_names_the_docker_problem(host: Sandbox, docker_error: str, expected: str) -> None:
    result = host.pwsh("install.ps1", FAKE_DOCKER_INFO=docker_error)
    assert result.returncode == 1
    assert expected in _output(result)
    assert not host.install.exists()


@needs_pwsh
@pytest.mark.parametrize("failure", [{"FAKE_DOCKER_INFO": "daemon down"}, {"FAKE_UNHEALTHY": "new"}])
def test_ps1_install_failure_keeps_the_users_window_open(host: Sandbox, failure: dict[str, str]) -> None:
    """O-B8: under `irm | iex` an `exit` ends the user's PowerShell session, and the
    error message with it."""
    script = f"Get-Content -Raw '{_SCRIPTS / 'install.ps1'}' | Invoke-Expression"
    result = host.pwsh_command(f"try {{ {script} }} catch {{ 'FAILED' }}; 'SESSION ALIVE'", **failure)
    assert "FAILED" in result.stdout
    assert "SESSION ALIVE" in result.stdout
    assert "running!" not in result.stdout


@needs_pwsh
def test_ps1_install_waits_on_the_bind_address(host: Sandbox) -> None:
    host.seed_install()
    host.lan_only()
    result = host.pwsh("install.ps1")
    assert result.returncode == 0, _output(result)
    assert host.dotenv()["TOPIC_WATCH_BIND_ADDR"] == "192.168.1.20"


@needs_pwsh
def test_ps1_install_refuses_a_release_that_cannot_be_pinned(host: Sandbox) -> None:
    host.seed_install()
    compose = (host.install / "docker-compose.yml").read_text()
    result = host.pwsh("install.ps1", TOPIC_WATCH_REF="v1.4.0", FAKE_REPO=host.release_with_a_hardcoded_image())
    assert result.returncode == 1
    assert "v1.4.0" in _output(result)
    assert host.running == _OLD
    assert (host.install / "docker-compose.yml").read_text() == compose
    assert not list(host.install.glob("docker-compose.yml.*"))


# --- update.ps1 ---


@needs_pwsh
def test_ps1_update(host: Sandbox) -> None:
    host.seed_install()
    result = host.pwsh("update.ps1", FAKE_MIGRATES="20260601T000000Z")
    assert result.returncode == 0, _output(result)
    assert "version-of-old -> version-of-new" in result.stdout
    assert host.running == _NEW
    env = host.dotenv()
    assert env["TOPIC_WATCH_IMAGE"] == _NEW
    assert env["TZ"] == "Europe/Berlin"


@needs_pwsh
def test_ps1_update_without_an_install(host: Sandbox) -> None:
    result = host.pwsh("update.ps1")
    assert result.returncode == 1
    assert "not found" in _output(result)


@needs_pwsh
def test_ps1_failed_update_restores_the_image_and_this_updates_backup(host: Sandbox) -> None:
    host.seed_install()
    result = host.pwsh("update.ps1", FAKE_MIGRATES="20260601T000000Z,20260601T000001Z", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.dotenv()["TOPIC_WATCH_IMAGE"] == _OLD
    assert host.database.read_text() == "user data"
    assert not (host.install / "data" / "topic_watch.db-wal").exists()
    assert (host.install / "data" / "topic_watch.db.failed-update").read_text() == "migrated 20260601T000001Z"
    assert "previous version is running again" in _output(result)


@needs_pwsh
def test_ps1_failed_update_without_a_migration_leaves_the_database_alone(host: Sandbox) -> None:
    host.seed_install()
    result = host.pwsh("update.ps1", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.database.read_text() == "user data"


@needs_pwsh
def test_ps1_update_rolls_back_when_the_container_cannot_start(host: Sandbox) -> None:
    host.seed_install()
    result = host.pwsh("update.ps1", FAKE_UP_FAILS="1")
    assert result.returncode == 1
    assert host.running == _OLD


@needs_pwsh
def test_ps1_update_rewrites_a_hardcoded_image_line_in_place(host: Sandbox) -> None:
    host.seed_install(compose=_legacy_compose(), image_in_env=None)
    result = host.pwsh("update.ps1", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.running == _OLD
    updated = (host.install / "docker-compose.yml").read_text()
    assert updated == (_ROOT / "docker-compose.prod.yml").read_text() + "    # my own note\n"


@needs_pwsh
def test_ps1_update_failed_pull_changes_nothing(host: Sandbox) -> None:
    host.seed_install()
    before = host.env_file.read_text()
    result = host.pwsh("update.ps1", FAKE_PULL_FAILS="1")
    assert result.returncode == 1
    assert host.running == _OLD
    assert host.env_file.read_text() == before


@needs_pwsh
def test_ps1_update_waits_on_the_bind_address(host: Sandbox) -> None:
    host.seed_install()
    host.lan_only()
    result = host.pwsh("update.ps1")
    assert result.returncode == 0, _output(result)
    assert host.running == _NEW


@needs_pwsh
def test_ps1_update_leaves_a_hand_pinned_image_line_alone(host: Sandbox) -> None:
    pinned = _legacy_compose().replace(f"{_REPO}:latest", f"{_REPO}:1.5.0")
    host.seed_install(compose=pinned)
    (host.state / "tag-1.5.0").write_text(_OLD)
    result = host.pwsh("update.ps1")
    assert result.returncode == 0, _output(result)
    assert (host.install / "docker-compose.yml").read_text() == pinned
    assert "Updated:" not in _output(result)
    assert f"image: {_REPO}:1.5.0" in _output(result)


@needs_pwsh
def test_ps1_failed_update_shows_the_logs_before_rolling_back(host: Sandbox) -> None:
    host.seed_install()
    result = host.pwsh("update.ps1", FAKE_UNHEALTHY="new")
    assert result.returncode == 1
    assert host.calls.index("docker compose logs --tail 50") < host.calls.index("docker compose stop")

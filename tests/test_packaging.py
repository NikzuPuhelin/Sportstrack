"""The install package: the installer script (against stand-ins for Python, ``sportstrack`` and ``systemctl``), the
container files, the wheel - and that the documents and versions agree with the code."""

import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from sportstrack import __version__
from sportstrack.backend.paths import BackendSettings

ROOT = Path(__file__).resolve().parent.parent
INSTALL = ROOT / "packaging" / "install.sh"
UNINSTALL = ROOT / "packaging" / "uninstall.sh"

needs_bash = pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32", reason="needs bash"
)


# ------------------------------------------------------------------------------- running the installer


def run_script(script, *args, home, env=None, timeout=120):
    environment = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "LANG": "C",
        **(env or {}),
    }
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=environment,
        cwd=home,
    )


@pytest.fixture
def home(tmp_path):
    folder = tmp_path / "home"
    folder.mkdir()
    return folder


@needs_bash
def test_the_scripts_are_valid_bash_and_can_be_run():
    for script in (INSTALL, UNINSTALL):
        assert script.read_text().startswith("#!/usr/bin/env bash\n")
        assert os.access(script, os.X_OK), f"{script.name} is not executable"
        assert subprocess.run(["bash", "-n", str(script)]).returncode == 0


@needs_bash
def test_help_lists_every_option_the_script_accepts(home):
    accepted = set(re.findall(r"^\s+(--[a-z][a-z-]*)\)", INSTALL.read_text(), re.M))
    assert {"--system", "--user", "--prefix", "--uninstall", "--dry-run"} <= accepted
    result = run_script(INSTALL, "--help", home=home)
    assert result.returncode == 0
    missing = [option for option in sorted(accepted) if option not in result.stdout]
    assert not missing, f"--help does not mention {missing}"


@needs_bash
def test_the_installer_refuses_what_it_should(home, tmp_path):
    bad = run_script(INSTALL, "--nope", home=home)
    assert bad.returncode == 2 and "unknown option --nope" in bad.stderr and "Usage:" in bad.stderr
    assert "must be a number" in run_script(INSTALL, "--port", "abc", home=home).stderr
    assert "--prefix needs a folder" in run_script(INSTALL, "--prefix", home=home).stderr
    for prefix in ("/", "/usr", str(home)):  # never even in a dry run
        for dry in ([], ["--dry-run"]):
            refused = run_script(
                INSTALL, "--uninstall", "--user", "--prefix", prefix, *dry, home=home
            )
            assert refused.returncode == 1 and "refusing to remove" in refused.stderr, prefix
    not_a_venv = tmp_path / "precious"
    not_a_venv.mkdir()
    (not_a_venv / "file.txt").write_text("mine")
    refused = run_script(INSTALL, "--uninstall", "--user", "--prefix", str(not_a_venv), home=home)
    assert refused.returncode == 1 and "not a Python environment" in refused.stderr
    assert (not_a_venv / "file.txt").exists()


@needs_bash
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may install")
def test_a_system_install_needs_root(home):
    result = run_script(INSTALL, "--system", "--prefix", str(home / "x"), home=home)
    assert result.returncode == 1 and "--system needs root" in result.stderr
    assert not (home / "x").exists()


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="the CPU build of PyTorch is chosen on Linux")
def test_a_dry_run_shows_the_plan_and_changes_nothing(home):
    result = run_script(
        INSTALL, "--dry-run", "--user", "--prefix", str(home / "venv"), "--cpu", home=home,
        env={"SPORTSTRACK_ASSUME_SYSTEMD": "1"},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert "Dry run finished: nothing was changed" in result.stdout
    plan = result.stdout.replace(
        "\\", ""
    )  # (the commands are printed shell-quoted: [models] as \[models\])
    for step in (
        "-m venv " + str(home / "venv"),
        "torch torchvision --index-url https://download.pytorch.org/whl/cpu",
        f"{ROOT}[models]",
        "service install --user",
        "models fetch",
        "doctor",
        "systemctl --user restart sportstrack",
        "health --wait 90",
    ):
        assert step in plan, (step, plan)
    assert list(home.iterdir()) == []  # nothing was made


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="the PyTorch build is chosen on Linux")
def test_a_gpu_install_lets_sportstrack_choose_the_pytorch_build_and_can_add_the_video_models(home):
    result = run_script(
        INSTALL, "--dry-run", "--user", "--prefix", str(home / "venv"), "--gpu", "--video-models", home=home,
        env={"SPORTSTRACK_ASSUME_SYSTEMD": "1"},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    plan = result.stdout.replace("\\", "")
    assert "PyTorch for this machine's GPU" in plan and "sportstrack gpu --torch-index" in plan
    assert (
        f"{ROOT}[models,gpu]" in plan and "whl/cpu" not in plan
    )  # (the build is chosen later, from the GPU: not the CPU one)
    help_text = run_script(INSTALL, "--help", home=home).stdout
    assert "--video-models" in help_text and "kernels for this" in help_text


@needs_bash
def test_a_dry_run_of_a_system_install_shows_where_it_would_go(home):
    result = run_script(
        INSTALL, "--dry-run", "--system", "--listen", "0.0.0.0", "--without-models", home=home,
        env={"SPORTSTRACK_ASSUME_SYSTEMD": "1"},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    # (a machine that already has its own /usr/local/bin/sportstrack gets a warning instead of the link)
    everything = result.stdout + result.stderr
    for expected in (
        "prefix:   /opt/sportstrack",
        "/usr/local/bin/sportstrack",
        "/opt/sportstrack/bin/sportstrack service install --system --listen 0.0.0.0 --no-require-models",
        "systemctl restart sportstrack",
    ):
        assert expected in everything, expected
    assert "torch" not in everything  # (no detection stack)


# ------------------------------------------------------------------------------- the whole flow, with stand-ins

FAKE_PYTHON = """#!/usr/bin/env bash
# stands in for the Python the installer finds: probes run for real; `-m venv` makes a fake environment
case "${1:-}" in
  -c) exec "$REAL_PYTHON" "$@" ;;
  -m)
    shift
    case "${1:-}" in
      venv)
        mkdir -p "$2/bin"
        echo "home = /fake" > "$2/pyvenv.cfg"
        cp "$FAKE_SPORTSTRACK" "$2/bin/sportstrack"
        cp "$0" "$2/bin/python"
        chmod +x "$2/bin/sportstrack" "$2/bin/python"
        echo "venv $2" >> "$CALLS"
        ;;
      pip)
        shift
        echo "pip $*" >> "$CALLS"
        case "$*" in
          *"show opencv-python-headless"*) echo "Version: 5.1.0.95" ;;
          *"show opencv-python"*) [ -n "${FAKE_DOUBLE_OPENCV:-}" ] || exit 1 ;;
        esac
        ;;
    esac
    ;;
esac
"""

FAKE_SPORTSTRACK = """#!/usr/bin/env bash
echo "sportstrack $*" >> "$CALLS"
case "${1:-}" in
  --version) echo "sportstrack 9.9.9" ;;
  service)
    [ -z "${FAKE_SERVICE_FAIL:-}" ] || { echo "no user session" >&2; exit 1; }
    mkdir -p "$HOME/.config/sportstrack"
    [ -f "$HOME/.config/sportstrack/sportstrack.env" ] || echo "SPORTSTRACK_PORT=8765" > "$HOME/.config/sportstrack/sportstrack.env"
    ;;
  models) [ "${2:-}" != path ] || echo "$HOME/models" ;;
  doctor) echo "doctor says hello"; exit "${FAKE_DOCTOR_RC:-0}" ;;
  health) [ -z "${FAKE_HEALTH_FAIL:-}" ] || { echo "no answer" >&2; exit 1; } ;;
  token) echo "http://fake-host:8765/?token=abc" ;;
esac
"""

FAKE_SYSTEMCTL = """#!/usr/bin/env bash
echo "systemctl $*" >> "$CALLS"
"""


@pytest.fixture
def stand_ins(tmp_path):
    bin_dir = tmp_path / "stubs"
    bin_dir.mkdir()
    for name, text in (
        ("fakepython", FAKE_PYTHON),
        ("fake-sportstrack", FAKE_SPORTSTRACK),
        ("systemctl", FAKE_SYSTEMCTL),
    ):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    calls = tmp_path / "calls.log"
    calls.write_text("")
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHON": str(bin_dir / "fakepython"),
        "REAL_PYTHON": sys.executable,
        "FAKE_SPORTSTRACK": str(bin_dir / "fake-sportstrack"),
        "SPORTSTRACK_ASSUME_SYSTEMD": "1",
        "CALLS": str(calls),
    }

    def log():
        return [line for line in calls.read_text().splitlines() if line]

    return env, log


def index_of(calls, text, start=0):
    for i in range(start, len(calls)):
        if text in calls[i]:
            return i
    raise AssertionError(f"{text!r} was not done after step {start}: {calls}")


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="the CPU build of PyTorch is chosen on Linux")
def test_a_user_install_does_everything_in_order(home, tmp_path, stand_ins):
    env, log = stand_ins
    prefix = tmp_path / "venv"
    result = run_script(
        INSTALL, "--user", "--prefix", str(prefix), "--listen", "0.0.0.0", "--port", "9000",
        "--sessions", str(tmp_path / "sessions"), "--autostart", "--weights-from", "/mnt/models",
        "--cpu",  # (without it a machine with an NVIDIA GPU would install the CUDA build: the test must not depend on the machine)
        home=home, env=env,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log()
    envfile = home / ".config/sportstrack/sportstrack.env"
    steps = [
        f"venv {prefix}",
        "pip --disable-pip-version-check install --quiet --upgrade pip",
        "install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu",
        "install --quiet --upgrade /",  # (a copy of the checkout: see below)
        "show opencv-python",
        "sportstrack --version",
        f"sportstrack service install --user --listen 0.0.0.0 --port 9000 --sessions {tmp_path / 'sessions'} --autostart",
        f"sportstrack models fetch --from /mnt/models --env-file {envfile}",
        f"sportstrack models path --env-file {envfile}",
        f"sportstrack doctor --env-file {envfile}",
        "systemctl --user restart sportstrack",
        f"sportstrack health --wait 90 --env-file {envfile}",
        f"sportstrack health --ready --env-file {envfile}",
    ]
    position = 0
    for step in steps:
        position = index_of(calls, step, position) + 1
    install_call = next(c for c in calls if c.startswith("pip") and "--upgrade /" in c)
    built_from = install_call.rsplit(" ", 1)[
        1
    ]  # pip builds from a copy, never in the checkout itself
    assert built_from.endswith("[models]") and Path(built_from[: -len("[models]")]) != ROOT
    link = home / ".local/bin/sportstrack"
    assert link.is_symlink() and link.resolve() == (prefix / "bin/sportstrack").resolve()
    out = result.stdout
    assert "sportstrack 9.9.9" in out and "service:   sportstrack (user), running" in out
    assert f"sportstrack token --url --env-file {envfile}" in out  # how to get the link
    assert "--uninstall" in out
    # no OpenCV repair was needed, and nothing was stopped
    assert not any("uninstall -y" in call for call in calls)


@needs_bash
def test_a_command_that_is_already_there_is_not_overwritten(home, tmp_path, stand_ins):
    env, _ = stand_ins
    (home / ".local/bin").mkdir(parents=True)
    mine = home / ".local/bin/sportstrack"
    mine.write_text(
        "#!/bin/sh\necho my own build\n"
    )  # (a pip install --user, a development checkout ...)
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--without-models", "--no-service",
        home=home, env=env,
    )  # fmt: skip
    assert result.returncode == 0
    assert "is not a link made by an installer: left alone" in result.stderr
    assert mine.read_text() == "#!/bin/sh\necho my own build\n" and not mine.is_symlink()


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="the CPU build of PyTorch is chosen on Linux")
def test_running_it_again_updates_and_keeps_the_environment(home, tmp_path, stand_ins):
    env, log = stand_ins
    args = ("--user", "--prefix", str(tmp_path / "venv"))
    assert run_script(INSTALL, *args, home=home, env=env).returncode == 0
    (home / ".config/sportstrack/sportstrack.env").write_text("SPORTSTRACK_PORT=1234\n")
    again = run_script(INSTALL, *args, "--listen", "0.0.0.0", home=home, env=env)
    assert again.returncode == 0
    assert "using the environment that is already there" in again.stdout
    assert [c for c in log() if c.startswith("venv ")] == [f"venv {tmp_path / 'venv'}"]  # once
    assert "kept as it is" in again.stderr  # the settings were not touched, and it says so
    assert (home / ".config/sportstrack/sportstrack.env").read_text() == "SPORTSTRACK_PORT=1234\n"


@needs_bash
def test_without_the_detection_stack_the_service_is_ready_without_models(home, tmp_path, stand_ins):
    env, log = stand_ins
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--without-models",
        home=home, env={**env, "FAKE_DOCTOR_RC": "2"},
    )  # fmt: skip
    calls = log()
    assert not any("torch" in c or "models fetch" in c or "[models]" in c for c in calls)
    assert any(
        c.startswith("sportstrack service install --user --no-require-models") for c in calls
    )
    assert any(c.startswith("sportstrack doctor") and "--no-require-models" in c for c in calls)
    # the check failed (the stand-in says so): installed, but it does not claim to be fine
    assert result.returncode == 3 and "readiness check found problems" in result.stderr


@needs_bash
def test_a_service_that_cannot_be_set_up_leaves_the_command_installed(home, tmp_path, stand_ins):
    env, log = stand_ins
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--without-models",
        home=home, env={**env, "FAKE_SERVICE_FAIL": "1"},
    )  # fmt: skip
    assert result.returncode == 0
    assert (
        "the service could not be set up" in result.stderr
        and "loginctl enable-linger" in result.stdout
    )
    assert "start it:  sportstrack serve" in result.stdout
    assert not any(c.startswith(("systemctl", "sportstrack health")) for c in log())
    assert (home / ".local/bin/sportstrack").is_symlink()


@needs_bash
def test_a_service_that_does_not_come_up_is_reported(home, tmp_path, stand_ins):
    env, _ = stand_ins
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--without-models",
        home=home, env={**env, "FAKE_HEALTH_FAIL": "1"},
    )  # fmt: skip
    assert (
        "the service did not come up" in result.stderr
        and "journalctl --user -u sportstrack" in result.stderr
    )
    assert "not running" in result.stdout


@needs_bash
def test_no_service_means_no_service(home, tmp_path, stand_ins):
    env, log = stand_ins
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--without-models", "--no-service",
        home=home, env=env,
    )  # fmt: skip
    assert result.returncode == 0
    assert not any(
        c.startswith(("systemctl", "sportstrack service", "sportstrack health")) for c in log()
    )
    assert "start it:  sportstrack serve" in result.stdout


@needs_bash
def test_no_start_installs_the_service_without_starting_it(home, tmp_path, stand_ins):
    env, log = stand_ins
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--without-models", "--no-start",
        home=home, env=env,
    )  # fmt: skip
    assert result.returncode == 0
    assert any(c.startswith("sportstrack service install") for c in log())
    assert not any("restart" in c or c.startswith("sportstrack health") for c in log())
    assert "not running" in result.stdout


@needs_bash
def test_the_double_opencv_install_is_repaired(home, tmp_path, stand_ins):
    env, log = stand_ins
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--no-service", "--no-weights", "--cpu",
        home=home, env={**env, "FAKE_DOUBLE_OPENCV": "1"},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    calls = log()
    start = index_of(calls, "show opencv-python-headless")
    index_of(calls, "uninstall -y --quiet opencv-python opencv-python-headless", start)
    index_of(calls, "install --quiet opencv-python-headless==5.1.0.95", start)


@needs_bash
def test_uninstall_removes_what_the_installer_made_and_never_the_sessions(
    home, tmp_path, stand_ins
):
    env, log = stand_ins
    prefix = tmp_path / "venv"
    assert (
        run_script(
            INSTALL, "--user", "--prefix", str(prefix), "--without-models", home=home, env=env
        ).returncode
        == 0
    )
    for folder, name in (
        (".config/sportstrack", "token"),
        (".cache/sportstrack", "analysis"),
        (".local/share/sportstrack/models", "yolov8s.pt"),
        (".local/share/sportstrack/sessions", "20261129_120000.txt"),
    ):
        (home / folder).mkdir(parents=True, exist_ok=True)
        (home / folder / name).write_text("x")
    other = home / ".local/bin/other-tool"
    other.symlink_to("/bin/true")
    result = run_script(
        INSTALL, "--uninstall", "--user", "--prefix", str(prefix), "--purge", home=home, env=env
    )
    assert result.returncode == 0, result.stderr
    assert not prefix.exists() and not (home / ".local/bin/sportstrack").exists()
    assert other.is_symlink()  # (not ours)
    assert any(c.startswith("sportstrack service uninstall --user --purge") for c in log())
    assert (
        not (home / ".config/sportstrack").exists() and not (home / ".cache/sportstrack").exists()
    )
    assert not (home / ".local/share/sportstrack/models").exists()
    assert (home / ".local/share/sportstrack/sessions/20261129_120000.txt").exists()  # never
    assert "Your sessions were not touched" in result.stdout


@needs_bash
def test_the_uninstall_wrapper_is_the_same_as_the_option(home, tmp_path):
    result = run_script(
        UNINSTALL, "--user", "--prefix", str(tmp_path / "nothing"), "--dry-run", home=home
    )
    assert result.returncode == 0 and "Removing Sportstrack (user)" in result.stdout


# ------------------------------------------------------------------------------- the container files


def instructions(text):
    """The Dockerfile as (INSTRUCTION, arguments) pairs, line continuations joined."""
    joined = re.sub(r"\\\n\s*", " ", text)
    out = []
    for line in joined.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keyword, _, rest = line.partition(" ")
            out.append((keyword.upper(), rest.strip()))
    return out


def test_the_dockerfile_runs_unprivileged_and_is_checked_by_docker():
    steps = instructions((ROOT / "Dockerfile").read_text())
    kinds = [k for k, _ in steps]
    assert kinds[:2] == ["ARG", "FROM"] and steps[1][1].startswith("python:")
    users = [v for k, v in steps if k == "USER"]
    assert users and users[-1] == "sportstrack"  # never root at run time
    assert ("EXPOSE", "8765") in steps
    assert ("ENTRYPOINT", '["sportstrack"]') in steps and ("CMD", '["serve"]') in steps
    assert ("VOLUME", '["/data"]') in steps
    health = next(v for k, v in steps if k == "HEALTHCHECK")
    assert '"sportstrack", "health", "--ready"' in health
    text = (ROOT / "Dockerfile").read_text()
    assert "--no-install-recommends" in text and "rm -rf /var/lib/apt/lists" in text
    assert "opencv-python-headless" in text  # (the repair of the double OpenCV install)
    assert not re.search(r"curl[^\n]*\|\s*(ba)?sh", text)


def test_the_dockerfile_environment_is_made_of_real_settings():
    env: dict[str, str] = {}
    for kind, value in instructions((ROOT / "Dockerfile").read_text()):
        if kind == "ENV":
            for pair in re.findall(r"(\w+)=(\S+)", value):
                env[pair[0]] = pair[1]
    assert env["SPORTSTRACK_HOST"] == "0.0.0.0"  # (so it always has a token)
    settings = BackendSettings.from_env({k: ("1" if "${" in v else v) for k, v in env.items()})
    assert settings.host == "0.0.0.0" and settings.port == 8765
    assert str(settings.sessions_dir).startswith("/data/")
    assert env["SPORTSTRACK_CONFIG_DIR"].startswith(
        "/data/"
    )  # (the token and the settings are kept)
    assert not set(env) - {k for k in env if k.startswith(("SPORTSTRACK_", "PYTHON", "PIP_"))}


def test_dockerignore_keeps_the_build_small_and_secrets_out():
    lines = {
        line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines() if line.strip()
    }
    assert {".git", "tests", "out", "*.pt", "*.mp4", "*.jsonl"} <= lines


def test_the_compose_file():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    service = compose["services"]["sportstrack"]
    assert service["init"] is True and service["restart"] == "unless-stopped"
    assert int(str(service["stop_grace_period"]).rstrip("s")) >= 45  # (a session is finished first)
    port = service["ports"][0]
    assert port.startswith("${SPORTSTRACK_BIND:-127.0.0.1}:")  # this machine only unless asked
    assert port.endswith(":8765")
    assert any(volume.endswith(":/data") for volume in service["volumes"])
    assert set(compose["volumes"]) == {v.split(":")[0] for v in service["volumes"]}
    assert any("VIDEO_GID" in group for group in service["group_add"])
    known = {
        "SPORTSTRACK_TOKEN",
        "SPORTSTRACK_AUTOSTART",
        "SPORTSTRACK_LOG_LEVEL",
        "SPORTSTRACK_ALLOW_HOSTS",
    }
    assert set(service["environment"]) == known
    assert service["build"]["args"]["TORCH_INDEX"].startswith("${TORCH_INDEX-")


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_docker_compose_accepts_the_compose_file():
    probe = subprocess.run(["docker", "compose", "version"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("the docker compose plugin is not available")
    result = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), "config", "--quiet"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------------------- the wheel


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    work = tmp_path_factory.mktemp("wheel")
    source = work / "source"
    source.mkdir()
    shutil.copytree(
        ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
    )
    for name in ("pyproject.toml", "README.md"):
        shutil.copy(ROOT / name, source / name)
    out = work / "out"
    for isolation in (
        ["--no-build-isolation"],
        [],
    ):  # offline first, then with a build environment of its own
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                *isolation,
                "--quiet",
                "-w",
                str(out),
                str(source),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode == 0:
            break
    else:
        pytest.skip("a wheel cannot be built here (setuptools / wheel missing, and no network)")
    (path,) = out.glob("*.whl")
    return path


def test_the_wheel_has_everything_the_installed_backend_needs(wheel):
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        entry_points = zf.read(next(n for n in names if n.endswith("entry_points.txt"))).decode()
        metadata = zf.read(next(n for n in names if n.endswith("/METADATA"))).decode()
    assert wheel.name.startswith(f"sportstrack-{__version__}-")
    for member in (
        "sportstrack/__main__.py",
        "sportstrack/cli.py",
        "sportstrack/py.typed",
        *(
            f"sportstrack/backend/{name}.py"
            for name in ("__init__", "cli", "doctor", "paths", "serve", "service", "weights")
        ),
        "sportstrack/gui/static/index.html",
    ):
        assert member in names, member
    assert any(n.startswith("sportstrack/gui/static/") and n.endswith(".js") for n in names)
    assert any(n.startswith("sportstrack/gui/static/") and n.endswith(".css") for n in names)
    assert not any(n.startswith(("tests/", "docs/")) for n in names)
    assert "sportstrack = sportstrack.cli:main" in entry_points
    assert f"Version: {__version__}" in metadata
    assert re.search(r'Requires-Dist: ultralytics; extra == "?models"?', metadata)
    assert re.search(r'Requires-Dist: ultralytics; extra == "?all"?', metadata)


# ------------------------------------------------------------------------------- documents and versions agree


def test_the_versions_agree():
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert re.search(rf'^version = "{re.escape(__version__)}"$', pyproject, re.M)
    first = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(), re.M)
    assert first and first.group(1) == __version__


def test_every_setting_the_code_reads_is_documented_and_nothing_else_is():
    backend = ROOT / "src/sportstrack/backend"
    names = set(
        re.findall(
            r'\b(?:env|get|boolean|_folder)\("([A-Z_]+)"', (backend / "paths.py").read_text()
        )
    )
    for name in ("weights", "doctor", "serve", "cli", "service"):
        names |= set(re.findall(r'\benv\("([A-Z_]+)"', (backend / f"{name}.py").read_text()))
    assert {"HOST", "PORT", "TOKEN", "MODELS_URL", "AUTOSTART", "REQUIRE_MODELS"} <= names
    docs = (ROOT / "docs/backend.md").read_text()
    documented = set(re.findall(r"`SPORTSTRACK_([A-Z_]+)`", docs))
    assert not {f"SPORTSTRACK_{n}" for n in names - documented}, (
        "settings missing from docs/backend.md"
    )
    assert not documented - names, (
        f"docs/backend.md names settings that do not exist: {documented - names}"
    )


def test_the_documents_name_the_commands_and_files_that_exist():
    docs = (ROOT / "docs/backend.md").read_text()
    from sportstrack import cli

    parser = cli.build_parser()
    commands = set(parser._subparsers._group_actions[0].choices)
    for command in re.findall(r"`sportstrack (serve|doctor|health|models|service|token)\b", docs):
        assert command in commands
    for path in re.findall(r"`(packaging/[\w.]+|docker-compose\.yml|Dockerfile|Makefile)`", docs):
        assert (ROOT / path).exists(), path
    assert "docs/backend.md" in (ROOT / "README.md").read_text()


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_the_makefile_targets_exist():
    text = (ROOT / "Makefile").read_text()
    targets = re.findall(r"^([a-z][a-z-]*):", text, re.M)
    assert {"install", "install-dev", "test", "lint", "build", "docker", "doctor", "serve"} <= set(
        targets
    )
    for target in targets:
        result = subprocess.run(
            ["make", "-n", "-C", str(ROOT), target], capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, (target, result.stderr)


def test_the_ci_workflow_runs_the_checks_that_matter():
    path = ROOT / ".github/workflows/ci.yml"
    if not path.exists():
        path = (
            ROOT / "packaging/github-ci.yml"
        )  # (kept there when a token may not push workflow files)
    workflow = yaml.safe_load(path.read_text())
    jobs = workflow["jobs"]
    assert {"test", "package", "installer", "docker"} <= set(jobs)
    commands = "\n".join(step.get("run", "") for job in jobs.values() for step in job["steps"])
    for expected in (
        "ruff check",
        "ruff format --check",
        "pytest",
        "python -m build",
        "shellcheck",
        "docker build",
    ):
        assert expected in commands, expected
    assert stat.S_ISREG(INSTALL.stat().st_mode)


# ------------------------------------------------------------------------------- an installation of the old name


def legacy_environment(home):
    """The Python environment a user installation of the old name (ReplayMaster) left, next to its files."""
    old = home / ".local/share/replaymaster"
    (old / "venv/bin").mkdir(parents=True)
    (old / "venv/pyvenv.cfg").write_text("home = /usr\n")
    (old / "venv/bin/sportstrack").write_text("#!/bin/sh\n")
    (old / "models").mkdir()
    (old / "sessions").mkdir()
    return old


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="the CPU build of PyTorch is chosen on Linux")
def test_the_installer_removes_the_python_environment_of_the_old_name(home, tmp_path, stand_ins):
    env, _ = stand_ins
    old = legacy_environment(home)
    result = run_script(
        INSTALL,
        "--user",
        "--prefix",
        str(tmp_path / "venv"),
        "--cpu",
        "--no-weights",
        home=home,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"removed its Python environment: {old / 'venv'}" in result.stdout
    # only the environment: the files stay (the service moves them; without it they are still read)
    assert sorted(p.name for p in old.iterdir()) == ["models", "sessions"]


@needs_bash
@pytest.mark.skipif(sys.platform != "linux", reason="the CPU build of PyTorch is chosen on Linux")
def test_an_old_python_environment_whose_service_still_runs_is_kept(home, tmp_path, stand_ins):
    env, _ = stand_ins
    old = legacy_environment(home)
    unit = home / ".config/systemd/user/replaymaster.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Unit]\n")
    result = run_script(
        INSTALL, "--user", "--prefix", str(tmp_path / "venv"), "--cpu", "--no-weights", "--no-service",
        home=home, env=env,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert (old / "venv/pyvenv.cfg").exists()
    assert (
        "its service still runs from" in result.stdout
        and "sportstrack service install --user" in result.stdout
    )


@needs_bash
def test_uninstall_removes_an_installation_of_the_old_name(home, stand_ins):
    env, log = stand_ins
    old = legacy_environment(home)
    unit = home / ".config/systemd/user/replaymaster.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Unit]\n")
    (home / ".config/replaymaster").mkdir()
    (home / ".config/replaymaster/replaymaster.env").write_text("REPLAYMASTER_PORT=9000\n")
    (home / ".cache/replaymaster").mkdir(parents=True)
    link = home / ".local/bin/sportstrack"
    link.parent.mkdir(parents=True)
    link.symlink_to(old / "venv/bin/sportstrack")
    result = run_script(INSTALL, "--uninstall", "--user", "--purge", home=home, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "systemctl --user disable --now replaymaster" in log() and not unit.exists()
    assert not (old / "venv").exists() and not link.is_symlink()
    assert (
        not (home / ".config/replaymaster").exists() and not (home / ".cache/replaymaster").exists()
    )
    assert not (old / "models").exists()
    # sessions are never deleted, whatever their name
    assert (
        old / "sessions"
    ).is_dir() and f"those from before the rename: {old / 'sessions'}" in result.stdout

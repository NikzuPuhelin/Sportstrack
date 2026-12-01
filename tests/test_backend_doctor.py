"""Readiness checks: every kind of machine, and what each says when something is wrong."""

import json
import os
import socket
from types import SimpleNamespace

import pytest

from sportstrack import cli
from sportstrack.backend import doctor, weights
from sportstrack.backend.doctor import FAIL, OK, SKIP, WARN, Context, Report, run_checks
from sportstrack.backend.paths import BackendSettings
from sportstrack.gpu import GpuInfo, GpuReport

GIB = 1 << 30


def good(tmp_path, **kw):
    """A machine that is ready: everything in place."""
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "yolov8m-pose.pt").write_bytes(b"pose")
    (models / "yolov8s.pt").write_bytes(b"objects")
    base = {
        "settings": BackendSettings(sessions_dir=tmp_path / "sessions"),
        "environ": {
            "SPORTSTRACK_CONFIG_DIR": str(tmp_path / "config"),
            "SPORTSTRACK_DATA_DIR": str(tmp_path / "data"),
            "SPORTSTRACK_CACHE_DIR": str(tmp_path / "cache"),
        },
        "find_spec": lambda name: object(),
        "installed": lambda name: None,
        "import_module": lambda name: SimpleNamespace(
            __version__="1.0",
            cuda=SimpleNamespace(is_available=lambda: False),
            getBuildInformation=lambda: (
                "  FFMPEG:                      YES\n  v4l/v4l2:                    YES\n"
            ),
        ),
        "which": lambda name: f"/usr/bin/{name}",
        "disk_usage": lambda p: SimpleNamespace(free=100 * GIB),
        "cameras": lambda: [],
        "gpus": lambda: GpuReport(problem="no GPU in this test"),
        "memory": lambda: 16 * GIB,
        "cpu_count": lambda: 8,
        "cpu_model": lambda: "Test CPU",
        "system": lambda: "Linux",
        "port_free": lambda host, port: True,
        "deep": False,
    }
    base.update(kw)
    return Context(**base)


def run(ctx, only=None):
    return run_checks(context=ctx, only=only)


def by_id(report):
    return {c.id: c for c in report.checks}


def with_weights(monkeypatch):
    """The manifest knows the two default files (tiny ones), so a verified file can be told from a damaged one."""
    import hashlib

    contents = {"yolov8m-pose.pt": b"pose", "yolov8s.pt": b"objects"}
    monkeypatch.setattr(
        weights,
        "MANIFEST",
        {
            n: weights.Weights(
                n, hashlib.sha256(d).hexdigest(), len(d), "pose" if "pose" in n else "objects", ""
            )
            for n, d in contents.items()
        },
    )


# ------------------------------------------------------------------------------- a ready machine


def test_a_machine_with_everything_in_place_is_ready(tmp_path):
    report = run(good(tmp_path))
    assert report.ok and report.exit_code() == 0 and report.exit_code(strict=True) == 0
    states = {c.id: c.status for c in report.checks}
    assert set(states.values()) <= {OK, SKIP}
    assert states["network"] == SKIP and states["models"] == OK and states["weights"] == OK
    assert report.render(unicode=False).endswith("Ready.")
    assert json.loads(json.dumps(report.to_dict()))["ready"] is True


# ------------------------------------------------------------------------------- python, platform, packages


def test_an_old_python_fails(tmp_path):
    c = by_id(run(good(tmp_path, python_version=(3, 8, 10)), ["python"]))["python"]
    assert c.status == FAIL and "3.8.10" in c.summary and "3.10" in c.fix


def test_another_platform_has_no_camera_list_but_works(tmp_path):
    ctx = good(tmp_path, system=lambda: "Darwin")
    s = {c.id: c for c in run(ctx, ["platform", "cameras"]).checks}
    assert s["platform"].status == WARN and "by its number" in s["platform"].detail
    assert s["cameras"].status == SKIP


def test_windows_is_a_platform_and_lists_its_cameras(tmp_path):
    from sportstrack.live.devices import CaptureDevice

    cams = [CaptureDevice("video0", "Integrated Webcam", "DirectShow", r"\\?\usb#vid_0c45", True)]
    ctx = good(tmp_path, system=lambda: "Windows", cameras=lambda: cams)
    s = {c.id: c for c in run(ctx, ["platform", "cameras"]).checks}
    assert s["platform"].status == OK and s["platform"].summary.startswith("Windows")
    assert s["cameras"].status == OK and "video0 (Integrated Webcam)" in s["cameras"].summary
    # OpenCV must be able to read cameras there: DirectShow
    build = "  FFMPEG:                      YES\n  DirectShow:                  NO\n"
    opencv = SimpleNamespace(__version__="5.1", getBuildInformation=lambda: build)
    ctx = good(tmp_path, system=lambda: "Windows", import_module=lambda name: opencv)
    check = by_id(run(ctx, ["opencv"]))["opencv"]
    assert (
        check.status == WARN
        and "no DirectShow" in check.summary
        and check.data["directshow"] is False
    )


def test_a_missing_core_package_fails_with_a_fix(tmp_path):
    def broken(name):
        if name == "scipy":
            raise ImportError(name)
        return SimpleNamespace(__version__="1")

    c = by_id(run(good(tmp_path, import_module=broken), ["packages"]))["packages"]
    assert c.status == FAIL and "scipy" in c.summary and "pip install" in c.fix


def test_a_broken_installation_without_the_web_files_fails(tmp_path, monkeypatch):
    import sportstrack.gui.app as app

    monkeypatch.setattr(app, "STATIC_DIR", tmp_path / "nowhere")
    c = by_id(
        run(good(tmp_path, import_module=lambda n: SimpleNamespace(__version__="1")), ["packages"])
    )["packages"]
    assert c.status == FAIL and "web interface" in c.summary


def test_opencv_without_ffmpeg_or_v4l2_warns(tmp_path):
    cv = SimpleNamespace(
        getBuildInformation=lambda: (
            "  FFMPEG:                      NO\n  v4l/v4l2:                    NO\n"
        )
    )
    c = by_id(run(good(tmp_path, import_module=lambda n: cv), ["opencv"]))["opencv"]
    assert c.status == WARN and "FFmpeg" in c.summary and "V4L2" in c.summary
    ok = by_id(run(good(tmp_path), ["opencv"]))["opencv"]
    assert ok.status == OK and ok.data == {"ffmpeg": True, "v4l2": True}


def test_two_opencv_builds_installed_next_to_each_other_warn(tmp_path):
    """`pip install sportstrack[models]` brings opencv-python along with opencv-python-headless."""
    both = good(
        tmp_path, installed=lambda name: "5.1.0" if name.startswith("opencv-python") else None
    )
    c = by_id(run(both, ["opencv"]))["opencv"]
    assert c.status == WARN and "both installed" in c.summary and c.data["double_install"]
    assert c.fix == doctor.OPENCV_FIX and "pip install opencv-python-headless" in c.fix
    only_headless = good(
        tmp_path, installed=lambda n: "5.1.0" if n == "opencv-python-headless" else None
    )
    assert by_id(run(only_headless, ["opencv"]))["opencv"].status == OK


def test_opencv_that_cannot_load_its_graphics_library_says_how_to_fix_it(tmp_path):
    def broken(name):
        if name == "cv2":
            raise ImportError(
                "libGL.so.1: cannot open shared object file: No such file or directory"
            )
        return SimpleNamespace(__version__="1")

    c = by_id(run(good(tmp_path, import_module=broken), ["packages"]))["packages"]
    assert c.status == FAIL and "graphics library" in c.summary and "libGL.so.1" in c.detail
    assert c.fix.startswith(doctor.OPENCV_FIX) and "libgl1" in c.fix


def test_a_package_that_does_not_import_is_named_with_its_reason(tmp_path):
    def broken(name):
        if name == "scipy":
            raise ImportError("no module named scipy")
        return SimpleNamespace(__version__="1")

    c = by_id(run(good(tmp_path, import_module=broken), ["packages"]))["packages"]
    assert (
        c.status == FAIL and c.summary == "missing: scipy" and "no module named scipy" in c.detail
    )


# ------------------------------------------------------------------------------- models and their files


def test_missing_model_packages_fail_for_a_backend_and_warn_for_a_demo(tmp_path):
    none = lambda name: None  # noqa: E731
    hard = by_id(run(good(tmp_path, find_spec=none), ["models"]))["models"]
    assert (
        hard.status == FAIL and "sportstrack[models]" in hard.fix and "ultralytics" in hard.summary
    )
    soft = by_id(
        run(
            good(tmp_path, find_spec=none, settings=BackendSettings(require_models=False)),
            ["models"],
        )
    )["models"]
    assert soft.status == WARN


def test_a_torch_that_does_not_load_is_reported(tmp_path):
    def boom(name):
        raise OSError("libcudart.so not found")

    c = by_id(run(good(tmp_path, import_module=boom), ["models"]))["models"]
    assert c.status == FAIL and "libcudart" in c.summary


def test_missing_weights_fail_and_say_how_to_fetch_them(tmp_path):
    ctx = good(tmp_path)
    (tmp_path / "data" / "models" / "yolov8s.pt").unlink()
    c = by_id(run(ctx, ["weights"]))["weights"]
    assert c.status == FAIL and "yolov8s.pt" in c.summary and "models fetch" in c.fix
    assert "yolov8m-pose.pt" not in c.summary  # the one that is there is not mentioned as missing


def test_weights_that_match_their_checksum_are_verified(tmp_path, monkeypatch):
    with_weights(monkeypatch)
    c = by_id(run(good(tmp_path, deep=True), ["weights"]))["weights"]
    assert c.status == OK and "verified" in c.summary


def test_a_damaged_model_file_fails(tmp_path, monkeypatch):
    with_weights(monkeypatch)
    ctx = good(tmp_path, deep=True)
    (tmp_path / "data" / "models" / "yolov8m-pose.pt").write_bytes(
        b"POSE"
    )  # same size, other bytes
    c = by_id(run(ctx, ["weights"]))["weights"]
    assert c.status == FAIL and "damaged" in c.summary and "--force yolov8m-pose.pt" in c.fix


def test_the_quick_check_does_not_read_the_files(tmp_path, monkeypatch):
    with_weights(monkeypatch)
    ctx = good(tmp_path, deep=False)
    (tmp_path / "data" / "models" / "yolov8m-pose.pt").write_bytes(b"POSE")
    c = by_id(run(ctx, ["weights"]))["weights"]
    assert c.status == OK  # (it is there; /readyz must not hash 50 MB every second)


def test_a_custom_weights_file_is_accepted_unchecked(tmp_path, monkeypatch):
    mine = tmp_path / "my-pose.pt"
    mine.write_bytes(b"x")
    monkeypatch.setattr(
        "sportstrack.backend.doctor.Context.config",
        lambda self: SimpleNamespace(
            pose=SimpleNamespace(weights=str(mine)), equipment=SimpleNamespace(weights="yolov8s.pt")
        ),
    )
    c = by_id(run(good(tmp_path), ["weights"]))["weights"]
    assert c.status == OK and "custom file" in c.summary


# ------------------------------------------------------------------------------- hardware, cameras, tools


def test_hardware_reports_cores_memory_and_bfloat16(tmp_path, monkeypatch):
    monkeypatch.setattr("sportstrack.detection.runtime.cpu_bf16", lambda: "amx")
    c = by_id(run(good(tmp_path), ["hardware"]))["hardware"]
    assert (
        c.status == OK
        and "8 CPU cores" in c.summary
        and "16.0 GiB" in c.summary
        and "3x faster" in c.detail
    )
    assert c.data["bf16"] == "amx" and c.data["cpu"] == "Test CPU"


def test_little_memory_warns_and_says_what_to_do(tmp_path):
    c = by_id(run(good(tmp_path, memory=lambda: 2 * GIB), ["hardware"]))["hardware"]
    assert c.status == WARN and "inference_workers" in c.detail and "yolov8n-pose" in c.fix


def test_cameras_that_cannot_be_opened_say_how_to_get_access(tmp_path):
    cams = [
        SimpleNamespace(path="/dev/video0", name="Webcam", error=None),
        SimpleNamespace(path="/dev/video2", name="", error="permission denied"),
    ]
    c = by_id(run(good(tmp_path, cameras=lambda: cams), ["cameras"]))["cameras"]
    assert (
        c.status == WARN
        and "/dev/video2: permission denied" in c.detail
        and "usermod -aG video" in c.fix
    )
    ok = by_id(run(good(tmp_path, cameras=lambda: cams[:1]), ["cameras"]))["cameras"]
    assert ok.status == OK and "/dev/video0 (Webcam)" in ok.summary
    none = by_id(run(good(tmp_path), ["cameras"]))["cameras"]
    assert (
        none.status == OK and "no camera connected" in none.summary
    )  # not a fault: files and streams work


def test_a_camera_listing_that_breaks_is_a_warning_not_a_crash(tmp_path):
    def boom():
        raise OSError("ioctl failed")

    c = by_id(run(good(tmp_path, cameras=boom), ["cameras"]))["cameras"]
    assert c.status == WARN and "ioctl" in c.summary


def test_ffmpeg_is_optional(tmp_path):
    c = by_id(run(good(tmp_path, which=lambda n: None), ["ffmpeg"]))["ffmpeg"]
    assert c.status == WARN and "apt install ffmpeg" in c.fix


# ------------------------------------------------------------------------------- storage


def test_storage_is_ready_with_room_to_write(tmp_path):
    c = by_id(run(good(tmp_path), ["storage"]))["storage"]
    assert c.status == OK and "100 GiB free" in c.summary


def test_little_room_warns_and_none_fails(tmp_path):
    warn = by_id(
        run(good(tmp_path, disk_usage=lambda p: SimpleNamespace(free=2 * GIB)), ["storage"])
    )["storage"]
    assert warn.status == WARN and "video fills a disk" in warn.summary
    fail = by_id(
        run(good(tmp_path, disk_usage=lambda p: SimpleNamespace(free=50 << 20)), ["storage"])
    )["storage"]
    assert fail.status == FAIL and "50 MiB" in fail.summary


def test_a_sessions_folder_that_cannot_be_written_fails(tmp_path, monkeypatch):
    target = tmp_path / "locked"
    target.mkdir()
    real = os.access
    monkeypatch.setattr(
        os, "access", lambda p, mode: False if str(p) == str(target) else real(p, mode)
    )
    ctx = good(tmp_path, settings=BackendSettings(sessions_dir=target / "sessions"))
    c = by_id(run(ctx, ["storage"]))["storage"]
    assert c.status == FAIL and "cannot write sessions" in c.summary and "not writable" in c.detail


def test_a_sessions_folder_that_does_not_exist_yet_is_fine_if_it_can_be_made(tmp_path):
    ctx = good(tmp_path, settings=BackendSettings(sessions_dir=tmp_path / "a" / "b" / "c"))
    assert by_id(run(ctx, ["storage"]))["storage"].status == OK
    assert not (tmp_path / "a").exists()  # (checking does not create anything)


# ------------------------------------------------------------------------------- settings and access


def test_a_malformed_setting_fails_naming_the_variable(tmp_path):
    ctx = good(tmp_path, environ={"SPORTSTRACK_PORT": "eighty"})
    c = by_id(run(ctx, ["settings"]))["settings"]
    assert c.status == FAIL and "SPORTSTRACK_PORT" in c.summary


def test_a_corrupt_settings_file_warns_and_is_not_fatal(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "gui.json").write_text("{ not json")
    c = by_id(run(good(tmp_path), ["settings"]))["settings"]
    assert c.status == WARN and "defaults are used" in c.summary


def test_the_report_survives_a_malformed_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTSTRACK_PORT", "eighty")
    report = run_checks(only=["settings"])  # (no settings given: read from the environment)
    assert report.checks[0].status == FAIL


def test_listening_on_the_network_needs_a_token_and_serve_keeps_it(tmp_path):
    tfile = tmp_path / "config" / "token"
    ctx = good(
        tmp_path,
        settings=BackendSettings(host="0.0.0.0", sessions_dir=tmp_path / "s", token_file=tfile),
    )
    c = by_id(run(ctx, ["security"]))["security"]  # (no token yet: it is made at the first start)
    assert c.status == OK and "made at the first start" in c.summary and str(tfile) in c.summary
    tfile.parent.mkdir(parents=True)
    tfile.write_text("secret\n")
    os.chmod(tfile, 0o600)
    c = by_id(run(ctx, ["security"]))["security"]
    assert c.status == OK and "(file)" in c.summary
    token = good(tmp_path, settings=BackendSettings(host="0.0.0.0", token="x"))
    assert "(given)" in by_id(run(token, ["security"]))["security"].summary
    local = by_id(run(good(tmp_path), ["security"]))["security"]
    assert local.status == OK and "this machine only" in local.summary


def test_a_token_file_others_can_read_warns(tmp_path):
    tfile = tmp_path / "token"
    tfile.write_text("secret\n")
    os.chmod(tfile, 0o644)
    ctx = good(tmp_path, settings=BackendSettings(host="0.0.0.0", token_file=tfile))
    c = by_id(run(ctx, ["security"]))["security"]
    assert c.status == WARN and f"chmod 600 {tfile}" == c.fix
    os.chmod(tfile, 0o600)
    assert by_id(run(ctx, ["security"]))["security"].status == OK


# ------------------------------------------------------------------------------- port and network


def test_a_port_that_is_taken_fails(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        ctx = Context(settings=BackendSettings(port=port), find_spec=lambda n: object())
        c = doctor.check_port(ctx)
    assert c.status == FAIL and f":{port}" in c.fix
    assert doctor.check_port(Context(settings=BackendSettings(port=0))).status == OK
    serving = doctor.check_port(Context(settings=BackendSettings(port=port), serving=True))
    assert serving.status == OK  # the server is us


def test_the_network_is_only_checked_when_asked(tmp_path):
    assert by_id(run(good(tmp_path), ["network"]))["network"].status == SKIP
    up = good(tmp_path, online=True, reachable=lambda host: True)
    assert by_id(run(up, ["network"]))["network"].status == OK
    down = good(tmp_path, online=True, reachable=lambda host: False)
    c = by_id(run(down, ["network"]))["network"]
    assert c.status == WARN and "github.com" in c.summary and "SPORTSTRACK_MODELS_URL" in c.fix
    mirror = good(
        tmp_path,
        online=True,
        reachable=lambda host: host == "mirror.lan",
        environ={"SPORTSTRACK_MODELS_URL": "https://mirror.lan/models/"},
    )
    assert by_id(run(mirror, ["network"]))["network"].status == OK  # it asks the mirror, not github


# ------------------------------------------------------------------------------- the report


def test_a_check_that_breaks_is_a_finding_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setitem(doctor.CHECKS, "python", lambda ctx: 1 / 0)
    c = by_id(run(good(tmp_path), ["python"]))["python"]
    assert c.status == WARN and "the check itself failed" in c.summary


def test_an_unknown_check_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no such check: nope"):
        run(good(tmp_path), ["nope"])


def test_exit_codes_and_wording(tmp_path):
    warn = Report([doctor.Check("a", "A", WARN, "careful", fix="do x")])
    fail = Report(
        [doctor.Check("a", "A", FAIL, "broken", fix="do y"), doctor.Check("b", "B", WARN, "meh")]
    )
    assert warn.exit_code() == 0 and warn.exit_code(strict=True) == 1 and fail.exit_code() == 2
    text = fail.render(unicode=False)
    assert "XX a" in text and "fix: do y" in text and "Not ready: 1 problem, 1 warning." in text
    assert (
        warn.render(unicode=True).count("fix: do x") == 1
        and "Ready, with 1 warning." in warn.render()
    )
    assert "✗" in fail.render(unicode=True) and "✗" not in fail.render(unicode=False)


def test_the_doctor_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPORTSTRACK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SPORTSTRACK_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("SPORTSTRACK_SESSIONS_DIR", str(tmp_path / "sessions"))
    code = cli.main(["doctor", "--json", "--check", "python", "--check", "storage"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ready"] and [c["id"] for c in out["checks"]] == ["python", "storage"]
    assert (
        cli.main(["doctor", "--check", "weights", "--quick"]) == 2
    )  # no models in this empty folder
    text = capsys.readouterr().out
    assert "models fetch" in text and "Not ready" in text
    assert cli.main(["doctor", "--check", "weights", "--quick", "--no-require-models"]) == 0
    assert cli.main(["doctor", "--check", "weights", "--no-require-models", "--strict"]) == 1
    monkeypatch.setenv("SPORTSTRACK_PORT", "eighty")
    assert (
        cli.main(["doctor", "--check", "python"]) == 2
    )  # a malformed variable is an error, said plainly
    assert "SPORTSTRACK_PORT" in capsys.readouterr().err


# ------------------------------------------------------------------------------- NVIDIA GPUs


def gpu_machine(
    tmp_path,
    name,
    cc,
    gb,
    driver,
    torch_cuda="12.8",
    archs=("sm_75", "sm_80", "sm_86", "sm_90", "sm_120"),
    available=True,
):
    g = GpuInfo(0, name, "GPU-0", int(gb * 1024), int(gb * 1000), cc, "nvidia-smi", driver)
    torch = SimpleNamespace(
        __version__="2.9.0", version=SimpleNamespace(cuda=torch_cuda),
        cuda=SimpleNamespace(is_available=lambda: available, get_arch_list=lambda: list(archs)),
    )  # fmt: skip
    return good(
        tmp_path, gpus=lambda: GpuReport([g], driver, (12, 8)), import_module=lambda n: torch
    )


def test_no_gpu_is_not_a_problem(tmp_path):
    c = by_id(run(good(tmp_path), ["gpu"]))["gpu"]
    assert c.status == SKIP and "run on the CPU" in c.summary and c.detail == "no GPU in this test"


def test_a_gpu_that_pytorch_has_kernels_for_is_ready(tmp_path):
    c = by_id(run(gpu_machine(tmp_path, "NVIDIA GeForce RTX 3060", (8, 6), 12, "570.1"), ["gpu"]))[
        "gpu"
    ]
    assert (
        c.status == OK
        and "RTX 3060 (12 GB, Ampere sm_86)" in c.summary
        and "PyTorch 2.9.0 has kernels for it" in c.summary
    )
    assert c.data["torch_build"] == "cu128" and c.data["gpus"][0]["sm"] == "sm_86"


def test_a_gpu_the_installed_pytorch_has_no_kernels_for_is_a_warning_with_the_fix(tmp_path):
    ctx = gpu_machine(
        tmp_path,
        "NVIDIA GeForce GTX 1080 Ti",
        (6, 1),
        11,
        "580.9",
        torch_cuda="13.0",
        archs=("sm_75", "sm_80", "sm_90", "sm_120"),
    )
    c = by_id(run(ctx, ["gpu"]))["gpu"]
    assert c.status == WARN and "no kernels for it" in c.summary and "GTX 1080 Ti" in c.summary
    assert c.fix.endswith("/whl/cu126") and c.data["torch_build"] == "cu126"


def test_a_cpu_only_pytorch_next_to_a_gpu_and_a_missing_pytorch_both_say_what_to_install(tmp_path):
    cpu = by_id(
        run(
            gpu_machine(
                tmp_path,
                "NVIDIA GeForce RTX 4090",
                (8, 9),
                24,
                "570.1",
                torch_cuda=None,
                archs=(),
                available=False,
            ),
            ["gpu"],
        )
    )["gpu"]
    assert cpu.status == WARN and "CPU-only" in cpu.summary and "cu128" in cpu.fix

    def no_torch(name):
        raise ImportError(name)

    g = GpuInfo(0, "NVIDIA GeForce RTX 4090", "GPU-0", 24576, 24000, (8, 9), "nvidia-smi", "570.1")
    missing = by_id(
        run(good(tmp_path, gpus=lambda: GpuReport([g], "570.1"), import_module=no_torch), ["gpu"])
    )["gpu"]
    assert (
        missing.status == WARN
        and "PyTorch is not installed" in missing.summary
        and "pip install torch" in missing.fix
    )


def test_the_doctor_says_what_still_has_the_old_name(tmp_path):
    ctx = good(tmp_path)
    old = tmp_path / "xdg-config" / "replaymaster"
    old.mkdir(parents=True)
    ctx.environ = {
        **{k: v for k, v in ctx.environ.items() if k != "SPORTSTRACK_CONFIG_DIR"},
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
        "REPLAYMASTER_PORT": "8765",
    }
    check = by_id(run(ctx, only=["settings"]))["settings"]
    assert check.status == "warn" and "old name (ReplayMaster)" in check.summary
    assert "REPLAYMASTER_PORT" in check.summary and str(old) in check.summary
    assert "rename REPLAYMASTER_PORT to SPORTSTRACK_PORT" in check.fix
    assert f"mv {old} {tmp_path / 'xdg-config' / 'sportstrack'}" in check.fix
    # still valid, still ready: a warning, not a failure
    assert run(ctx, only=["settings"]).ok
    # renamed and moved: nothing to say
    old.rename(tmp_path / "xdg-config" / "sportstrack")
    ctx.environ = {k: v for k, v in ctx.environ.items() if k != "REPLAYMASTER_PORT"}
    assert by_id(run(ctx, only=["settings"]))["settings"].status == "ok"

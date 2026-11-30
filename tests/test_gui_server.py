import http.client
import json
import socket
import time
import urllib.parse

import cv2
import numpy as np
import pytest
import yaml

from sportstrack.gui import GuiApp, GuiServer, PrefsStore
from sportstrack.gui.app import STATIC_DIR
from sportstrack.live import CaptureDevice, LiveSession, LiveStartError, ProbeResult
from sportstrack.synthetic import SyntheticScene


class Client:
    def __init__(self, server, headers=None):
        self.host, self.port = "127.0.0.1", server.port
        self.headers = dict(headers or {})

    def call(self, method, path, body=None, headers=None, raw_body=None, read=True):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
        h = {**self.headers, **(headers or {})}
        data = raw_body
        if body is not None:
            data = json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=data, headers=h)
        resp = conn.getresponse()
        payload = resp.read() if read else b""
        out = (resp.status, {k.lower(): v for k, v in resp.getheaders()}, payload)
        conn.close()
        return out

    def json(self, method, path, body=None, **kw):
        status, headers, payload = self.call(method, path, body, **kw)
        return status, (
            json.loads(payload)
            if payload and "json" in headers.get("content-type", "")
            else payload
        )

    def get(self, path, **kw):
        return self.json("GET", path, **kw)


@pytest.fixture
def server(tmp_path):
    srv = GuiServer(port=0, prefs=PrefsStore(tmp_path / "gui.json", tmp_path / "sessions"))
    srv.start()
    yield srv
    srv.stop()


@pytest.fixture
def client(server):
    return Client(server)


def wait_for(cond, timeout=30.0, step=0.1):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out")


# ------------------------------------------------------------------------------- static app


def test_index_and_headers(client):
    status, h, body = client.call("GET", "/")
    assert status == 200 and h["content-type"].startswith("text/html") and b"ReplayMaster" in body
    assert h["x-content-type-options"] == "nosniff" and h["referrer-policy"] == "no-referrer"
    csp = h["content-security-policy"]
    assert (
        "default-src 'self'" in csp
        and "frame-ancestors 'none'" in csp
        and "script-src" not in csp.replace("default-src", "")
    )


@pytest.mark.parametrize(
    "path, ctype",
    [
        ("/css/tokens.css", "text/css"),
        ("/js/main.js", "text/javascript"),
        ("/js/views/replay.js", "text/javascript"),
        ("/fonts/inter-latin-500-normal.woff2", "font/woff2"),
        ("/favicon.svg", "image/svg+xml"),
        ("/fonts/OFL.txt", "text/plain"),
    ],
)
def test_static_assets_have_correct_types(client, path, ctype):
    status, h, body = client.call("GET", path)
    assert status == 200 and h["content-type"].startswith(ctype) and body


def test_static_etag_gives_304(client):
    _, h, _ = client.call("GET", "/css/base.css")
    status, _h2, body = client.call("GET", "/css/base.css", headers={"If-None-Match": h["etag"]})
    assert status == 304 and body == b""
    assert client.call("GET", "/css/base.css", headers={"If-None-Match": '"stale"'})[0] == 200


def test_head_requests(client):
    status, h, body = client.call("HEAD", "/")
    assert status == 200 and body == b"" and int(h["content-length"]) > 100


def test_unknown_paths_methods_and_traversal(client):
    assert client.get("/nope.css")[0] == 404
    assert client.get("/api/nope")[0] == 404
    status, body = client.json("POST", "/api/info", {})
    assert status == 405 and "not allowed" in body["error"]
    for evil in [
        "/..%2f..%2f..%2fetc%2fpasswd",
        "/%2e%2e/%2e%2e/etc/passwd",
        "/js/..%2f..%2f..%2f..%2fetc/passwd",
        "/css/",
    ]:
        assert client.call("GET", evil)[0] == 404


def test_every_file_the_page_loads_exists_and_is_served(client):
    html = client.call("GET", "/")[2].decode()
    import re

    refs = re.findall(r'(?:src|href)="(/[^"]+)"', html)
    assert "/js/main.js" in refs and "/css/views.css" in refs
    for ref in refs:
        assert client.call("GET", ref)[0] == 200, ref


# ------------------------------------------------------------------------------- settings API


def test_info_prefs_and_tunables(client, tmp_path):
    status, info = client.get("/api/info")
    assert (
        status == 200
        and info["name"] == "ReplayMaster"
        and info["secured"] is False
        and "opencv" in info
    )
    status, prefs = client.get("/api/prefs")
    assert prefs["start"]["source"] == "demo" and prefs["sessions_dir"].endswith("sessions")
    status, prefs = client.json(
        "PUT", "/api/prefs", {"start": {"mode": "2d"}, "sessions_dir": str(tmp_path / "elsewhere")}
    )
    assert (
        status == 200
        and prefs["start"]["mode"] == "2d"
        and prefs["sessions_dir"] == str(tmp_path / "elsewhere")
    )
    status, err = client.json("PUT", "/api/prefs", {"start": {"mode": "9d"}})
    assert status == 400 and "mode must" in err["error"]

    status, t = client.json(
        "PUT", "/api/tunables", {"values": {"fusion.epipolar_max_dist_m": 0.35}}
    )
    row = next(x for x in t["tunables"] if x["key"] == "fusion.epipolar_max_dist_m")
    assert status == 200 and row["value"] == 0.35 and row["modified"] and row["default"] == 0.5
    assert client.get("/api/tunables")[1]["tunables"] == t["tunables"]
    status, err = client.json("PUT", "/api/tunables", {"values": {"fusion.min_views": 1}})
    assert status == 400 and "between" in err["error"]
    status, t = client.json(
        "PUT", "/api/tunables", {"values": {"fusion.epipolar_max_dist_m": None}}
    )
    assert not next(x for x in t["tunables"] if x["key"] == "fusion.epipolar_max_dist_m")[
        "modified"
    ]
    assert client.json("PUT", "/api/tunables", {"values": [1]})[0] == 400


# ------------------------------------------------------------------------------- request hardening


def test_host_header_must_name_this_machine(client):
    assert client.call("GET", "/api/info", headers={"Host": "localhost:1234"})[0] == 200
    assert client.call("GET", "/api/info", headers={"Host": "[::1]:1234"})[0] == 200
    for evil in [
        "evil.example.com",
        "evil.example.com:80",
        "192.168.1.9:8765",
        "localhost.evil.com",
    ]:
        status, body = client.json("GET", "/api/info", headers={"Host": evil})
        assert status == 403 and "Host" in body["error"], evil


def test_cross_site_and_malformed_posts_are_refused(server, client):
    host = f"127.0.0.1:{server.port}"
    assert (
        client.json("POST", "/api/session/dismiss", {}, headers={"Origin": "http://evil.example"})[
            0
        ]
        == 403
    )
    assert (
        client.json("POST", "/api/session/dismiss", {}, headers={"Origin": f"http://{host}"})[0]
        == 200
    )
    assert (
        client.json("POST", "/api/session/dismiss", {})[0] == 200
    )  # no Origin: not a browser page
    status, body = client.json(
        "POST", "/api/session/dismiss", raw_body=b'{"a":1}', headers={"Content-Type": "text/plain"}
    )
    assert status == 415
    status, body = client.json(
        "POST",
        "/api/session/dismiss",
        raw_body=b"{nope",
        headers={"Content-Type": "application/json"},
    )
    assert status == 400 and "invalid JSON" in body["error"]
    status, body = client.json(
        "POST",
        "/api/session/dismiss",
        raw_body=b"[1]",
        headers={"Content-Type": "application/json"},
    )
    assert status == 400 and "JSON object" in body["error"]


def test_oversized_bodies_are_refused(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    conn.putrequest("POST", "/api/prefs")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(5_000_000))
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 413
    conn.close()


def test_token_protects_a_network_facing_server(tmp_path):
    srv = GuiServer(port=0, token="s3cret", prefs=PrefsStore(tmp_path / "g.json", tmp_path / "s"))
    srv.start()
    try:
        assert srv.url.endswith("/?token=s3cret")
        c = Client(srv)
        status, body = c.json("GET", "/api/info")
        assert status == 401 and "token" in body["error"]
        assert c.call("GET", "/")[0] == 401 and c.call("GET", "/js/main.js")[0] == 401
        assert c.call("GET", "/?token=wrong")[0] == 401
        status, h, _ = c.call("GET", "/?token=s3cret")
        cookie = h["set-cookie"]
        assert (
            status == 302
            and h["location"] == "/"
            and "HttpOnly" in cookie
            and "SameSite=Strict" in cookie
        )
        sent = cookie.split(";")[0]
        assert c.call("GET", "/api/info", headers={"Cookie": sent})[0] == 200
        assert c.call("GET", "/", headers={"Cookie": sent})[0] == 200
        assert c.call("GET", "/api/info", headers={"Cookie": "rm_token=wrong"})[0] == 401
        assert c.call("GET", "/api/info", headers={"Cookie": "other=1; " + sent})[0] == 200
    finally:
        srv.stop()


def test_host_policy_depends_on_the_bind_address(tmp_path):
    prefs = PrefsStore(tmp_path / "g.json", tmp_path / "s")
    local = GuiApp(prefs=prefs, bind_host="127.0.0.1")
    lan = GuiApp(prefs=prefs, bind_host="0.0.0.0", token="t", extra_hosts=("sports-pc",))
    try:
        for ok in ["localhost:8765", "127.0.0.1:8765", "[::1]:8765"]:
            assert local.host_ok(ok) and lan.host_ok(ok)
        assert (
            not local.host_ok("192.168.1.20:8765")
            and lan.host_ok("192.168.1.20:8765")
            and lan.host_ok("[fe80::1]:8765")
        )
        assert lan.host_ok("sports-pc:8765") and not local.host_ok("sports-pc:8765")
        assert not lan.host_ok("evil.example.com") and not lan.host_ok(None) and not lan.host_ok("")
        assert (
            lan.token_ok("a=1; rm_token=t", None)
            and lan.token_ok(None, "t")
            and not lan.token_ok("rm_token=x", "y")
        )
        assert local.token_ok(None, None)  # no token configured
    finally:
        local.close()
        lan.close()


def test_stopping_releases_the_port(tmp_path):
    srv = GuiServer(port=0, prefs=PrefsStore(tmp_path / "g.json", tmp_path / "s"))
    port = srv.port
    srv.start()
    srv.stop()
    s = socket.socket()
    s.bind(("127.0.0.1", port))  # would fail with "address in use" if the listener leaked
    s.close()


# ------------------------------------------------------------------------------- cameras


def _fake_devices(monkeypatch):
    devs = [
        CaptureDevice("/dev/video0", "Fake Cam", "uvcvideo", "usb-1", True),
        CaptureDevice(
            "/dev/video5",
            "",
            "",
            "",
            False,
            False,
            error="permission denied (add your user to the 'video' group)",
        ),
    ]
    monkeypatch.setattr(
        "sportstrack.gui.app.list_capture_devices",
        lambda include_unusable=False: devs if include_unusable else devs[:1],
    )
    return devs


def test_device_listing_probe_and_snapshot(client, monkeypatch):
    _fake_devices(monkeypatch)
    status, body = client.get("/api/devices")
    assert (
        status == 200
        and [d["path"] for d in body["devices"]] == ["/dev/video0", "/dev/video5"]
        and body["busy"] is False
    )
    assert body["devices"][1]["error"].startswith("permission denied")

    monkeypatch.setattr(
        "sportstrack.gui.app.probe_source",
        lambda spec, settings, seconds=1.0: ProbeResult(True, (1280, 720), 30.0, 29.8),
    )
    status, probe = client.json("POST", "/api/devices/probe", {"path": "/dev/video0"})
    assert probe == {"ok": True, "width": 1280, "height": 720, "fps": 29.8, "error": None}
    assert (
        client.json("POST", "/api/devices/probe", {"path": "/etc/passwd"})[0] == 404
    )  # only real capture nodes
    assert client.json("POST", "/api/devices/probe", {"path": "/dev/video5"})[0] == 404

    class Grabber:
        def __init__(self, spec, settings):
            self.opened = False

        def open(self):
            self.opened = True

        def read(self):
            return np.full((48, 64, 3), 120, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr("sportstrack.gui.app.CvGrabber", Grabber)
    status, h, data = client.call("GET", "/api/devices/snapshot.jpg?path=%2Fdev%2Fvideo0")
    assert status == 200 and h["content-type"] == "image/jpeg"
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape == (48, 64, 3)

    class Dead(Grabber):
        def open(self):
            raise RuntimeError("device busy")

    monkeypatch.setattr("sportstrack.gui.app.CvGrabber", Dead)
    status, body = client.json("GET", "/api/devices/snapshot.jpg?path=%2Fdev%2Fvideo0")
    assert status == 503 and "device busy" in body["error"]
    assert client.get("/api/devices/snapshot.jpg?path=%2Fetc%2Fpasswd")[0] == 404


def test_rig_validation(client, tmp_path):
    scene = SyntheticScene(n_cameras=2, n_frames=5)
    entries = []
    for cid, cam in scene.cameras.items():
        cam.save(tmp_path / f"{cid}.json")
        entries.append(
            {
                "id": cid,
                "device": "/dev/video0" if cid == "cam1" else "1",
                "calibration": f"{cid}.json",
            }
        )
    good = tmp_path / "rig.yaml"
    good.write_text(yaml.safe_dump({"cameras": entries}))
    _status, r = client.json("POST", "/api/rig/validate", {"path": str(good)})
    assert r["ok"] and r["mode"] == "3d" and [c["id"] for c in r["cameras"]] == ["cam1", "cam2"]
    assert (
        r["cameras"][0]["calibration_ok"]
        and r["cameras"][0]["image_size"] == [640, 360]
        and r["cameras"][0]["focal_px"] > 100
    )

    (tmp_path / "bad_cal.json").write_text("{}")
    entries[1]["calibration"] = "bad_cal.json"
    (tmp_path / "rig_bad.yaml").write_text(yaml.safe_dump({"cameras": entries}))
    r = client.json("POST", "/api/rig/validate", {"path": str(tmp_path / "rig_bad.yaml")})[1]
    assert r["ok"] and r["mode"] == "2d" and r["cameras"][1]["calibration_ok"] is False

    for e in entries:
        del e["calibration"]
    (tmp_path / "rig_2d.yaml").write_text(yaml.safe_dump({"cameras": entries}))
    assert (
        client.json("POST", "/api/rig/validate", {"path": str(tmp_path / "rig_2d.yaml")})[1]["mode"]
        == "2d"
    )

    r = client.json("POST", "/api/rig/validate", {"path": str(tmp_path / "missing.yaml")})[1]
    assert not r["ok"] and r["error"]
    r = client.json("POST", "/api/rig/validate", {"path": "/etc/passwd"})[1]
    assert not r["ok"] and ".yaml" in r["error"]  # only YAML rig files are read


# ------------------------------------------------------------------------------- live session lifecycle


def test_full_session_lifecycle_over_http(client, server, tmp_path):
    assert (
        client.get("/api/session")[1]["state"] == "idle"
        and client.get("/api/sessions")[1]["sessions"] == []
    )
    status, st = client.json(
        "POST",
        "/api/session/start",
        {"source": "demo", "demo_cameras": 2, "demo_players": 2, "record_overlay": True},
    )
    assert status == 202 and st["state"] in ("starting", "live")

    st = wait_for(
        lambda: (s := client.get("/api/session")[1])["state"] == "live" and s["frames"] > 20 and s
    )
    assert st["mode"] == "3d" and set(st["cameras"]) == {"cam1", "cam2"} and st["fps"] > 3
    assert all(c["status"] == "online" and c["size"] == [640, 360] for c in st["cameras"].values())
    assert {p["id"] for p in st["players"]} == {1, 2} and all(
        p["color"].startswith("#") for p in st["players"]
    )
    assert st["record_available"] and st["id"]

    # the live picture
    status, h, jpg = client.call("GET", "/live.jpg")
    assert (
        status == 200
        and cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 1280
    )
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    conn.request("GET", "/live.mjpg")
    resp = conn.getresponse()
    assert resp.status == 200 and resp.getheader("Content-Type").startswith(
        "multipart/x-mixed-replace"
    )
    assert resp.read(2000).startswith(b"--frame")
    conn.close()

    # the session shows up in the library as live, and cannot be analysed yet
    live_id = st["id"]
    listing = client.get("/api/sessions")[1]["sessions"]
    assert [(s["id"], s["live"]) for s in listing] == [(live_id, True)]
    assert client.get(f"/api/sessions/{live_id}/analysis")[1]["status"] == "error"

    # one session at a time; the cameras are busy
    status, err = client.json("POST", "/api/session/start", {"source": "demo"})
    assert status == 409 and "already running" in err["error"]
    _fake_devices_busy = client.get("/api/devices")[1]
    assert _fake_devices_busy["busy"] is True

    # recording toggle
    assert client.json("POST", "/api/session/record", {"on": True})[1]["recording"] is True
    time.sleep(0.7)
    assert client.json("POST", "/api/session/record", {"on": False})[1]["recording"] is False
    assert client.json("POST", "/api/session/record", {"on": "yes"})[0] == 400

    # one camera at full size: validated, and shown in the status
    assert client.json("POST", "/api/session/focus", {"camera": 3})[0] == 400
    status, st = client.json("POST", "/api/session/focus", {"camera": None})
    assert status == 200 and st["focus"] is None

    status, st = client.json("POST", "/api/session/stop")
    assert status == 200 and st["state"] == "idle" and st["last_session_id"] == live_id
    assert client.json("POST", "/api/session/record", {"on": True})[0] == 409  # nothing to record
    assert client.json("POST", "/api/session/focus", {"camera": None})[0] == 409
    assert client.get("/live.jpg")[0] == 503  # the picture is gone with the session

    # now it is a finished session in the library
    (item,) = client.get("/api/sessions")[1]["sessions"]
    assert (
        item["id"] == live_id
        and not item["live"]
        and item["closed_cleanly"]
        and item["mode"] == "3d"
        and item["videos"]
    )
    detail = client.get(f"/api/sessions/{live_id}")[1]
    assert detail["recordings"] and detail["config"]["live"]["record_overlay"] is True
    an = client.get(f"/api/sessions/{live_id}/analysis")[1]
    assert (
        an["status"] == "done"
        and set(an["analysis"]["players"]) == {"1", "2"}
        and "index" not in an["analysis"]
    )
    start = an["analysis"]["recordings"][0]["start_s"]
    mid = an["analysis"]["t_start"] + an["analysis"]["duration_s"] / 2
    frame = client.get(f"/api/sessions/{live_id}/frame?t={mid}")[1]["frame"]
    assert abs(frame["timestamp_s"] - mid) < 0.1 and len(frame["players"]) >= 1
    status, h, jpg = client.call(
        "GET", f"/api/sessions/{live_id}/video.jpg?t={max(mid, start + 0.2)}&w=400&q=70"
    )
    assert (
        status == 200
        and cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 400
    )
    assert client.call("GET", f"/api/sessions/{live_id}/video.jpg?t=99999")[0] == 404
    assert client.call("GET", f"/api/sessions/{live_id}/video.jpg")[0] == 400  # t is required
    assert client.call("GET", f"/api/sessions/{live_id}/video.jpg?t=abc")[0] == 400
    assert client.call("GET", f"/api/sessions/{live_id}/thumb.jpg")[0] == 200

    status, h, body = client.call("GET", f"/api/sessions/{live_id}/files/tracking.jsonl")
    assert (
        status == 200
        and h["content-type"] == "application/x-ndjson"
        and "attachment" in h["content-disposition"]
    )
    assert json.loads(body.splitlines()[0])["format"] == "sportstrack-tracking-log"
    assert client.call("GET", f"/api/sessions/{live_id}/files/summary.json")[0] == 200
    assert (
        client.call("GET", f"/api/sessions/{live_id}/export.zip")[1]["content-type"]
        == "application/zip"
    )
    for evil in [
        f"/api/sessions/{live_id}/files/..%2f..%2fgui.json",
        "/api/sessions/..%2f..%2f/analysis",
        f"/api/sessions/{live_id}/files/nope.txt",
        "/api/sessions/does_not_exist",
    ]:
        assert client.call("GET", evil)[0] == 404, evil


def test_a_large_session_file_is_streamed_exactly_and_head_sends_no_body(client, tmp_path):
    session = tmp_path / "sessions" / "20261130_120000"
    session.mkdir(parents=True)
    (session / "tracking.jsonl").write_text("{}\n")
    # more than two of the 1 MiB pieces it is sent in
    payload = np.random.default_rng(0).integers(0, 256, (5 << 20) // 2 + 123, np.uint8).tobytes()
    (session / "overlay.mp4").write_bytes(payload)
    url = "/api/sessions/20261130_120000/files/overlay.mp4"
    status, h, body = client.call("GET", url)
    assert status == 200 and body == payload and int(h["content-length"]) == len(payload)
    assert h["x-content-type-options"] == "nosniff" and "attachment" in h["content-disposition"]
    status, h, body = client.call("HEAD", url)
    assert status == 200 and body == b"" and int(h["content-length"]) == len(payload)


def test_start_validation_errors(client, tmp_path):
    for body, message in [
        ({"source": "carrier-pigeon"}, "source must"),
        ({"source": "devices", "devices": []}, "at least one camera"),
        ({"source": "rig", "rig": str(tmp_path / "nope.yaml")}, "rig file not found"),
        ({"flavour": "mint"}, "unknown start options"),
        ({"demo_cameras": 99}, "demo_cameras"),
    ]:
        status, err = client.json("POST", "/api/session/start", body)
        assert status == 400 and message in err["error"], (body, err)
    assert client.get("/api/session")[1]["state"] == "idle"


def test_a_session_that_cannot_start_reports_why_and_can_be_dismissed(tmp_path):
    class Refusing(LiveSession):
        def run(self):
            raise LiveStartError("no video capture devices found. Plug in a camera.")

    srv = GuiServer(
        port=0, prefs=PrefsStore(tmp_path / "g.json", tmp_path / "s"), session_cls=Refusing
    )
    srv.start()
    try:
        c = Client(srv)
        c.json("POST", "/api/session/start", {"source": "demo"})
        st = wait_for(lambda: (s := c.get("/api/session")[1])["state"] == "error" and s)
        assert "no video capture devices" in st["error"]
        assert (
            c.json("POST", "/api/session/start", {"source": "demo"})[0] == 202
        )  # can simply try again
        wait_for(lambda: c.get("/api/session")[1]["state"] == "error")
        st = c.json("POST", "/api/session/dismiss", {})[1]
        assert st["state"] == "idle" and st["error"] is None
    finally:
        srv.stop()


def test_saved_tracking_parameters_reach_the_session(client, server):
    client.json(
        "PUT", "/api/tunables", {"values": {"live.mosaic_tile_width": 320, "runtime.workers": 2}}
    )
    client.json(
        "POST",
        "/api/session/start",
        {"source": "demo", "demo_cameras": 2, "demo_players": 1, "record_overlay": False},
    )
    wait_for(lambda: (s := client.get("/api/session")[1])["state"] == "live" and s["frames"] > 5)
    jpg = client.call("GET", "/live.jpg")[2]
    assert (
        cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 640
    )  # two 320-wide tiles
    st = client.json("POST", "/api/session/stop")[1]
    detail = client.get(f"/api/sessions/{st['last_session_id']}")[1]
    assert detail["config"]["runtime"]["workers"] == 2 and detail["videos"] == []


def test_static_dir_is_inside_the_package():
    assert STATIC_DIR.is_dir() and (STATIC_DIR / "index.html").is_file()
    assert urllib.parse.quote("a b") == "a%20b"  # (keeps the urllib import honest)

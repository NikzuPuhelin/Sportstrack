"""The ComfyUI bridge, against a stand-in server that speaks the endpoints of ComfyUI over real HTTP."""

import email
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from sportstrack.aivideo.engines.base import ClipJob, EngineError
from sportstrack.aivideo.engines.comfy import (
    ComfyClient,
    ComfyEngine,
    ComfyError,
    check_workflow,
    fill_workflow,
    find_video_outputs,
    load_workflow,
    placeholders_in,
)
from sportstrack.aivideo.motion import reference_strength
from sportstrack.aivideo.pack import PackOptions, build_pack
from sportstrack.aivideo.runner import RunError, run_pack

from .aivideo_helpers import two_people, write_2d_log, write_footage

WORKFLOW = {
    "1": {"class_type": "LoadVideo", "inputs": {"file": "{pose}"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "{prompt}, 4k", "clip": ["9", 1]}},
    "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "{negative}", "clip": ["9", 1]}},
    "4": {
        "class_type": "KSampler",
        "inputs": {
            "seed": "{seed}",
            "steps": 20,
            "cfg": 5.0,
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["5", 0],
        },
    },
    "5": {
        "class_type": "EmptyLatentVideo",
        "inputs": {"width": "{width}", "height": "{height}", "length": "{frames}"},
    },
    "6": {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["1", 0],
            "fps": "{fps}",
            "filename_prefix": "sportstrack/out",
            "dynamic": "{a|b}",
        },
    },
}
KNOWN_NODES = {
    "LoadVideo",
    "LoadImage",
    "CLIPTextEncode",
    "KSampler",
    "EmptyLatentVideo",
    "SaveVideo",
}


class FakeComfy:
    """A ComfyUI that 'runs' a workflow by re-encoding the video it was told to load, larger and one frame longer."""

    def __init__(self, tmp_path):
        self.dir = tmp_path / "comfy"
        self.dir.mkdir()
        self.uploads, self.prompts, self.interrupted = {}, [], 0
        self.history_polls, self.fail, self.node_errors, self.outputs_key, self.no_video = (
            0,
            None,
            None,
            "images",
            False,
        )
        self.known, self.polls_seen, self.tokens_seen = set(KNOWN_NODES), {}, []
        self.entries = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, payload, ctype="application/json"):
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                url = urlparse(self.path)
                outer.tokens_seen.append(self.headers.get("Authorization"))
                if url.path == "/system_stats":
                    return self._send(
                        200,
                        {
                            "system": {},
                            "devices": [
                                {
                                    "name": "cuda:0 NVIDIA GeForce RTX 3060 : cudaMallocAsync",
                                    "type": "cuda",
                                    "vram_total": 12 * 2**30,
                                    "vram_free": 10 * 2**30,
                                }
                            ],
                        },
                    )
                if url.path == "/object_info":
                    return self._send(200, {k: {} for k in outer.known})
                if url.path.startswith("/history/"):
                    pid = url.path.rsplit("/", 1)[1]
                    outer.polls_seen[pid] = outer.polls_seen.get(pid, 0) + 1
                    if outer.polls_seen[pid] <= outer.history_polls or pid not in outer.entries:
                        return self._send(200, {})
                    return self._send(200, {pid: outer.entries[pid]})
                if url.path == "/view":
                    q = parse_qs(url.query)
                    f = outer.dir / q["type"][0] / q["subfolder"][0] / q["filename"][0]
                    if not f.is_file():
                        return self._send(404, {"error": "no such file"})
                    return self._send(200, f.read_bytes(), "video/mp4")
                return self._send(404, {"error": "nope"})

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.tokens_seen.append(self.headers.get("Authorization"))
                if self.path == "/upload/image":
                    msg = email.message_from_bytes(
                        b"Content-Type: "
                        + self.headers["Content-Type"].encode()
                        + b"\r\n\r\n"
                        + body
                    )
                    fields = {}
                    for part in msg.get_payload():
                        name = part.get_param("name", header="content-disposition")
                        fields[name] = (part.get_payload(decode=True), part.get_filename())
                    sub = fields["subfolder"][0].decode()
                    fname = fields["image"][1]
                    outer.uploads[f"{sub}/{fname}"] = fields["image"][0]
                    target = outer.dir / "input" / sub
                    target.mkdir(parents=True, exist_ok=True)
                    (target / fname).write_bytes(fields["image"][0])
                    return self._send(200, {"name": fname, "subfolder": sub, "type": "input"})
                if self.path == "/prompt":
                    wf = json.loads(body)["prompt"]
                    outer.prompts.append(wf)
                    if outer.node_errors:
                        return self._send(
                            400,
                            {
                                "error": {
                                    "type": "prompt_outputs_failed_validation",
                                    "message": "Prompt outputs failed validation",
                                },
                                "node_errors": outer.node_errors,
                            },
                        )
                    pid = f"p{len(outer.prompts)}"
                    outer.entries[pid] = outer._run(wf)
                    return self._send(
                        200, {"prompt_id": pid, "number": len(outer.prompts), "node_errors": {}}
                    )
                if self.path == "/interrupt":
                    outer.interrupted += 1
                    return self._send(200, {})
                return self._send(404, {"error": "nope"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _run(self, wf):
        if self.fail:
            return {
                "status": {
                    "status_str": "error",
                    "completed": False,
                    "messages": [
                        [
                            "execution_error",
                            {
                                "node_id": "4",
                                "node_type": "KSampler",
                                "exception_message": self.fail,
                            },
                        ]
                    ],
                },
                "outputs": {},
            }
        if self.no_video:
            return {
                "status": {"status_str": "success", "completed": True, "messages": []},
                "outputs": {
                    "6": {"images": [{"filename": "x.png", "subfolder": "", "type": "output"}]}
                },
            }
        src = wf["1"]["inputs"]["file"]
        cap = cv2.VideoCapture(str(self.dir / "input" / src))
        frames = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2)))
        frames.append(frames[-1])
        out = self.dir / "output" / "sportstrack"
        out.mkdir(parents=True, exist_ok=True)
        name = f"out_{len(self.prompts):05d}.mp4"
        vw = cv2.VideoWriter(
            str(out / name),
            cv2.VideoWriter_fourcc(*"mp4v"),
            8.0,
            (frames[0].shape[1], frames[0].shape[0]),
        )
        for f in frames:
            vw.write(f)
        vw.release()
        entry = {"filename": name, "subfolder": "sportstrack", "type": "output"}
        return {
            "status": {"status_str": "success", "completed": True, "messages": []},
            "outputs": {"6": {self.outputs_key: [entry], "animated": [True]}},
        }

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def comfy(tmp_path):
    server = FakeComfy(tmp_path)
    yield server
    server.close()


def write_workflow(tmp_path, wf=WORKFLOW):
    p = tmp_path / "wf.json"
    p.write_text(json.dumps(wf))
    return p


def control_video(path, size=(160, 96), n=9):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, size)
    for i in range(n):
        img = np.full((size[1], size[0], 3), 40 + 10 * i, np.uint8)
        img[:, : size[0] // 2] = 200 - 10 * i
        vw.write(img)
    vw.release()
    return path


def job(tmp_path, name="clip_000", controls=("pose",), with_first=False):
    clip = tmp_path / "pack" / "clips" / name
    clip.mkdir(parents=True, exist_ok=True)
    vids = {c: control_video(clip / f"{c}.mp4") for c in controls}
    first = None
    if with_first:
        first = clip / "first_frame.png"
        cv2.imwrite(str(first), np.full((20, 20, 3), 99, np.uint8))
    values = {
        "clip_dir": str(clip), "index": "3", "seed": "1237", "frames": "9", "fps": "8", "width": "160", "height": "96", "prompt": "two players",
        "negative": "blurry", "out": str(tmp_path / "gen.mp4"), "first_frame": str(first) if first else "", **{k: str(v) for k, v in vids.items()},
    }  # fmt: skip
    return ClipJob.from_values(values)


MANIFEST = {"output": {"controls": ["pose", "proxy"]}}


# ------------------------------------------------------------------------------- the workflow


def test_the_placeholders_of_a_workflow_are_found():
    found = placeholders_in(WORKFLOW)
    assert found == {
        "pose": 1,
        "prompt": 1,
        "negative": 1,
        "seed": 1,
        "width": 1,
        "height": 1,
        "frames": 1,
        "fps": 1,
    }
    assert "a|b" not in found  # {a|b} is ComfyUI's, not a word-shaped placeholder


def test_a_workflow_is_filled_in_with_the_values_of_the_clip_keeping_their_types():
    texts = {"prompt": "two players", "negative": "blurry"}
    numbers = {"seed": 1237, "frames": 9, "width": 160, "height": 96, "fps": 8.0, "index": 3}
    filled = fill_workflow(WORKFLOW, texts, numbers, {"pose": "sportstrack/p.mp4"})
    assert filled["1"]["inputs"]["file"] == "sportstrack/p.mp4"
    assert filled["2"]["inputs"]["text"] == "two players, 4k" and filled["2"]["inputs"]["clip"] == [
        "9",
        1,
    ]  # a link is left alone
    assert (
        filled["4"]["inputs"]["seed"] == 1237
        and isinstance(filled["4"]["inputs"]["seed"], int)
        and filled["4"]["inputs"]["steps"] == 20
    )
    assert (filled["5"]["inputs"]["width"], filled["5"]["inputs"]["length"]) == (160, 9)
    assert filled["6"]["inputs"]["fps"] == 8.0 and isinstance(filled["6"]["inputs"]["fps"], float)
    assert filled["6"]["inputs"]["dynamic"] == "{a|b}"  # ComfyUI's own dynamic prompts are not ours
    assert WORKFLOW["4"]["inputs"]["seed"] == "{seed}"  # the workflow itself is not changed


def test_a_placeholder_without_a_value_is_an_error_that_names_it():
    with pytest.raises(ComfyError, match=r"uses \{pose\} but this clip has nothing"):
        fill_workflow(
            WORKFLOW,
            {"prompt": "x", "negative": "y"},
            {"seed": 1, "frames": 1, "width": 1, "height": 1, "fps": 1.0},
            {},
        )


def test_a_workflow_must_be_in_api_format(tmp_path):
    assert load_workflow(write_workflow(tmp_path))["4"]["class_type"] == "KSampler"
    ui_format = tmp_path / "ui.json"
    ui_format.write_text(json.dumps({"nodes": [{"id": 1, "type": "KSampler"}], "links": []}))
    with pytest.raises(ComfyError, match=r"not a workflow in API format.*Save \(API Format\)"):
        load_workflow(ui_format)
    (tmp_path / "bad.json").write_text("{nope")
    with pytest.raises(ComfyError, match="cannot read the workflow"):
        load_workflow(tmp_path / "bad.json")
    with pytest.raises(ComfyError, match="cannot read the workflow"):
        load_workflow(tmp_path / "missing.json")


def test_the_video_a_workflow_wrote_is_found_whatever_the_node_calls_its_output():
    entry = {
        "outputs": {
            "12": {
                "gifs": [{"filename": "a.mp4", "subfolder": "", "type": "output"}],
                "images": [{"filename": "preview.png"}],
            },
            "6": {
                "images": [{"filename": "b.webm", "subfolder": "x", "type": "output"}],
                "animated": [True],
            },
            "7": {"text": ["hello"]},
        }
    }
    assert [(n, it["filename"]) for n, it in find_video_outputs(entry)] == [
        ("6", "b.webm"),
        ("12", "a.mp4"),
    ]  # in node order, videos only
    assert (
        find_video_outputs({}) == []
        and find_video_outputs({"outputs": {"1": {"images": [{"filename": "p.png"}]}}}) == []
    )


def test_a_workflow_can_be_checked_before_a_run_with_or_without_the_server(comfy):
    offline = check_workflow(WORKFLOW)
    assert (
        offline["files_needed"] == ["pose"]
        and offline["unknown_placeholders"] == []
        and offline["problems"] == []
    )
    assert "devices" not in offline and offline["class_types"][0] == "CLIPTextEncode"
    comfy.known.discard("EmptyLatentVideo")
    online = check_workflow(WORKFLOW, ComfyClient(comfy.url))
    assert (
        online["devices"][0]["name"].endswith("NVIDIA GeForce RTX 3060 : cudaMallocAsync")
        and online["devices"][0]["vram_gb"] == 12.0
    )
    assert (
        online["missing_nodes"] == ["EmptyLatentVideo"] and "custom nodes" in online["problems"][0]
    )
    static = {"1": {"class_type": "KSampler", "inputs": {"seed": 5}}}
    assert "no placeholder at all" in check_workflow(static)["problems"][0]


# ------------------------------------------------------------------------------- the server


def test_files_go_up_and_come_back_with_the_name_the_server_gave_them(comfy, tmp_path):
    client = ComfyClient(comfy.url)
    src = control_video(tmp_path / "a.mp4")
    assert client.upload(src, "pack_clip_pose.mp4") == "sportstrack/pack_clip_pose.mp4"
    assert comfy.uploads["sportstrack/pack_clip_pose.mp4"] == src.read_bytes()


def test_a_server_that_is_not_there_is_said_to_be_not_there():
    with pytest.raises(
        ComfyError, match=r"cannot reach the ComfyUI server at http://127.0.0.1:1.*is it running"
    ):
        ComfyClient("http://127.0.0.1:1", timeout=2).system_stats()


def test_a_rejected_workflow_is_explained_node_by_node(comfy):
    comfy.node_errors = {
        "4": {
            "class_type": "KSampler",
            "errors": [
                {
                    "message": "Value not in list",
                    "details": "scheduler: 'x' not in ['normal', 'karras']",
                }
            ],
        }
    }
    with pytest.raises(
        ComfyError,
        match=r"rejected the workflow: node 4 \(KSampler\): Value not in list \(scheduler: 'x' not in",
    ):
        ComfyClient(comfy.url).queue(WORKFLOW)


def test_a_token_is_sent_as_a_bearer(comfy):
    ComfyClient(comfy.url, token="s3cret").system_stats()
    assert comfy.tokens_seen[-1] == "Bearer s3cret"
    ComfyClient(comfy.url).system_stats()
    assert comfy.tokens_seen[-1] is None


# ------------------------------------------------------------------------------- the engine


def started(comfy, tmp_path, wf=WORKFLOW, lines=None, **kw):
    e = ComfyEngine(
        write_workflow(tmp_path, wf),
        server=comfy.url,
        poll_s=0.0,
        sleep=lambda s: None,
        progress=(lines.append if lines is not None else None),
        **kw,
    )
    e.start(MANIFEST)
    return e


def test_a_clip_goes_through_the_server_and_comes_back_as_a_video_of_the_packs_size(
    comfy, tmp_path
):
    lines = []
    e = started(comfy, tmp_path, lines=lines)
    assert any(
        "ComfyUI server GPU: cuda:0 NVIDIA GeForce RTX 3060" in x and "12.0 GB" in x for x in lines
    )
    assert "ComfyUI at http://127.0.0.1" in e.describe() and "RTX 3060" in e.describe()
    j = job(tmp_path)
    e.generate(j)
    sent = comfy.prompts[0]
    assert sent["1"]["inputs"]["file"].startswith("sportstrack/") and sent["1"]["inputs"][
        "file"
    ].endswith("_clip_000_pose.mp4")
    assert (
        sent["2"]["inputs"]["text"] == "two players, 4k"
        and sent["4"]["inputs"]["seed"] == 1237
        and sent["5"]["inputs"]["length"] == 9
    )
    cap = cv2.VideoCapture(str(j.out))
    assert (int(cap.get(3)), int(cap.get(4))) == (160, 96) and int(
        cap.get(7)
    ) == 10  # the server's 2x picture, scaled back
    cap.release()
    assert any("10 frames from node 6" in x for x in lines)


def test_a_slow_server_is_waited_for_and_a_stuck_one_is_interrupted(comfy, tmp_path):
    comfy.history_polls = 4
    sleeps = []
    e = ComfyEngine(write_workflow(tmp_path), server=comfy.url, poll_s=1.5, sleep=sleeps.append)
    e.start(MANIFEST)
    e.generate(job(tmp_path))
    assert sleeps == [1.5] * 4
    ticks = iter(range(0, 100000, 400))
    stuck = ComfyEngine(
        write_workflow(tmp_path),
        server=comfy.url,
        timeout_s=1000,
        sleep=lambda s: None,
        clock=lambda: next(ticks),
    )
    comfy.history_polls = 10**6
    stuck.start(MANIFEST)
    with pytest.raises(
        ComfyError, match=r"clip_001: ComfyUI did not finish in 1000 s \(interrupted\)"
    ):
        stuck.generate(job(tmp_path, "clip_001"))
    assert comfy.interrupted == 1


def test_what_the_server_says_when_a_node_fails_is_what_the_user_reads(comfy, tmp_path):
    comfy.fail = "CUDA out of memory. Tried to allocate 3.10 GiB"
    e = started(comfy, tmp_path)
    with pytest.raises(ComfyError) as err:
        e.generate(job(tmp_path))
    assert (
        "KSampler (node 4): CUDA out of memory" in str(err.value)
        and "lighter workflow" in str(err.value)
        and "smaller picture" in str(err.value)
    )
    comfy.fail = "something else"
    with pytest.raises(ComfyError, match=r"KSampler \(node 4\): something else$"):
        started(comfy, tmp_path).generate(job(tmp_path, "clip_002"))


def test_a_workflow_that_ends_without_a_video_says_how_to_fix_it(comfy, tmp_path):
    comfy.no_video = True
    with pytest.raises(
        ComfyError, match=r"wrote no video.*Save Video, VHS Video Combine.*--output-node"
    ):
        started(comfy, tmp_path).generate(job(tmp_path))
    comfy.no_video = False
    e = started(comfy, tmp_path, output_node="42")
    with pytest.raises(ComfyError, match="wrote no video"):
        e.generate(job(tmp_path, "clip_003"))  # node 42 wrote nothing: only node 6 did
    started(comfy, tmp_path, output_node="6").generate(job(tmp_path, "clip_004"))


def test_the_output_may_be_named_gifs_or_videos_too(comfy, tmp_path):
    for key in ("gifs", "videos"):
        comfy.outputs_key = key
        started(comfy, tmp_path).generate(job(tmp_path, f"clip_{key}"))


def test_a_workflow_that_needs_files_the_clip_does_not_have_is_refused_early_or_clearly(
    comfy, tmp_path
):
    wf = {**WORKFLOW, "7": {"class_type": "LoadImage", "inputs": {"image": "{first_frame}"}}}
    e = started(comfy, tmp_path, wf)
    with pytest.raises(
        ComfyError,
        match=r"uses \{first_frame\} and this clip has no such file \(make the pack with --video\)",
    ):
        e.generate(job(tmp_path))
    e.generate(job(tmp_path, "clip_005", with_first=True))
    assert comfy.prompts[-1]["7"]["inputs"]["image"].endswith("_clip_005_first_frame.png")
    needs_depth = {**WORKFLOW, "8": {"class_type": "LoadVideo", "inputs": {"file": "{depth}"}}}
    with pytest.raises(ComfyError, match=r"needs \{depth\} and the pack has only pose, proxy"):
        ComfyEngine(write_workflow(tmp_path, needs_depth), server=comfy.url).start(MANIFEST)


def test_a_workflow_with_nothing_to_fill_in_is_refused_and_missing_nodes_too(comfy, tmp_path):
    static = {"1": {"class_type": "KSampler", "inputs": {"seed": 5}}}
    with pytest.raises(ComfyError, match="no placeholder at all"):
        ComfyEngine(write_workflow(tmp_path, static), server=comfy.url).start(MANIFEST)
    comfy.known.discard("SaveVideo")
    with pytest.raises(ComfyError, match="no node of the types SaveVideo"):
        ComfyEngine(write_workflow(tmp_path), server=comfy.url).start(MANIFEST)


def test_an_engine_that_was_not_started_says_so(comfy, tmp_path):
    with pytest.raises(ComfyError, match="has not been started"):
        ComfyEngine(write_workflow(tmp_path), server=comfy.url).generate(job(tmp_path))
    assert isinstance(ComfyError("x"), EngineError)


# ------------------------------------------------------------------------------- run_pack with ComfyUI


def test_a_pack_is_made_by_a_comfyui_server_and_stitched(comfy, tmp_path):
    specs = two_people()
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    build_pack(
        log, tmp_path / "pack",
        PackOptions(model="generic", view="source", sport="football", frames=9, fps=8.0, size=(160, 96), overlap=0, video=video, max_clips=2, controls=("pose", "proxy")),
    )  # fmt: skip
    lines = []
    summary = run_pack(
        tmp_path / "pack",
        engine=ComfyEngine(
            write_workflow(tmp_path), server=comfy.url, poll_s=0.0, sleep=lambda s: None
        ),
        badge=None,
        progress=lines.append,
    )
    assert len(comfy.prompts) == 2 and summary["frames"] > 0 and "ComfyUI at" in summary["command"]
    assert [p["4"]["inputs"]["seed"] for p in comfy.prompts] == [1234, 1235]  # each clip's own seed
    assert comfy.prompts[0]["1"]["inputs"]["file"] != comfy.prompts[1]["1"]["inputs"]["file"]
    cap = cv2.VideoCapture(str(tmp_path / "pack" / "replay_ai.mp4"))
    assert (int(cap.get(3)), int(cap.get(4))) == (160, 96)
    cap.release()
    comfy.fail = "boom"
    with pytest.raises(RunError, match="clip_000: ComfyUI failed: KSampler \\(node 4\\): boom"):
        run_pack(
            tmp_path / "pack",
            engine=ComfyEngine(
                write_workflow(tmp_path), server=comfy.url, poll_s=0.0, sleep=lambda s: None
            ),
            badge=None,
            resume=False,
        )


# LTX-2.5 the ComfyUI way (quantised weights, LTX's own nodes): the prompt with the movement the tracking measured,
# the first frame put on the frame it shows, and the control strength from how well each clip was tracked
LTX_WORKFLOW = {
    **WORKFLOW,
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "{prompt} {movement}", "clip": ["9", 1]}},
    "7": {"class_type": "LoadImage", "inputs": {"image": "{first_frame}"}},
    "8": {"class_type": "LTXVAddGuide", "inputs": {"image": ["7", 0], "frame_idx": "{first_frame_index}", "strength": 1.0}},
    "10": {"class_type": "LoraLoaderModelOnly", "inputs": {"strength_model": "{strength}", "lora_name": "union.safetensors"}},
}  # fmt: skip


def test_an_ltx_workflow_gets_the_movement_the_first_frames_place_and_the_strength(comfy, tmp_path):
    comfy.known |= {"LTXVAddGuide", "LoraLoaderModelOnly"}
    specs = two_people(80)
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    build_pack(
        log, tmp_path / "pack",
        PackOptions(model="ltx-2.5", view="source", frames=17, size=(256, 128), overlap=10, video=video, max_clips=2),
    )  # fmt: skip
    run_pack(
        tmp_path / "pack",
        engine=ComfyEngine(
            write_workflow(tmp_path, LTX_WORKFLOW),
            server=comfy.url,
            poll_s=0.0,
            sleep=lambda s: None,
        ),
        badge=None,
    )
    clips = json.loads((tmp_path / "pack" / "manifest.json").read_text())["clips"]
    assert len(comfy.prompts) == len(clips) == 2
    for sent, clip in zip(comfy.prompts, clips, strict=True):
        motion = json.loads(
            (tmp_path / "pack" / "clips" / clip["name"] / "motion.json").read_text()
        )
        assert motion["sentences"]
        assert sent["2"]["inputs"]["text"] == clip["prompt"] + " " + " ".join(motion["sentences"])
        strength = sent["10"]["inputs"]["strength_model"]
        assert isinstance(strength, float) and strength == reference_strength(
            clip["suitability"]["score"]
        )
    # the footage's first frame is frame 0; the previous clip's last frame is the next clip's frame overlap - 1
    assert [p["8"]["inputs"]["frame_idx"] for p in comfy.prompts] == [0, 9]
    assert comfy.prompts[1]["7"]["inputs"]["image"].endswith("_clip_001_first_frame.png")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://host/", "127.0.0.1:8188", ""])
def test_the_client_only_talks_to_an_http_server(url):
    with pytest.raises(ComfyError, match="http:// or https://"):
        ComfyClient(url)
    assert ComfyClient("https://comfy.example:8443").base == "https://comfy.example:8443"

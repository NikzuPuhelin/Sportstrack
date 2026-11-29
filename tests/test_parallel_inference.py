"""Faster tracking: pictures of one size per batch, models that predict at the same time, a precision that
is measured instead of assumed, and frame sets inferred in parallel but finished in order."""

import threading
import time
from typing import ClassVar

import numpy as np
import pytest

from sportstrack.config import Config, EquipmentConfig, PoseConfig
from sportstrack.detection import EquipmentGroup, EquipmentView, PoseGroup, PoseView
from sportstrack.detection import runtime as rt
from sportstrack.detection.shared import ModelPool, shared_pool
from sportstrack.fanout import CameraFailureError
from sportstrack.live import Live2DPipeline, OutputHub
from sportstrack.types import CameraFrame, SyncedFrameSet

from .test_shared_detection import FakeModel, FakeTracker, Sink, group


def frame(cid, people, index=0, size=(8, 8)):
    return CameraFrame(cid, index, 0.0, np.full((size[1], size[0], 3), people, np.uint8))


class SlowModel(FakeModel):
    """A model that takes a while, and remembers how many predictions ran at the same time."""

    names: ClassVar[dict[int, str]] = {0: "person", 32: "sports ball"}
    active = 0
    peak = 0
    lock = threading.Lock()

    def __init__(self, delay=0.05, **kw):
        super().__init__(**kw)
        self.delay = delay

    def predict(self, images, **kw):
        cls = SlowModel
        with cls.lock:
            cls.active += 1
            cls.peak = max(cls.peak, cls.active)
        try:
            time.sleep(self.delay)
            return super().predict(images, **kw)
        finally:
            with cls.lock:
                cls.active -= 1


@pytest.fixture(autouse=True)
def _reset_peak():
    SlowModel.active = SlowModel.peak = 0


# ------------------------------------------------------------------------------- shapes


def test_pictures_of_different_sizes_are_never_batched_together():
    model = FakeModel()
    g = group(model)
    out = g.track_many(
        {
            "a": frame("a", 2, size=(16, 9)),
            "b": frame("b", 1, size=(8, 8)),
            "c": frame("c", 3, size=(16, 9)),
        }
    )
    assert sorted(model.calls) == [1, 2]  # the two 16x9 together, the 8x8 on its own
    assert [len(out[c]) for c in "abc"] == [2, 1, 3]  # every camera still gets its own result


def test_one_picture_that_cannot_be_predicted_costs_only_its_own_batch():
    model = FakeModel(fail_on={5})
    g = group(model)
    out = g.track_many({"a": frame("a", 2), "b": frame("b", 5), "c": frame("c", 1)})
    assert [len(out[c]) for c in "abc"] == [2, 0, 1]
    assert g.failures["b"] == 1 and g.failures["a"] == 0


# ------------------------------------------------------------------------------- replicas


def test_replicas_predict_at_the_same_time_and_a_single_model_one_at_a_time():
    def run(models):
        g = PoseGroup(
            PoseConfig(device="cpu"), model=ModelPool(models), tracker_factory=FakeTracker
        )
        SlowModel.peak = 0
        threads = [
            threading.Thread(target=g.infer_many, args=({f"c{i}": frame(f"c{i}", 1)},))
            for i in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return SlowModel.peak, g.replicas

    assert run([SlowModel() for _ in range(3)]) == (3, 3)  # three at a time, the fourth waits
    assert run([SlowModel()]) == (1, 1)


def test_infer_then_associate_is_what_track_many_does():
    a, b = group(FakeModel()), group(FakeModel())
    frames = {"x": frame("x", 2), "y": frame("y", 3)}
    one = a.track_many(frames)
    raw = b.infer_many(frames)
    assert set(raw) == {"x", "y"} and all(r is not None for r in raw.values())
    two = b.associate_many(frames, raw)
    assert {c: [(p.local_track_id, p.score) for p in ps] for c, ps in one.items()} == {
        c: [(p.local_track_id, p.score) for p in ps] for c, ps in two.items()
    }


def test_a_picture_that_could_not_be_predicted_is_counted_when_its_tracker_would_have_run():
    g = group(FakeModel(fail_on={9}))
    frames = {"x": frame("x", 9)}
    raw = g.infer_many(frames)
    assert raw == {"x": None}
    assert g.associate_many(frames, raw) == {"x": []} and g.failures["x"] == 1


def test_a_pool_hands_out_every_copy_and_grows_from_its_first():
    made = []
    pool = ModelPool(["m0"], grow=lambda: made.append(1) or f"m{len(made)}")
    pool.grow_to(3)
    pool.grow_to(2)  # never shrinks
    assert pool.size == 3
    with pool.lease() as a, pool.lease() as b:
        assert a != b
    assert pool.first() in {"m0", "m1", "m2"}


def test_pools_are_shared_by_every_group_of_the_same_weights(monkeypatch):
    from sportstrack.detection import shared

    shared.forget_models()
    monkeypatch.setitem(shared._MODELS, ("w.pt", "cpu"), (FakeModel(), threading.Lock()))
    try:
        a = shared_pool("w.pt", "cpu", 2)
        b = shared_pool("w.pt", "cpu", 3)
        assert a is b and a.size == 3
    finally:
        shared.forget_models()


# ------------------------------------------------------------------------------- precision


def test_a_cpu_with_amx_gets_bfloat16_without_any_measuring(monkeypatch):
    monkeypatch.setattr(rt, "cpu_bf16", lambda: "amx")
    rt._CHOICES.clear()

    def probe(which):
        raise AssertionError("an AMX CPU is not measured (it would only delay the start)")

    assert rt.choose_precision("auto", "cpu", probe, ("w", "cpu", 640)) == "bf16"
    rt._CHOICES.clear()


def test_a_cpu_with_only_avx512_bf16_is_measured_once_and_keeps_the_faster(monkeypatch):
    monkeypatch.setattr(rt, "cpu_bf16", lambda: "avx512")
    rt._CHOICES.clear()
    timings = {"fp32": 0.30, "bf16": 0.10}
    asked = []

    def probe(which):
        asked.append(which)
        return timings[which]

    assert rt.choose_precision("auto", "cpu", probe, ("w1", "cpu", 640)) == "bf16"
    assert rt.choose_precision("auto", "cpu", probe, ("w1", "cpu", 640)) == "bf16"
    assert asked == ["fp32", "bf16"]  # measured once, not again
    timings["bf16"] = 0.29  # not worth it: no real gain
    assert rt.choose_precision("auto", "cpu", probe, ("w2", "cpu", 640)) == "fp32"
    rt._CHOICES.clear()


def test_precision_can_be_told_and_is_float32_off_a_cpu(monkeypatch):
    monkeypatch.setattr(rt, "cpu_bf16", lambda: "avx512")
    rt._CHOICES.clear()

    def probe(which):
        raise AssertionError("must not be measured")

    assert rt.choose_precision("fp32", "cpu", probe, ("w3", "cpu", 640)) == "fp32"
    assert rt.choose_precision("bf16", "cpu", probe, ("w3", "cpu", 640)) == "bf16"
    assert (
        rt.choose_precision("auto", "cuda:0", probe, ("w4", "cuda:0", 640)) == "fp32"
    )  # GPU: half
    with pytest.raises(ValueError, match="precision must be"):
        rt.choose_precision("fp8", "cpu", probe, ("w5", "cpu", 640))
    rt._CHOICES.clear()


def test_a_cpu_without_bfloat16_units_is_never_even_timed(monkeypatch):
    monkeypatch.setattr(rt, "cpu_bf16", lambda: None)
    rt._CHOICES.clear()

    def probe(which):
        raise AssertionError("must not be measured")

    assert rt.choose_precision("auto", "cpu", probe, ("w", "cpu", 640)) == "fp32"
    rt._CHOICES.clear()


def test_a_failing_measurement_falls_back_to_float32(monkeypatch):
    monkeypatch.setattr(rt, "cpu_bf16", lambda: "avx512")
    rt._CHOICES.clear()

    def probe(which):
        raise RuntimeError("no bf16 kernels")

    assert rt.choose_precision("auto", "cpu", probe, ("w", "cpu", 640)) == "fp32"
    rt._CHOICES.clear()


def test_a_machine_that_cannot_run_bfloat16_carries_on_in_float32(monkeypatch):
    class Picky(FakeModel):
        def predict(self, images, **kw):

            if getattr(self, "bf16", False):
                raise RuntimeError("bf16 not supported")
            return super().predict(images, **kw)

    monkeypatch.setattr(rt, "cpu_bf16", lambda: "amx")
    rt._CHOICES.clear()
    model = Picky()
    # the model refuses while the context says bf16: stand in for the context, which needs torch
    monkeypatch.setattr(
        "sportstrack.detection.shared.inference_context",
        lambda precision, device: _Flag(model, precision == "bf16"),
    )
    g = PoseGroup(
        PoseConfig(device="cpu"), model=model, tracker_factory=FakeTracker, precision="bf16"
    )
    assert g.precision == "bf16"
    out = g.track_many({"a": frame("a", 2)})
    assert len(out["a"]) == 2 and g.precision == "fp32"  # it went on, in float32
    rt._CHOICES.clear()


class _Flag:
    """A stand-in for the autocast context: tells the fake model which precision it is called in."""

    def __init__(self, model, bf16):
        self.model, self.bf16 = model, bf16

    def __enter__(self):
        self.model.bf16 = self.bf16

    def __exit__(self, *exc):
        self.model.bf16 = False


def test_the_cpu_flags_are_read_from_proc_cpuinfo(tmp_path, monkeypatch):
    import builtins

    real_open = builtins.open
    for flags, want in (("fpu avx2 amx_bf16 amx_tile", True), ("fpu avx2 avx512f", False)):
        info = tmp_path / "cpuinfo"
        info.write_text(f"processor : 0\nflags : {flags}\n")
        monkeypatch.setattr(
            builtins,
            "open",
            lambda p, *a, _i=info, **k: real_open(_i if p == "/proc/cpuinfo" else p, *a, **k),
        )
        assert rt.cpu_has_bf16() is want
    monkeypatch.undo()


def test_workers_are_automatic_per_core_on_a_cpu_and_one_on_a_gpu(monkeypatch):
    monkeypatch.setattr(rt.os, "cpu_count", lambda: 4)
    assert (
        rt.auto_workers("cpu") == 4
        and rt.auto_workers("cuda:0") == 1
        and rt.auto_workers("mps") == 1
    )
    monkeypatch.setattr(rt.os, "cpu_count", lambda: 64)
    assert rt.auto_workers("cpu") == 8  # (memory: every copy holds the weights)
    monkeypatch.setattr(rt.os, "cpu_count", lambda: None)
    assert rt.auto_workers("cpu") == 1


# ------------------------------------------------------------------------------- the pipeline


class Source:
    """Hands out frame sets like the live source: the next one is made when asked for."""

    def __init__(self, n, cams=("a", "b"), delay=0.0):
        self.n, self.cams, self.delay = n, cams, delay
        self.closed = False
        self.pulled_at: list[float] = []

    def __iter__(self):
        for i in range(self.n):
            if self.closed:
                return
            time.sleep(self.delay)
            self.pulled_at.append(time.monotonic())
            yield SyncedFrameSet(i, i * 0.1, {c: frame(c, 1 + (i % 3), index=i) for c in self.cams})

    def close(self):
        self.closed = True


def pipeline(source, workers, delay=0.03, cams=("a", "b"), models=None):
    models = models or [SlowModel(delay) for _ in range(max(1, workers))]
    pg = PoseGroup(PoseConfig(device="cpu"), model=ModelPool(models), tracker_factory=FakeTracker)

    class Ball(SlowModel):
        names: ClassVar[dict[int, str]] = {0: "person", 32: "sports ball"}

    eg = EquipmentGroup(
        EquipmentConfig(device="cpu"), model=ModelPool([Ball(delay) for _ in models])
    )
    pose = {c: PoseView(pg, c) for c in cams}
    equip = {c: EquipmentView(eg, c) for c in cams}
    sink = Sink()
    cfg = Config()
    cfg.runtime.max_camera_failures = 3
    pipe = Live2DPipeline(
        cfg, source, pose, equip, sink, OutputHub(list(cams), tile_width=64), workers=workers
    )
    return pipe, sink, pg


def test_frame_sets_are_finished_in_the_order_they_were_taken():
    source = Source(12)
    pipe, sink, _ = pipeline(source, workers=4)
    seen = []
    summary = pipe.run(on_frame=lambda r: seen.append(r.frame_index))
    assert seen == list(range(12)) == [r.frame_index for r in sink.results]
    assert summary.frames == 12
    # every camera's tracker took its frames in order: IDs follow the first sight of each person
    for r in sink.results:
        assert all(p.local_track_id >= 1 for o in r.cameras.values() for p in o.people)
    assert {"3a_pose", "3b_equipment", "3c_tracks", "5c_export"} <= set(summary.stage_ms_mean)


def test_parallel_inference_is_faster_than_one_set_at_a_time():
    def seconds(workers):
        pipe, _, _ = pipeline(Source(16), workers)
        t = time.perf_counter()
        pipe.run()
        return time.perf_counter() - t

    one, four = seconds(1), seconds(4)
    assert four < 0.6 * one, (one, four)  # (each set takes 2 x 30 ms of model time)
    assert SlowModel.peak >= 3  # really at the same time


def test_the_same_tracks_come_out_whether_sets_are_processed_in_parallel_or_not():
    def ids(workers):
        pipe, sink, _ = pipeline(Source(10), workers)
        pipe.run()
        return [
            {c: [p.local_track_id for p in o.people] for c, o in r.cameras.items()}
            for r in sink.results
        ]

    assert ids(1) == ids(4)


def test_a_set_is_only_asked_for_when_a_worker_is_free_so_it_holds_the_newest_pictures():
    source = Source(8, delay=0.0)
    pipe, _, _ = pipeline(source, workers=2, delay=0.08)
    pipe.run()
    gaps = np.diff(source.pulled_at)
    # two workers, 2 x 80 ms per set: the next set is not taken before one of them is done
    assert gaps[2:].mean() > 0.04


def test_max_frames_counts_the_sets_taken():
    source = Source(50)
    pipe, sink, _ = pipeline(source, workers=3)
    summary = pipe.run(max_frames=7)
    assert summary.frames == 7 and len(sink.results) == 7
    assert source.closed  # and the cameras were let go


def test_a_camera_that_keeps_failing_stops_the_run_and_the_rest_is_shut_down():
    class Corrupt(Source):  # every picture is one the model cannot predict
        def __iter__(self):
            for i in range(self.n):
                yield SyncedFrameSet(i, i * 0.1, {"a": frame("a", 3, index=i)})

    models = [SlowModel(0.02, fail_on={3}) for _ in range(3)]
    pipe, _, _pg = pipeline(Corrupt(40), workers=3, models=models, cams=("a",))
    with pytest.raises(CameraFailureError):
        pipe.run()  # the camera fails more than three frames in a row
    assert not any(t.name.startswith("infer-") and t.is_alive() for t in threading.enumerate())


def test_parallel_inference_needs_the_shared_pose_model():
    class Own:
        def track(self, frame):
            return []

        def reset(self):
            pass

    source = Source(3, cams=("a",))
    _, sink, _ = pipeline(source, workers=2, cams=("a",))
    pipe = Live2DPipeline(
        Config(), source, {"a": Own()}, {"a": type("E", (), {"detect": lambda s, f: []})()},
        sink, OutputHub(["a"], tile_width=64), workers=2,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="shared pose model"):
        pipe.run()


def test_a_camera_let_go_of_while_sets_are_in_flight_gets_no_tracker_made_again():
    source = Source(30, cams=("a", "b"), delay=0.01)
    pipe, sink, pg = pipeline(source, workers=3)
    done = threading.Event()

    def forget_b():
        while len(sink.results) < 5:
            time.sleep(0.005)
        pipe.forget("b")
        done.set()

    threading.Thread(target=forget_b, daemon=True).start()
    pipe.run()
    assert done.is_set() and "b" not in pg.cameras  # its tracker was dropped and not made again
    assert all("b" not in r.cameras for r in sink.results[-5:])


def test_a_source_that_fails_ends_the_run_with_its_error():
    class Broken(Source):
        def __iter__(self):
            yield from super().__iter__()
            raise OSError("the cameras are gone")

    pipe, sink, _ = pipeline(Broken(3), workers=3)
    with pytest.raises(OSError, match="cameras are gone"):
        pipe.run()
    assert len(sink.results) == 3  # everything taken before it was finished


# ------------------------------------------------------------------------------- objects every Nth picture


def checked(results, cid):
    return [r.cameras[cid].equipment_checked for r in results if cid in r.cameras]


@pytest.mark.parametrize("workers", [1, 3])
def test_objects_are_looked_for_on_every_nth_picture_of_each_camera(workers):
    source = Source(12, cams=("a", "b"))
    pipe, sink, _ = pipeline(source, workers=workers)
    pipe.cfg.equipment.every_n_frames = 3
    pipe.run()
    for cid in ("a", "b"):
        assert checked(sink.results, cid) == [i % 3 == 0 for i in range(12)]  # in the order taken
    # the detector really ran only on those pictures, and the others have no entry (not "nothing found")
    from sportstrack.export.tracklog import frame2d_to_dict

    rec = frame2d_to_dict(sink.results[1])["cameras"]["a"]
    assert "equipment" not in rec and "people" in rec
    assert "equipment" in frame2d_to_dict(sink.results[0])["cameras"]["a"]


def test_every_picture_gets_the_detector_by_default():
    pipe, sink, _ = pipeline(Source(6, cams=("a",)), workers=1)
    pipe.run()
    assert all(checked(sink.results, "a"))


def test_a_log_remembers_which_pictures_were_not_looked_at(tmp_path):
    import json

    from sportstrack.export import JsonlExporter, TrackingLog, build_metadata

    from .test_source_logs import result

    skipped = result(1, ["a"])
    skipped.cameras["a"].equipment = []
    skipped.cameras["a"].equipment_checked = False
    path = tmp_path / "t.jsonl"
    w = JsonlExporter(path, build_metadata(Config(), ["a"], 30.0), mode="2d", cameras={"a": {}})
    w.write(result(0, ["a"]))
    w.write(skipped)
    w.close()
    frames = list(TrackingLog(path).frames2d())
    assert [f.cameras["a"].equipment_checked for f in frames] == [True, False]
    assert len(frames[0].cameras["a"].equipment) == 1
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert "equipment" in lines[1]["cameras"]["a"] and "equipment" not in lines[2]["cameras"]["a"]


def test_the_picture_still_shows_what_was_found_last_on_the_pictures_in_between():
    pipe, sink, _ = pipeline(Source(6, cams=("a",)), workers=1)
    pipe.cfg.equipment.every_n_frames = 2
    seen = []
    pipe.hub.sinks.append(lambda img: seen.append(1))
    pipe.run()
    assert (
        pipe._last_equip["a"] == sink.results[4].cameras["a"].equipment
    )  # (the last one looked at)
    assert len(seen) == 6  # and every picture was still drawn


def test_the_cadence_must_be_at_least_one():
    from sportstrack.config import ConfigError, config_from_dict

    with pytest.raises(ConfigError, match="every_n_frames"):
        config_from_dict({"equipment": {"every_n_frames": 0}})
    assert config_from_dict({"equipment": {"every_n_frames": 4}}).equipment.every_n_frames == 4

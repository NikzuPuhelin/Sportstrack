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


def test_precision_is_measured_once_and_kept_only_where_it_is_faster(monkeypatch):
    monkeypatch.setattr(rt, "cpu_has_bf16", lambda: True)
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
    # told what to do: no measuring
    assert rt.choose_precision("fp32", "cpu", probe, ("w3", "cpu", 640)) == "fp32"
    assert rt.choose_precision("bf16", "cpu", probe, ("w3", "cpu", 640)) == "bf16"
    assert (
        rt.choose_precision("auto", "cuda:0", probe, ("w4", "cuda:0", 640)) == "fp32"
    )  # GPU: half
    with pytest.raises(ValueError, match="precision must be"):
        rt.choose_precision("fp8", "cpu", probe, ("w5", "cpu", 640))
    rt._CHOICES.clear()


def test_a_cpu_without_bfloat16_units_is_never_even_timed(monkeypatch):
    monkeypatch.setattr(rt, "cpu_has_bf16", lambda: False)
    rt._CHOICES.clear()

    def probe(which):
        raise AssertionError("must not be measured")

    assert rt.choose_precision("auto", "cpu", probe, ("w", "cpu", 640)) == "fp32"
    rt._CHOICES.clear()


def test_a_failing_measurement_falls_back_to_float32(monkeypatch):
    monkeypatch.setattr(rt, "cpu_has_bf16", lambda: True)
    rt._CHOICES.clear()

    def probe(which):
        raise RuntimeError("no bf16 kernels")

    assert rt.choose_precision("auto", "cpu", probe, ("w", "cpu", 640)) == "fp32"
    rt._CHOICES.clear()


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

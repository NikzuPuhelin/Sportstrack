"""Fitting a video model to a GPU: the memory model, the plans for many GPUs, and the way down on out-of-memory."""

import json

import pytest

from sportstrack.aivideo.engines.families import (
    ANIMATEDIFF,
    FAMILIES,
    WAN_VACE_1_3B,
    WAN_VACE_14B,
    get_family,
)
from sportstrack.aivideo.engines.plan import (
    LEVELS,
    SAFETY,
    Hardware,
    Level,
    after_out_of_memory,
    candidates,
    estimate,
    plan,
    plan_all,
)
from sportstrack.aivideo.render import CONTROL_KINDS
from sportstrack.gpu import GpuInfo
from sportstrack.gpu.probe import Outcome, ProbeResult


def gpu(vram, cc=(8, 6), ram=64.0, name=""):
    return Hardware.hypothetical(vram, cc, ram, name)


# ------------------------------------------------------------------------------- the families


def test_every_family_describes_itself_consistently():
    assert set(FAMILIES) == {"animatediff", "wan-vace-1.3b", "wan-vace-14b", "ltx-2.5"}
    for f in FAMILIES.values():
        assert set(f.controls) <= set(CONTROL_KINDS) and f.component("main") and f.component("vae")
        assert f.size[0] % f.multiple == 0 and f.size[1] % f.multiple == 0
        assert f.weights_gb > 1 and f.download_gb >= f.weights_gb and f.valid_frames(f.frames)
        assert all(c.repo for c in f.components if c.gb > 0) or f.key.startswith(
            "wan"
        )  # Wan's VAE shares the repo
    assert WAN_VACE_14B.gb("main") > 5 * WAN_VACE_1_3B.gb("main")
    assert get_family("animatediff") is ANIMATEDIFF
    with pytest.raises(ValueError, match="unknown model family"):
        get_family("sora")


def test_frames_must_fit_what_the_model_is_trained_on():
    assert (
        WAN_VACE_1_3B.valid_frames(81)
        and WAN_VACE_1_3B.valid_frames(49)
        and not WAN_VACE_1_3B.valid_frames(80)
    )
    assert (
        WAN_VACE_1_3B.nearest_frames(80) == 77
        and WAN_VACE_1_3B.nearest_frames(200) == 81
        and WAN_VACE_1_3B.nearest_frames(1) == 1
    )
    assert (
        ANIMATEDIFF.valid_frames(20) and ANIMATEDIFF.nearest_frames(200) == ANIMATEDIFF.max_frames
    )


# ------------------------------------------------------------------------------- the memory model


def test_memory_grows_with_the_picture_and_the_clip():
    lv = Level("model", False)
    for f in (
        FAMILIES.values()
    ):  # (with the text encoder on the CPU: with it on the GPU its 11 GB are the peak)
        small = estimate(f, lv, 33, (416, 240), text_on="cpu").vram_gb
        big = estimate(f, lv, 81, (832, 480), text_on="cpu").vram_gb
        assert big > small
    assert (
        estimate(WAN_VACE_1_3B, lv, 81, (1280, 720), text_on="cpu").vram_gb
        > estimate(WAN_VACE_1_3B, lv, 81, (832, 480), text_on="cpu").vram_gb
    )
    # the text encoder is the peak of a model-offloaded Wan, whatever the picture
    assert (
        estimate(WAN_VACE_1_3B, lv, 33, (416, 240)).vram_gb
        == estimate(WAN_VACE_1_3B, lv, 81, (832, 480)).vram_gb
    )


def test_each_way_of_offloading_takes_less_gpu_memory_than_the_one_before():
    for f in FAMILIES.values():
        peaks = [
            estimate(f, Level(o, False), f.frames, f.size).vram_gb
            for o in ("none", "model", "group", "sequential")
        ]
        assert peaks == sorted(peaks, reverse=True), (f.key, peaks)
        assert peaks[0] > peaks[-1] + 1


def test_the_savings_each_choice_makes():
    for f in (WAN_VACE_1_3B, WAN_VACE_14B):
        base = estimate(f, Level("model", False), 81, f.size, text_on="cpu")
        assert (
            estimate(f, Level("model", True), 81, f.size, text_on="cpu").vram_gb < base.vram_gb
        )  # 8-bit weights
        assert (
            estimate(f, Level("none", False), 81, f.size, text_on="cpu").vram_gb
            < estimate(f, Level("none", False), 81, f.size).vram_gb
        )
        assert (
            estimate(f, Level("none", False), 81, f.size, tiling=True).vram_gb
            <= estimate(f, Level("none", False), 81, f.size).vram_gb
        )
        assert (
            estimate(f, Level("none", False), 81, f.size, vae_fp32=True).vram_gb
            > estimate(f, Level("none", False), 81, f.size).vram_gb
        )
        assert (
            estimate(f, Level("model", False), 81, f.size).ram_gb
            > estimate(f, Level("none", False), 81, f.size).ram_gb - 1
        )  # offloaded weights live in RAM
    assert (
        estimate(ANIMATEDIFF, Level("none", False), 16, (512, 512), dtype_bytes=4).vram_gb
        > 1.6 * estimate(ANIMATEDIFF, Level("none", False), 16, (512, 512)).vram_gb
    )


def test_the_anchor_cases():
    """Numbers that public model cards and users' reports put in the same range."""
    wan = estimate(WAN_VACE_1_3B, Level("model", False), 81, (832, 480), text_on="cpu").vram_gb
    assert 6.5 < wan < 11  # the Wan 2.1 1.3B card says "8.19 GB" for 480p with offloading
    ad = estimate(ANIMATEDIFF, Level("none", False), 16, (512, 512), tiling=True).vram_gb
    assert 5.5 < ad < 9.5  # AnimateDiff + ControlNet, 16 frames at 512x512


# ------------------------------------------------------------------------------- plans for GPUs


@pytest.mark.parametrize(
    "vram, cc, family, ok",
    [
        (3.6, (6, 1), "animatediff", True),  # a 4 GB GTX 1050 Ti
        (5.6, (7, 5), "animatediff", True),  # a 6 GB RTX 2060
        (7.6, (8, 6), "animatediff", True),
        (
            7.6,
            (8, 6),
            "wan-vace-1.3b",
            True,
        ),  # 8 GB: Wan 1.3B with 8-bit weights and the prompt on the CPU
        (11.6, (8, 6), "wan-vace-1.3b", True),
        (23.6, (8, 9), "wan-vace-14b", True),  # 24 GB: the 14B model through group offloading
        (79.6, (9, 0), "wan-vace-14b", True),
        (3.6, (6, 1), "wan-vace-1.3b", False),  # no bfloat16
        (15.6, (7, 5), "wan-vace-1.3b", False),  # a T4 has none either
        (1.5, (8, 6), "animatediff", False),  # too little memory
        (23.6, (3, 7), "animatediff", False),  # a Tesla K80: too old for PyTorch
    ],
)
def test_what_runs_on_which_gpu(vram, cc, family, ok):
    p = plan(family, gpu(vram, cc))
    assert p.ok is ok, p.reason or p.describe()
    if not ok:
        assert p.reason and p.describe().startswith("does not fit")
    else:
        assert p.est_vram_gb <= vram * SAFETY and p.frames > 0 and p.size[0] > 0


def test_bigger_gpus_get_the_faster_plan_and_never_a_more_frugal_one():
    for key in FAMILIES:
        last = None
        for vram in [x / 2 for x in range(8, 200)]:  # 4 GB to 100 GB
            p = plan(key, gpu(vram, (8, 9), ram=512))
            if not p.ok:
                continue
            if last is not None and last.requested_size == p.requested_size:
                assert p.index <= last.index, (key, vram, p.describe(), last.describe())
            last = p


def test_a_plan_that_fits_says_what_it_is():
    p = plan("wan-vace-1.3b", gpu(11.6, (8, 6), ram=32))
    assert (p.dtype, p.offload, p.text_on, p.vae_dtype) == ("bf16", "none", "cpu", "fp32")
    assert (
        p.frames == 81
        and p.size == (832, 480)
        and not p.resized
        and p.steps == 30
        and p.guidance == 5.0
    )
    assert (
        p.speed == "fast"
        and "text encoder on the CPU" in p.describe()
        and p.pack_options() == "--frames 81 --size 832x480"
    )
    assert any("encoded on the CPU" in w for w in p.warnings)


def test_a_card_without_enough_memory_gets_a_smaller_picture_and_the_pack_options_for_it():
    p = plan("animatediff", gpu(3.6, (6, 1), ram=16), 16, (512, 512))
    assert p.ok and p.resized and p.size[0] < 512 and p.size[0] % 8 == 0 and p.frames == 16
    assert p.pack_options() == f"--frames 16 --size {p.size[0]}x{p.size[1]}"
    assert any("smaller than requested" in w and p.pack_options() in w for w in p.warnings)
    assert any("scaled up afterwards" in n for n in p.notes)


def test_what_does_not_fit_even_the_smallest_says_why_and_what_would():
    p = plan("wan-vace-14b", gpu(7.6, (8, 6), ram=16))
    # every model is loaded into the main memory first: with 16 GB only AnimateDiff can be (Wan 1.3B's text encoder
    # alone is 11 GB)
    assert not p.ok and "main memory" in p.reason and set(p.alternatives) == {"animatediff"}
    assert set(plan("wan-vace-14b", gpu(7.6, (8, 6), ram=32)).alternatives) == {
        "animatediff",
        "wan-vace-1.3b",
    }
    q = plan("wan-vace-14b", gpu(7.6, (8, 6), ram=512), 81, (1280, 720))
    assert q.ok is False or q.resized  # at 720p it must give way somewhere
    old = plan("wan-vace-1.3b", gpu(8, (7, 5)))
    assert (
        not old.ok
        and "bfloat16" in old.reason
        and "--dtype bf16" in old.reason
        and old.alternatives == ("animatediff",)
    )


def test_bfloat16_can_be_forced_on_a_card_without_it_and_is_warned_about():
    p = plan("wan-vace-1.3b", gpu(15.6, (7, 5), ram=64), dtype="bf16")
    assert p.ok and p.dtype == "bf16" and any("emulated" in w for w in p.warnings)
    f16 = plan("wan-vace-1.3b", gpu(15.6, (7, 5), ram=64), dtype="fp16")
    assert f16.ok and any("overflow" in w for w in f16.warnings)


def test_the_choices_a_user_makes_are_kept():
    base = gpu(23.6, (8, 9), ram=128)
    assert plan("wan-vace-1.3b", base, offload="sequential").offload == "sequential"
    assert plan("wan-vace-1.3b", base, offload="model").offload == "model"
    assert not plan("wan-vace-14b", gpu(23.6, (8, 9), ram=128), fp8=False).fp8
    assert plan("wan-vace-14b", gpu(23.6, (8, 9), ram=128), fp8=True).fp8
    assert plan("animatediff", base, dtype="fp32").dtype == "fp32"


def test_offloading_needs_main_memory_and_a_machine_without_enough_cannot_offload():
    hungry = plan("wan-vace-14b", gpu(23.6, (8, 9), ram=16))
    assert not hungry.ok or hungry.offload == "none"
    roomy = plan("wan-vace-14b", gpu(23.6, (8, 9), ram=128))
    assert roomy.ok and roomy.offload != "none" and roomy.est_ram_gb > 30
    shared = Hardware.hypothetical(23.6, (8, 9), 16.0)
    shared = Hardware(
        **{**shared.__dict__, "unified": True}
    )  # a GPU that shares the main memory: no second copy
    assert plan("wan-vace-14b", shared).ok


def test_gtx_16_cards_decode_the_picture_in_fp32():
    hw = Hardware(**{**gpu(5.6, (7, 5)).__dict__, "gtx16": True, "name": "NVIDIA GeForce GTX 1660"})
    p = plan("animatediff", hw)
    assert p.ok and p.vae_dtype == "fp32" and any("GTX 16-series" in n for n in p.notes)
    assert plan("animatediff", gpu(5.6, (7, 5))).vae_dtype == "fp16"


def test_the_geometry_asked_for_is_snapped_to_what_the_model_takes():
    p = plan("wan-vace-1.3b", gpu(40, (8, 9)), 80, (830, 470))
    assert (
        p.frames == 77
        and p.size == (816, 464)
        and p.requested_frames == 80
        and p.requested_size == (830, 470)
    )
    assert p.resized  # and the user is told to make the pack to match
    long = plan("wan-vace-1.3b", gpu(40, (8, 9)), 200)
    assert long.frames == 81 and long.resized


def test_every_family_on_one_gpu():
    table = plan_all(gpu(11.6, (8, 6), ram=32))
    assert set(table) == set(FAMILIES) and table["animatediff"].ok and table["wan-vace-1.3b"].ok
    assert json.loads(json.dumps({k: v.to_dict() for k, v in table.items()}))["wan-vace-1.3b"][
        "pack_options"
    ].startswith("--frames")


# ------------------------------------------------------------------------------- the way down


def test_out_of_memory_steps_to_the_next_candidate_until_there_is_none():
    hw = gpu(24, (8, 9), ram=128)
    p = plan("wan-vace-1.3b", hw)
    seen = [p]
    while True:
        nxt = after_out_of_memory("wan-vace-1.3b", hw, seen[-1])
        if nxt is None:
            break
        assert nxt.index > seen[-1].index
        seen.append(nxt)
        assert len(seen) < 2000
    assert len(seen) > 20 and seen[-1].size[0] < p.size[0] and seen[-1].offload == "sequential"
    last = seen[-1]
    assert last.est_vram_gb < p.est_vram_gb
    assert after_out_of_memory("wan-vace-1.3b", hw, last) is None


def test_the_candidates_are_listed_from_capable_to_frugal():
    hw = gpu(24, (8, 9), ram=128)
    cands = list(candidates(WAN_VACE_1_3B, hw, 81, (832, 480)))
    assert [c.index for c in cands] == list(range(len(cands)))
    assert cands[0].offload == "none" and not cands[0].fp8 and cands[0].size == (832, 480)
    assert cands[-1].offload == "sequential" and cands[-1].size[0] < 832
    assert len({LEVELS.index(c.level) for c in cands}) == len(LEVELS)
    first_resized = next(i for i, c in enumerate(cands) if c.size != (832, 480))
    assert all(c.size == (832, 480) for c in cands[:first_resized])  # the picture shrinks last


# ------------------------------------------------------------------------------- the hardware a plan is for


def test_a_plan_starts_from_what_a_gpu_reports_and_what_it_proved_it_can_do():
    g = GpuInfo(0, "NVIDIA GeForce RTX 3060", None, 12288, 11000, (8, 6), "nvidia-smi", "550.1")
    hw = Hardware.from_gpu(g, ram_gb=32)
    assert (
        hw.vram_gb == pytest.approx(10.74, abs=0.01)
        and hw.total_gb == 12.0
        and hw.bf16
        and hw.fp16
        and hw.ram_gb == 32
    )
    broken = ProbeResult(
        "cuda:0",
        tests={
            n: Outcome(True)
            for n in ("matmul_fp16", "sdpa_fp16", "conv2d_fp16", "conv3d_fp16", "fp8_storage")
        },
    )
    broken.tests["fp16_matches_fp32"] = Outcome(False, 0, "fp16 attention differs")
    broken.tests["matmul_bf16"] = Outcome(False, 0, "RuntimeError")
    probed = Hardware.from_gpu(g, ram_gb=32, probe=broken)
    assert not probed.bf16 and not probed.fp16 and probed.fp8_storage
    assert not plan("wan-vace-1.3b", probed).ok  # it said it cannot do bfloat16
    gtx = GpuInfo(0, "NVIDIA GeForce GTX 1650", None, 4096, 3900, (7, 5), "nvidia-smi", "550.1")
    assert Hardware.from_gpu(gtx).gtx16
    jetson = GpuInfo(
        0, "Orin", None, None, None, (8, 7), "nvidia-smi", "540.1", unified_memory=True
    )
    assert Hardware.from_gpu(jetson).unified and Hardware.from_gpu(jetson).vram_gb == 0.0


def test_the_plan_for_a_gpu_that_reports_no_memory_is_a_refusal_not_a_crash():
    jetson = GpuInfo(
        0, "Orin", None, None, None, (8, 7), "nvidia-smi", "540.1", unified_memory=True
    )
    p = plan("animatediff", Hardware.from_gpu(jetson))
    assert not p.ok and "too little" in p.reason

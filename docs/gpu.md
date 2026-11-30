# NVIDIA GPUs: running video models on the card you have

A pack ([AI replays](ai-replay.md)) is the tracking turned into what a video model takes. Turning it into video needs a
model on a GPU - and "an NVIDIA GPU" covers a 4 GB GTX 1050 Ti from 2016 and a 141 GB H200. The same model does not
run the same way on both: it needs a PyTorch build with kernels for that generation, a number format the card
computes in, and weights that fit in its memory. This page is how ReplayMaster bridges that gap - and what it
could not check.

```bash
sportstrack gpu                      # the GPUs, their generation, and whether PyTorch can use them
sportstrack gpu --install            # the pip command for the PyTorch build that has kernels for them
pip install 'sportstrack[gpu]'       # diffusers, transformers, accelerate ... (after PyTorch, not before)
sportstrack aivideo plan             # which video model fits this GPU, and how
sportstrack aivideo pack out/play/tracking.jsonl --out out/pack --for-gpu --video play.mp4 --view follow
sportstrack aivideo run out/pack --engine local          # the model on this GPU, fitted to its memory
```

or, for a model and settings of your own, a [ComfyUI](#comfyui-any-workflow-on-a-comfyui-server) server (it runs on
every NVIDIA GPU that ComfyUI does):

```bash
sportstrack aivideo run out/pack --engine comfyui --workflow my_workflow.json
```

> **Not run on a GPU.** Everything here was built and tested on a machine without one. The hardware facts, the
> choice of PyTorch build, the memory planning, the engines' logic, the out-of-memory step-down and the ComfyUI client are
> tested with stand-ins (`nvidia-smi` output in its documented format for many cards, a fake model, a fake ComfyUI server over HTTP);
> the calls into `diffusers` are checked against its 0.43 source. **No model was loaded on a GPU**, so the memory
> numbers are estimates (good to about 30 %), the speed of each plan is a class, not a measurement, and the first run on
> your card may find something the stand-ins could not. [What to send back](#reporting-what-happened-on-your-gpu).

## 1. The right PyTorch for the card

`pip install torch` gives the build the PyTorch project currently ships as the default - at the time of writing built for
CUDA 13, which has no kernels for Maxwell, Pascal and Volta cards (GTX 9xx / 10xx, Titan X / Xp / V, P100, V100):
the install succeeds and the first operation fails with `no kernel image is available for execution on the device`.
Blackwell cards (RTX 50xx, B200) need a build with CUDA 12.8 or newer; every build needs a minimum driver.

| GPU generation (examples) | compute capability | PyTorch build | driver |
|---|---|---|---|
| Maxwell, Pascal (GTX 9xx, GTX 10xx, Titan X / Xp, P100, P40) | 5.x, 6.x | `cu126` - the only one with their kernels | 525+ |
| Volta (Titan V, V100) | 7.0 | `cu128` or `cu126` | 525+ |
| Turing (RTX 20xx, GTX 16xx, T4) | 7.5 | `cu130`, `cu128` or `cu126` | 580+ for `cu130`, else 525+ |
| Ampere, Ada, Hopper (RTX 30xx / 40xx, A100, L4, H100) | 8.x, 9.0 | any of the three | 580+ for `cu130`, else 525+ |
| Blackwell (RTX 50xx, RTX PRO, B200) | 10.x, 12.x | `cu128` or `cu130` (not `cu126`) | 570+ (580+ for GB10, B300, Thor and `cu130`) |
| Kepler and older (GTX 6xx / 7xx, K80) | 3.x | none | - |

`sportstrack gpu` reads the GPUs and the driver from `nvidia-smi`, picks the newest build that has kernels for **all** of
them and that the driver runs, and says so (`--install` prints just the pip command, `--torch-index` just the index URL).
It also checks the PyTorch that is *installed*, by what that build says about itself (`torch.cuda.get_arch_list()`):

```
NVIDIA GPUs (driver 580.95, supports CUDA up to 13.0)
  GPU 0  NVIDIA GeForce GTX 1080 Ti   11.0 GB (10.8 GB free)   Pascal sm_61   bf16 no, fp8 maths no, fp16 slow
PyTorch: 2.15.0+cu130 (CUDA 13.0)
  ERROR GPU 0 NVIDIA GeForce GTX 1080 Ti (sm_61): PyTorch 2.15.0+cu130 has no kernels for it (sm_75 sm_80 ...): programs stop
        with 'no kernel image is available for execution on the device'
        fix: python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

The table of builds is the PyTorch project's policy as of writing and changes with every release (see
pytorch.org/get-started/locally); the check of an installed build is exact. `sportstrack doctor` has the same check (`gpu`),
`sportstrack gpu --probe` also runs small tests on the card (16-bit maths, attention, 3D convolution, 8-bit storage) and
`./packaging/install.sh --gpu` installs the build `sportstrack gpu` chooses. Two GPUs that no single build serves
(an RTX 5090 next to a GTX 1080) are reported as such; `CUDA_VISIBLE_DEVICES` keeps to one kind.

## 2. Fitting a model to the card (`--engine local`)

Models: **AnimateDiff + ControlNet** (Stable Diffusion 1.5; pose or depth control; small), **Wan 2.1 VACE 1.3B** and
**14B** (all of a pack's controls, a first frame and the players' crops as references). They run through `diffusers`;
`sportstrack aivideo models` lists the clip geometry each pack profile has for them.

`sportstrack aivideo plan [PACK]` plans each model on this GPU (or on one you describe: `--vram-gb 12 --cc 8.6 --ram-gb 32`).
From the pack's manifest it takes the clip length and picture size; the output of the same planner for typical cards, at
each model's own picture size (estimates, with the free memory taken as the card's size less 0.4 GB, and the main memory
a machine with such a card plausibly has):

| GPU (memory, main memory) | AnimateDiff + ControlNet | Wan VACE 1.3B | Wan VACE 14B |
|---|---|---|---|
| GTX 1050 Ti (4 GB, 16 GB) | sequential offload (very slow) - smaller: 432x432 | no: needs bfloat16 (Ampere or newer) | no: needs bfloat16 (Ampere or newer) |
| GTX 1060 / RTX 2060 (6 GB, 16 GB) | group offload (medium) | no: needs bfloat16 (Ampere or newer) | no: needs bfloat16 (Ampere or newer) |
| RTX 3050 / 3070 (8 GB, 16 GB) | on the GPU + 8-bit (fast) | on the GPU + 8-bit, prompt on CPU (fast) - smaller: 704x400 | no: needs 48 GB of main memory |
| RTX 3060 / 4070 (12 GB, 32 GB) | on the GPU (fast) | on the GPU, prompt on CPU (fast) | no: needs 48 GB of main memory |
| RTX 4060 Ti / 4080 (16 GB, 32 GB) | on the GPU (fast) | on the GPU, prompt on CPU (fast) | no: needs 48 GB of main memory |
| RTX 3090 / 4090 (24 GB, 64 GB) | on the GPU (fast) | on the GPU, prompt on CPU (fast) | group offload (medium) |
| RTX 5090 (32 GB, 64 GB) | on the GPU (fast) | on the GPU (fast) | on the GPU + 8-bit, prompt on CPU (fast) |
| L40S / RTX 6000 Ada (48 GB, 128 GB) | on the GPU (fast) | on the GPU (fast) | on the GPU + 8-bit (fast) |
| A100 / H100 (80 GB, 256 GB) | on the GPU (fast) | on the GPU (fast) | on the GPU (fast) |

The 14B model is the one that is limited by main memory more than by the card: its files are loaded into the main memory first
(in 16 bits: the 8-bit storage is applied after loading and does not lower that peak), so a machine with 32 GB gets the 1.3B model
(`aivideo plan` says so and `--family auto` chooses it).

**The ways to fit** (the plan is the first that fits, from the top; "fast" and "slow" are classes, not measurements):

| Plan | Where the weights are | Cost |
|---|---|---|
| all on the GPU | every model on the card | fastest |
| model offload | each model (text encoder, denoiser, picture decoder) moves to the card when its phase runs, and back | about as fast: the denoiser stays for all steps |
| + 8-bit weights | the denoiser's weights are stored in 8 bits and computed in 16 (diffusers' layerwise casting; works on every card, because only the conversion runs) | a little picture quality |
| group offload | groups of layers stream in over the PCIe bus ahead of use, in a second CUDA stream | medium; needs main memory for all the weights |
| sequential offload | one layer on the card at a time | very slow; fits nearly anything |
| a smaller picture | generated at 85 / 70 / 50 % of the size and scaled up; `pack --for-gpu` makes packs of a size that fits | detail |

Three more things the plan decides: **where the text encoder runs** (Wan's is 11 GB: on a card that cannot hold it, the prompt is
encoded on the CPU - about a minute for the first clip, cached per prompt - and the encoder never goes to the card), **tiled picture
decoding**, and **the number format**: Wan is trained in bfloat16 and overflows in float16, so it needs an Ampere (RTX 30) or newer
card (`--dtype bf16` tries it emulated on older cards, slowly); AnimateDiff runs in fp16 (in fp32 on a card whose fp16 does not
work), and GTX 16xx cards, whose fp16 gives black or green pictures, decode in fp32.

**When the estimate is wrong** the engine does not stop: on an out-of-memory error it unloads the model, takes the next, more
frugal plan, loads again and retries the clip (and the following clips start from the plan that worked); a model that writes blank
pictures gets a 32-bit picture decoder and then 32-bit maths. What it does is printed as it goes.

```bash
sportstrack aivideo run out/pack --engine local --dry-run     # the plan for this pack and this GPU; loads nothing
sportstrack aivideo run out/pack --engine local               # make the clips, chain them, stitch replay_ai.mp4
sportstrack aivideo run out/pack --engine local --family wan-vace-1.3b --offload model --steps 25 --probe
```

`--family auto` picks, among the models that take a control of the pack, the one that makes clips of the pack's size without
shrinking, runs fast, and is the best model (in that order); `--control` chooses which control video to follow (default
`pose`); `--gpu N` the card; `--offload`, `--fp8` / `--no-fp8` and `--dtype` override the plan; `--steps`, `--guidance` and
`--conditioning-scale` the sampler; `--references players|first|both|none` what Wan gets as reference images; `--models-dir`
and `--offline` where the model files are (they come from huggingface.co the first time: 8 GB, 16 GB and 46 GB; HF_HOME also
moves them); `--probe` plans from what the card actually did in the small tests.

| | download | licence of the weights |
|---|---|---|
| AnimateDiff + ControlNet | about 8 GB | Stable Diffusion 1.5 and Realistic Vision: CreativeML OpenRAIL-M; AnimateDiff, ControlNet: Apache-2.0 / OpenRAIL-M |
| Wan 2.1 VACE 1.3B | about 16 GB | Apache-2.0 |
| Wan 2.1 VACE 14B | about 46 GB | Apache-2.0 |

Read the licences before you publish anything made with them, and label it as AI-generated ([rights](ai-replay.md#rights-likeness-and-labelling)).

**The pack and the GPU.** A clip's frame count and size are part of the pack (the control videos have them). If the plan has to
generate at a smaller size, the engine scales the result up to the pack's; if it has to generate *fewer frames* the replay is shorter
than the tracking. `sportstrack aivideo pack ... --for-gpu` (with `--family`, `--vram-gb ...` to plan for another card) makes the
pack with the model profile, `--frames` and `--size` that the GPU can generate, and `aivideo plan` prints the `pack` options for each
model when the pack's geometry does not fit.

## ComfyUI: any workflow on a ComfyUI server

ComfyUI manages a card's memory itself (offloading, 8-bit and GGUF weights, tiled decoding) and has workflows for nearly every
video model, so for a model or a setting the local engine does not know it is the way. In ComfyUI turn on the dev mode options in
the settings and **Save (API Format)** a workflow that works for one clip by hand; then write the clip's values where they go:

| placeholder | becomes |
|---|---|
| `{pose}` `{depth}` `{boxes}` `{proxy}` `{trail}` `{topdown}` `{source}` | the control video: uploaded to the server's input folder, replaced by the name it gets |
| `{first_frame}` `{reference_1}` `{reference_2}` `{reference_3}` | the first frame of the footage, the players' crops (a pack made with `--video`) |
| `{prompt}` `{negative}` | the text (in a longer text: replaced in the text) |
| `{seed}` `{frames}` `{fps}` `{width}` `{height}` `{index}` | numbers (a value that is exactly `{seed}` becomes a number) |

```bash
sportstrack aivideo comfy-check wf.json --server http://127.0.0.1:8188   # placeholders, node types, the server's GPU
sportstrack aivideo run out/pack --engine comfyui --workflow wf.json --server http://127.0.0.1:8188
```

The bridge uploads each clip's files, queues the filled-in workflow, waits for it, downloads the video the workflow wrote
(the last node that wrote one, or `--output-node`) and scales it to the pack's size; a failed node's message is shown, with a hint
when it ran out of memory. `--token` (or `COMFYUI_TOKEN`) sends a bearer token for a server behind a proxy. The server can be on
another machine - the GPU is the server's. The protocol (`/prompt`, `/history`, `/view`, `/upload/image`, `/system_stats`,
`/object_info`) is ComfyUI's; the client is tested against a stand-in server, not against ComfyUI.

## Machines and containers

* **More than one GPU**: one run uses one card (`--gpu N`; by default the one with the most free memory); the card is found in
  PyTorch by its UUID, because `nvidia-smi` numbers by PCI bus and CUDA "fastest first". Two packs can run on two cards at once.
  `CUDA_VISIBLE_DEVICES` is respected.
* **Docker**: `docker run --gpus all` (the NVIDIA Container Toolkit) and a PyTorch build in the image that fits the card; the
  compose file has a GPU block to uncomment. `sportstrack gpu` inside the container says what it sees.
* **WSL2**: the Windows driver provides the GPU (do not install a Linux driver in WSL); `nvidia-smi` is found in `/usr/lib/wsl/lib`.
* **Windows**: the pip commands are the same; `nvidia-smi` is found in System32.
* **Jetson and DGX Spark** (the GPU shares the main memory): NVIDIA's own PyTorch wheels for JetPack; the planner treats the main memory as the GPU's.
  Not tried.
* **Little main memory**: the weights are loaded into it first, and offloading keeps them there (AnimateDiff about 7 GB, Wan 1.3B
  about 18 GB, Wan 14B about 48 GB): a plan that offloads and needs more is skipped and the reason says so (estimates, like all
  the numbers here; a swap file lets a load through, slowly).

## When something goes wrong

| Symptom | Cause and what to do |
|---|---|
| `no kernel image is available for execution on the device` | the PyTorch build has no kernels for the card: `sportstrack gpu` names the build (`--install`) |
| `The NVIDIA driver on your system is too old` / `CUDA driver version is insufficient` / PyTorch does not see the GPU | the driver is older than the build needs: update it, or install an older build (`sportstrack gpu` shows both) |
| `CUDA out of memory` after the plan | the estimate was low; the engine steps down by itself - if it runs out of plans, make the pack smaller (`--for-gpu`), close other programs that use the GPU (the free memory is what counts) or try `--offload sequential` |
| group offloading fails to start (an error about pinned memory, `use_stream` or a CUDA stream) | an error that says "out of memory" makes the engine step down to sequential offload by itself; for any other message pass `--offload sequential` (or `model`) |
| black or green pictures | the card's 16-bit maths: the engine retries with a 32-bit decoder and then 32-bit maths by itself; `--dtype fp32` forces it |
| the first clip takes a long time | the model files are downloaded (8-46 GB) and, on a small card, the prompt is encoded on the CPU; later clips are faster |
| `diffusers is not installed` / `no module named 'ftfy'` | `pip install 'sportstrack[gpu]'` after the PyTorch build |
| `the model files are not here and could not be downloaded` | no connection to huggingface.co: download them elsewhere and set `HF_HOME` / `--models-dir`, then `--offline` |
| `takes no ... : this adapter was written for diffusers 0.43` | the installed `diffusers` has other argument names: `pip install -U diffusers` |
| a pack with fewer frames than the clip | the model's own limit (AnimateDiff 64, Wan 81): make the pack with `--for-gpu` or the model's profile |

## Reporting what happened on your GPU

Because nothing here ran on a GPU, the useful thing you can send back is small: the output of `sportstrack gpu --probe --json`,
`sportstrack aivideo plan PACK --json`, the lines `run --engine local` printed (the plan, any out-of-memory step, the peak memory
of each clip "(planned ... GB)") and the first error if there was one. The peak against the plan is what calibrates the estimates.

## What was checked, and what was not

**Checked** (`tests/test_gpu*.py`, `tests/test_aivideo_plan.py`, `..._engines*.py`, `..._adapters.py`, `..._comfy.py`):
reading GPUs from `nvidia-smi` (older drivers, unified memory, `CUDA_VISIBLE_DEVICES`, WSL / Windows paths, PyTorch as a
fallback), the compute capability that 19 card names (RTX 50xx to GTX 10xx, workstation and data-centre cards) imply, the choice of
PyTorch build for 13 GPU / driver combinations and the checks of an installed build, the capability probe (run for real, on the CPU), the planner over a table of cards (properties: more memory never
gives a more frugal plan; each way of offloading takes less GPU memory; the step-down always progresses), the engine with a fake
model (planning for a pack, loading, out-of-memory while loading and while generating, blank pictures, error messages), the
ComfyUI client and engine over real HTTP against a fake server, `run_pack` with both engines, the command line, the doctor check
and the installer's dry run. The arguments the adapters pass to the `diffusers` pipelines, and the memory calls they make,
are checked against the source of `diffusers` 0.43 with `ast` (nothing of it imported or run).

**Not checked**: any of it on a GPU - no model was loaded, no CUDA kernel run, no download made; the installer's `--gpu`
path (its dry run and the shell syntax are tested; `shellcheck` was not available); the 8-bit storage, group and sequential
offloading with these models; the speed and memory of any plan; Windows, WSL2, Docker with a GPU, Jetson; the adapters
against a *running* `diffusers` (the pipelines were not executed, not even on tiny random models - installing
`diffusers` into the test environment was not allowed here, so `tests/test_aivideo_adapters.py` checks the source and uses
stand-ins). Where a model's quality or fit to the control matters, it was not seen.

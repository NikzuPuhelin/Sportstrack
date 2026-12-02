# Changelog

## 0.14.0

- **A one-click backend installer for Windows Server**: `Sportstrack-Server-<version>-x64.zip` - the build writes it
  next to the `.msi`, CI attaches it to each release - holds the `.msi` and `Install-SportstrackServer.cmd`. A
  double-click (or `Install-SportstrackServer.ps1 -Yes`, unattended) checks the server (Windows Server 2016 or newer),
  installs or updates the program and its service, sets the service up for the network (address, port, the server's
  names, optionally a sessions folder and autostart), opens the port in Windows Firewall for the service's program only,
  waits until it is ready, runs the readiness checks and prints the sign-in links; `-Uninstall` removes it. Without an
  `.msi` at hand it takes the latest release's, its SHA-256 checked. Guide: `docs/windows.md#windows-server`.
- `sportstrack token --url --env-file "%ProgramData%\Sportstrack\sportstrack.env"` - and `doctor` and `models` with
  that file - look in the Windows service's own folders: they looked in the administrator's and found no token. A
  settings file saved with a byte-order mark (Notepad, PowerShell 5.1) is read the same.

## 0.13.1

- **A build kit for the Windows installer**: `packaging/windows/make_kit.py` packs every file the build needs into one
  zip (`Sportstrack-<version>-windows-installer-kit.zip`, under 1 MB; the same sources make the same zip), and
  `Build-Installer.cmd` (`build-installer.ps1`) builds the installer with a double-click: what is missing - Python 3.13,
  a .NET SDK, the Visual C++ runtime - is installed with winget after asking, WiX Toolset goes into the build folder,
  and from a long folder the build works in a short one (Windows' 260-character paths). Options `-NoModels`, `-Yes`,
  `-Test`. Guide: `docs/windows.md`.
- The installer's build: WiX Toolset must be 5.0.2, and its extensions are asked for by that version (WiX takes the
  newest extension in its cache otherwise, even one of another WiX); without Visual Studio the Visual C++ runtime comes
  from the Redistributable in System32; of Visual Studio's redistributables the newest *version* folder with the runtime
  is taken (not, say, `v143`); a 32-bit Python is refused. The smoke test takes the newest `.msi` and runs outside CI too.
- CI's test jobs, failing since 0.12.0: four LTX adapter tests need Pillow, which only the `gpu`
  extra brought (the `dev` extra has it now); on Windows the XDG tests compared the AppData folders, and
  `python313._pth` and `THIRD-PARTY-NOTICES.txt` were written with `\r\r\n` line endings (now exactly `\r\n`). A
  program started without a console on Windows keeps logging to its log when another running Sportstrack holds it open
  (the log could not be renamed, and its output went nowhere).

## 0.13.0

Sportstrack runs natively on **Windows**, and comes as a Windows installer that contains everything. Guide:
`docs/windows.md`.

- **The installer** (`Sportstrack-<version>-x64.msi`, WiX Toolset 5): a per-machine MSI with the program, its own Python
  (the official embeddable build), every package from wheels (PyTorch for the CPU, OpenCV, Ultralytics ...), byte-compiled,
  the Microsoft Visual C++ runtime next to `python.exe`, the model files and `THIRD-PARTY-NOTICES.txt`. Start menu entries
  (the interface in a window of its own, the readiness check, the licences), `sportstrack` on the PATH, and an optional
  *Background service*. Upgrades replace older versions and keep settings; silent installs and `ADDLOCAL=Service` work
  as with any MSI. `packaging/windows/build_msi.py` builds it (Python's Authenticode signature checked, optional signing
  of the `.msi`), `wixgen.py` writes one component per file with identifiers made from the paths, and CI builds it,
  installs it, uses it (the packages, a model on the CPU, `doctor`, a tracking run), adds the service, removes it and keeps
  the `.msi`; a version tag attaches it to the release.
- **The Windows service** (`backend/winservice.py`): the backend as the service *Sportstrack* (LocalService, files in
  `%ProgramData%\Sportstrack`, settings in `sportstrack.env` there), a copy of the bundled `python.exe` that speaks
  Windows' service protocol itself through `ctypes` - no wrapper, no .NET; a stop finishes a running session properly.
  `sportstrack service status` asks Windows; `install` points at the installer's feature.
- **Windows support in the program**: settings in `%APPDATA%\Sportstrack`, data in `%LOCALAPPDATA%\Sportstrack`;
  cameras listed through DirectShow without opening them (`video0`, `video1` ...) and opened with OpenCV's DirectShow
  backend (AVFoundation on macOS); the interface's window in Edge / Chrome found where Windows registers them; Ctrl+Break
  stops like Ctrl+C; a port the GUI server takes cannot be shared (`SO_EXCLUSIVEADDRUSE`); a start without a console logs
  to a file and says what failed in a message box; a second start opens the Sportstrack that already runs (any system);
  `--install-launcher` makes a Start menu shortcut; memory, CPU and administrator rights asked through Windows' APIs
  (`sportstrack.system`, which replaces three copies of `/proc` reading). The installation's own model files are looked
  for after the models folder, and its sessions go to the Videos folder. `doctor` checks the platform, the cameras and
  OpenCV's DirectShow on Windows.
- `SourceSpec.v4l2` is now `SourceSpec.device` (the old name still reads). CI runs the Windows parts' tests on Windows and
  lints `packaging/`.
- **Verified** on Linux: the Windows code paths with stand-ins, the WiX source of a real payload (11 743 files) and every
  build step on stand-ins, and the payload assembled from the Windows wheels (`--cross`). **Not verified here: anything on
  Windows** - the MSI was not built or installed and the DirectShow and service code did not run; CI does that on Windows.

## 0.12.0

An AI video generator inside the software: **LTX-2.5** (Lightricks), steered by the YOLO tracking - the players' pose skeletons
are the motion it follows, and the movement measured from the tracks is in its prompt. Guide: *LTX-2.5, driven by the tracking*
in `docs/gpu.md`.

- **Renamed: ReplayMaster is now Sportstrack** (the repository is `NikzuPuhelin/Sportstrack`). Settings are
  `SPORTSTRACK_*` variables, the folders are `sportstrack` (`~/.config/sportstrack`, `/var/lib/sportstrack` ...), the
  service, its user, the installer's paths, the Docker image, compose project and volume, the menu entry and the
  interface carry the new name. An installation of the old name keeps working and is taken over: the installer (and
  `sportstrack service install`) replaces the `replaymaster` service, carries its settings file over with the
  variables renamed and moves its files; without it, `REPLAYMASTER_*` variables and `replaymaster` folders are still
  read, and `sportstrack doctor` says what to rename. Docker: copy the old volume over once (`docker-compose.yml`).
  Entries below this release keep the name they were released under.
- **`aivideo run --engine local --family ltx-2.5`** (`--family auto` prefers it when the machine can hold it): the distilled
  LTX-2.5 (`Lightricks/LTX-2.5-Diffusers` through the `LTX2InContextPipeline` of `diffusers` 0.43) with Lightricks' Union
  Control IC-LoRA fused in. The clip's `pose.mp4` is the reference video (at the reduced size the LoRA's metadata names); the
  footage's first frame - and for the next clips the previous clip's last frame - is a frame condition placed on the frame it
  shows (with overlapping clips that is frame 9 of the next clip, not frame 0); 8 steps on the distilled schedule with every
  guidance off; each prompt encoded once, with the text encoder kept apart. `--model-repo` and `--control-lora` choose other
  weights; gated weights are explained (accept the licence, log in).
- **Movement parameters** (`sportstrack.aivideo.motion`, `motion.json` in every pack): from each clip's YOLO pose tracks, per
  player the speed in body heights per second (the same number near and far), direction, gait, whether they speed up or slow
  down and how complete the skeleton is; the ball's speed and direction; the sentences written from them (players who move
  alike together, the others one by one, the fastest on their own, then the ball) and what the virtual camera does. LTX-2.5's
  prompt is the pack's followed by these sentences, and how well the clip was tracked (its suitability) sets how strictly the
  skeletons are followed (0.7 to 1.0; `--conditioning-scale` overrides).
- The same tracking for **every generator**: new placeholders for `--cmd` and ComfyUI workflows - `{movement}` (the sentences),
  `{strength}`, `{first_frame_index}` (the frame a chained first frame belongs on) - and for `--cmd` also `{overlap}`,
  `{skeletons}`, `{motion}`, `{suitability}`, `{view}`. On a smaller machine LTX-2.5 runs this way in ComfyUI with quantised
  weights.
- An `ltx-2.5` pack profile: 24 fps, clips of 8n+1 frames (121 = 5 s), sizes in multiples of 64 (1024x576, 1216x704,
  768x512), and an overlap of 10 frames, which puts the chained frame exactly on a frame LTX can be conditioned on.
- The planner checks the **main memory for every plan**: every model is loaded into it in 16 bits before it reaches the card,
  so a plan that keeps the weights on the GPU needs it too (Wan 1.3B about 18 GB, Wan 14B about 48 GB, LTX-2.5 about 72 GB).
  A refusal names the card and the memory that is short; `run` takes `--ram-gb` like `plan`, for a machine whose swap file
  makes up the difference.
- **Verified**: the movement analysis on synthetic tracks (speeds, directions, gaits, trends, the ball, the sentences); the
  LTX-2.5 adapter with a stand-in pipeline (loading, the LoRA fused, the reference size from its metadata, the text encoder
  kept apart, first and chained frames, the strength from the tracking quality, older `diffusers`); its arguments, condition
  fields, distilled schedule, image CRF rule and frame-index mapping against the `diffusers` 0.43 source; real packs through
  the engine, `--cmd` and a ComfyUI workflow (fake server). **Not verified: LTX-2.5 itself** - its weights were not downloaded
  and nothing ran on a GPU; the model card and LTX's documentation could not be read from here (repository and file names come
  from the `diffusers` source and search results), the memory figures are estimates, and how well the IC-LoRA follows these
  skeletons is unknown.

## 0.11.0

A bridge from a pack to video models on **every NVIDIA GPU**: it finds the GPUs, picks the PyTorch build that has kernels
for them, fits a model to the card's memory and runs it - or hands the clips to a ComfyUI server. Full guide: `docs/gpu.md`.

- **`sportstrack gpu`** (`--install`, `--torch-index`, `--probe`, `--json`, `--gpu N`; package `sportstrack.gpu`): the GPUs from
  `nvidia-smi` (older drivers, unified memory, `CUDA_VISIBLE_DEVICES`, WSL / Windows locations; PyTorch as the fallback), their
  generation (Kepler to Blackwell: bfloat16, fp8, FlashAttention), and **which PyTorch build to install**. The default wheel is
  built for CUDA 13 and has no kernels for Maxwell, Pascal and Volta (GTX 9xx / 10xx, Titan V, V100) - `pip install torch` works and
  the first operation fails - and Blackwell needs CUDA 12.8+; the choice follows the GPUs and the driver, and the check of an
  *installed* build reads what it says about itself (`get_arch_list`). `--probe` runs small tests on the card (fp16 / bf16 maths,
  attention, 3D convolution, 8-bit storage, fp16 agreeing with fp32).
- **`aivideo plan`**: each video model planned for a GPU (or one you describe: `--vram-gb --cc --ram-gb`): number format, where the
  weights live (all on the GPU / model / group / sequential offload, 8-bit weight storage), where the text encoder runs, tiled
  decoding, a smaller picture - from the pack's clips or the models' own sizes - and the `pack` options for clips that fit.
  `pack --for-gpu` makes such a pack.
- **`aivideo run --engine local`**: AnimateDiff + ControlNet (pose, depth) and Wan 2.1 VACE 1.3B / 14B through `diffusers`, loaded
  once and used for every clip. The family is chosen from the pack and the card; an out-of-memory error steps down to the next, more
  frugal plan (and the following clips keep it), a model that writes blank pictures gets a 32-bit decoder and then 32-bit maths,
  errors say what to do (`no kernel image`, a missing package, a model that cannot be downloaded). Prompts are encoded on the CPU
  when the card cannot hold Wan's 11 GB text encoder. `--dry-run` shows the plan and loads nothing.
- **`aivideo run --engine comfyui` / `comfy-check`**: a workflow saved in API format with `{pose}`, `{prompt}`, `{seed}` ... where
  the clip's values go; each clip's files are uploaded, the workflow is queued, waited for and the video it wrote is taken. The
  server's GPU and node types are checked first.
- `sportstrack doctor` has a `gpu` check (15 checks); the installer's `--gpu` installs the PyTorch build `sportstrack gpu`
  chooses, `--video-models` adds what the local engine needs; the `gpu` extra (`diffusers`, `transformers`, `accelerate` ...: install
  PyTorch first). The AnimateDiff pack profile now takes any clip length (windows of 16 frames, as FreeNoise does).
- **Verified**: the hardware logic, the planner over many cards (properties of the memory model), the engine with a fake model
  (planning, loading, out-of-memory step-down, blank pictures), the ComfyUI client and engine against a fake server over HTTP, `run_pack`
  with both engines, the command line, the doctor check, the installer's dry run, and the arguments the adapters pass to
  `diffusers` against its 0.43 source. **Not verified: anything on a GPU** - no model was loaded, no download made; the memory
  numbers are estimates, the adapters were not run through `diffusers` (installing it into the test environment was refused), the
  installer's `--gpu` path was not run, and `shellcheck` was not available - see *What was checked* in `docs/gpu.md`.

## 0.10.0

Tracking data that video-generating AI models can use, and replays made from it. Full guide: `docs/ai-replay.md`.

- **`sportstrack aivideo`** (`models | scan | pack | preview | demo | run | verify`; package `sportstrack.aivideo`).
  A tracking log - 2D pixel tracks of a broadcast clip or 3D tracks of a calibrated rig - becomes the inputs that
  video models take, cut to the clip length, frame rate and picture size each family wants.
- **Control videos** (`pack`): skeletons in the OpenPose palette (what ControlNet-OpenPose, AnimateDiff, VACE pose and
  human-image-animation models expect), synthetic depth (3D), layout boxes, a plain *previs* for video-to-video restyle,
  ball and player trails, the top-down tactics map (3D); plus `trajectories.json` point tracks, `skeletons.json` (the
  tracking in the clip's own pixels), a prompt written from the measured facts (shot size, how many players, jersey
  colours sampled from the footage, how they move, whether the ball is in view; never names), first frames, per-player
  reference crops and the real source clip. Profiles: Wan 2.1 VACE, CogVideoX-Fun control, LTX-Video, HunyuanVideo,
  AnimateDiff + ControlNet, hosted video-to-video tools, generic - their numbers are from public descriptions
  (check the model card; `--frames`, `--fps`, `--size` override).
- **Views**: the source picture, a smoothed **follow** crop that keeps the few players that matter large, and - from 3D
  tracking - virtual **orbit** / **chase** cameras and any calibrated camera; `--speed` for slow motion.
- **Cleaning before drawing**: confidence gating, short-gap interpolation, zero-phase smoothing, conservative 2D
  track stitching, ball-run cleaning (broadcast ball detections jump between gloves and helmets), jersey-colour teams;
  a suitability score per clip, `scan` and `--auto N` to pick the best-tracked stretches; `--no-ball`, `--no-clean`.
- **Training sets**: `--dataset folder | jsonl | csv` arranges (real clip, caption, control videos) frame-aligned
  samples for fitting a control adapter or a fine-tune. Footage rights are yours to check.
- **`run`**: calls any command once per clip (placeholders for every file and number; split into arguments, never run
  through a shell), chains each clip from the last frame of the one before, resumes, and cross-fades the stitched
  `replay_ai.mp4`, which is labelled *AI-generated replay* by default. `preview` is the same replay straight from the
  tracking with no AI.
- **`verify`**: runs a pose detector on a generated video and scores how closely it follows the tracking (recall,
  precision, joints within 10 / 20 % of the body height) - to pick the best of several seeds.
- Every pack says it is synthetic (`manifest.json`, the video metadata, the label). The README and RECIPE of a pack
  say how to use it with each model family.
- **Verified**: unit and end-to-end tests; a real 10-second broadcast clip (pose control lines up with the real
  players; the verifier scores the footage 0.76 against its own tracking, a mirrored or shifted copy about 0.28, an
  empty picture 0); the simulated 3D play through orbit, chase and calibrated cameras. **Not verified: running any
  video-generation model** (no GPU, model hubs and hosted services unreachable here), training on a dataset, and the
  verifier on generated video - see *What was verified* in `docs/ai-replay.md`.

## 0.9.0

The backend is deployable: one command installs it as a service, a container runs it, and it says for itself whether
it is ready. Full guide: `docs/backend.md`.

- **Installer** (`packaging/install.sh`; `--uninstall` removes). A Python environment of its own, ReplayMaster with
  the detection stack (CPU-only PyTorch unless an NVIDIA GPU is found), the `sportstrack` command, a systemd service
  with its settings file, the model files, a readiness check - then it starts the service and waits until it answers.
  System (root, `/opt/replaymaster`, a service user in the `video` group) or user (no root) installs; `--listen`,
  `--port`, `--sessions`, `--autostart`, `--cpu` / `--gpu`, `--without-models`, `--weights-from` (offline),
  `--source` / `--ref`, `--no-service`, `--dry-run`. Running it again updates and keeps the settings. It repairs the
  double OpenCV install that Ultralytics causes (`opencv-python` next to `-headless`: the files overwrite each other
  and the full build needs `libGL`, which servers lack).
- **`sportstrack serve`**: the GUI's server as a service. Settings from `REPLAYMASTER_*` variables (host, port, token,
  token file, allowed hosts, sessions / config / data / models / cache folders, log level, autostart, ...), flags win;
  log lines on stdout; a readiness check at start (`--strict-start` refuses to start when one fails); a clean stop on
  `SIGTERM`/`SIGINT` that finishes a running session (tracking files get their end records). Beyond this machine it
  requires an access token that is made once and kept in a file (mode 600), so links survive restarts; the token is
  never logged (`sportstrack token --url` shows the link). `Authorization: Bearer <token>` works next to the browser
  cookie. Exit codes 0 / 2 (cannot start) / 3 (not ready with `--strict-start`).
- **Tracking that starts by itself** (`REPLAYMASTER_AUTOSTART=1`, `--autostart`): whenever nothing is running and a
  camera or stream is connected, a session starts on them (follow mode, annotated video recorded unless
  `REPLAYMASTER_AUTOSTART_RECORD=0`). A session stopped by hand stays stopped; failures are retried with a growing
  pause. `SessionManager` counts `starts` and `stop_requests` for this.
- **Health endpoints**: `/healthz` (alive) and `/readyz` (ready: packages, models, model files, storage, settings;
  `200` / `503`, cached 5 s) need no token and no `Host` name and reveal only check names and states; `/api/backend`
  (behind the token) has the version, uptime, session state and the full report. `sportstrack health [--ready]
  [--wait N]` asks a running backend (installers, Docker, CI).
- **`sportstrack doctor`**: 14 readiness checks (Python, platform, packages, OpenCV, models, model files, hardware,
  cameras, ffmpeg, storage, settings, security, port, network) with a fix for every problem; `--json`, `--strict`,
  `--online`, `--quick`, `--check`, `--env-file` (a service's settings). It recognises the OpenCV double install and a
  missing `libGL`.
- **Verified model downloads** (`sportstrack models list | fetch | verify | path`, `backend/weights.py`): the five
  model files have pinned sizes and SHA-256 checksums; a download is written under a temporary name and moved into
  place only when it matches; a damaged file is repaired by fetching again; `--from FOLDER` and
  `REPLAYMASTER_MODELS_URL` (a mirror) for offline installs. The pose and object detectors, `track-video` and `live`
  look in the models folder and fetch what is missing.
- **systemd service** (`sportstrack service install | uninstall | status | print`): `--system` (its own user, `/var/lib`,
  started at boot) or `--user`; hardened (read-only system, no new privileges, only the camera devices), waits 45 s on
  stop, restarts on failure; the generated units pass `systemd-analyze verify`.
- **Docker**: `Dockerfile` (unprivileged user, `/data` volume, model files baked in, health check) and
  `docker-compose.yml` (loopback by default, camera devices, `stop_grace_period`, GPU block); `Makefile`; GitHub
  Actions workflow (lint, tests, wheel, installer, image); `python -m sportstrack`; the `all` extra; `sportstrack -V`.
- Doctor, installer and compose checks are tested statically; **not exercised in this release's verification**: building
  the image, systemd starting the service, the CPU PyTorch index (blocked in the test environment) and macOS - see
  *Verification status* in `docs/backend.md`.

## 0.8.0

Tracking that is several times faster, every frame of a video file, and a tracking file for every source.

- **Every source writes its own tracking file by default.** A camera, a stream or a video file - there from the
  start or joined later - gets `tracking_<source>.jsonl` next to the session's `tracking.jsonl` (which keeps
  holding all of them). It is a complete tracking log in the same format (`TrackingLog` reads it; `frame_index`
  counts the source's own frames, `set_index` points at the frame set of `tracking.jsonl`, timestamps are the time
  of that source's own picture), opened with the source's first frame and finished with its `end` record when the
  source leaves; a source that comes back continues in `tracking_<source>_2.jsonl`. A file that cannot be written
  is skipped and logged once, never stopping the tracking. `live.source_logs` (on), `live --no-source-logs`,
  Settings *Tracking file per source*; `summary.json` lists the files; the Replay download menu shows them.
- **Several times faster, same models.** Measured with the real weights (YOLOv8m-pose + BoT-SORT, YOLOv8s at 1280 px,
  4-vCPU Xeon with AMX, tracked frames per second): 1 source 1.9 -> 10.0, 2 sources 2.1 -> 10.5, 4 sources 1.7 -> 9.4.
  - *bfloat16* (`runtime.precision`: `auto` / `fp32` / `bf16`): 3.0x for people and 3.3x for objects per picture on a CPU
    with AMX, 99.7 % of the people found again, keypoints within a pixel; `auto` uses it on AMX CPUs, measures once on
    AVX512-BF16-only ones, stays on float32 elsewhere (no probe, no start-up cost on AMX); GPUs run in half precision.
    If bfloat16 fails on a machine, the models carry on in float32.
  - *One size per batch*: a batch of two frames of different sizes was padded to a square and cost 581 ms against
    391 ms one after the other.
  - *Pictures in parallel* (`live.inference_workers`, 0 = automatic): the shared models get replicas
    (`ModelPool`) and `Live2DPipeline` predicts up to that many frame sets at once while one thread finishes them in
    the order the frames were taken (trackers, log, picture); a worker takes the next set only when it is free, so
    it works on the newest pictures. `PoseGroup` splits into `infer_many` (parallel) and `associate_many` (the
    per-camera trackers, in order).
  - Ultralytics put torch's thread count back to cores-1 every time it set up a predictor, which made every replica use
    nearly all the cores (50 s of spinning OpenMP threads in a 28 s run): the cores are now shared out and
    Ultralytics' default is changed to match.
  - *Objects less often* (`equipment.every_n_frames`, `live --equipment-every N`, Settings): looking on every 2nd /
    3rd picture tracks 26 % / 42 % more frames; skipped pictures are logged without an `equipment` entry
    (`CameraObservations2D.equipment_checked`), and the picture keeps drawing what was found last.
  - What smaller inputs cost, measured on the real clip, is in the README (the defaults stay where small people and
    objects are still found).
- **Every frame of a video file** (`live.files_every_frame`, on; `--files-like-cameras` / Settings for the old behaviour):
  a file source is read as fast as the tracker takes frames - never ahead of it, never dropping one, not paced, not
  looped - stamped with the video's own time, and the session ends by itself when the last frame of the last file
  has been tracked (a camera next to a file keeps the session open). The real 300-frame clip: 300 of 300 frames tracked
  in 36 s, the tracking file and the annotated video on the video's clock, the GUI session goes live -> idle on its own.
  A file read frame by frame is not recorded raw (it is already a recording of itself). 3D rigs keep their paced files.
- Replay: the last picture is held for half a second past the end of a video (the log runs on a moment after it).
- Settings: *Pictures tracked at once*, *Model precision*, *Look for objects every*, *Track every frame of video files*,
  *Tracking file per source*. New `live`/`equipment`/`runtime` config keys: `inference_workers`, `files_every_frame`,
  `source_logs`, `every_n_frames`, `precision`. Tests: shape grouping, replicas, precision, the parallel pipeline
  (order, speed-up, same tracks, newest frames, failures, shutdown), per-source files, every-frame files at stream, source,
  session and GUI level.

## 0.7.0

The GUI tracks and records real video inputs - cameras, network streams and video files - any number of them,
and shows only the ones that are connected.

- **Sources** (`sportstrack.live.sources`): one registry for V4L2 cameras (found by themselves), network streams
  (`rtsp`, `rtsps`, `rtmp`, `http`, `https`) and video files. A source is *connected* when the file exists or the
  host accepts a TCP connection - cheap checks, never a full RTSP session on a stream somebody else may be
  watching - polled slowly while a source is up and quickly while it is not. Only connected sources are listed.
  Targets that could read something else (`file://`, FFmpeg pseudo-inputs, `udp`) are refused, and a password or token in
  a stream address is masked in every message, log and API answer. `sportstrack sources [--all] [--json]`.
- **Any number of sources in a 2D session, joining and leaving while it runs.** `LiveCapture` adds and removes
  cameras at any time; every camera is scheduled on its own (the newest picture not yet tracked, no skew
  between cameras), so a slow stream does not hold the others back. `LiveSession.add_source` / `remove_source` /
  `available_sources` / `camera_status` / `latest_frame`; with `follow` (the default when no rig or device list is
  given) a supervisor takes in sources that connect and lets go of ones gone for `live.retire_after_s`. 3D rig
  sessions keep their fixed, synchronised cameras. `live --saved` adds the GUI's saved sources, `live --no-follow`
  keeps the starting set.
- **The picture shows connected sources only**: a camera that stops delivering simply leaves it (no empty "no
  signal" tile), the tiles shrink to stay within `live.mosaic_max_width`, and an idle session shows a waiting
  panel. **Recording follows the set**: each source gets its own raw file and timestamps from the moment it
  joins (all raw recorders share `live.raw_buffer_mb` of memory - past it frames are left out of the recording, never
  held up in capture), and the annotated video continues in a new numbered file when the picture size has changed
  for a second; the previous file is held up to the new file's first frame, so the files together cover the whole
  session. The log gets `{"type": "camera", "event": "added" | "removed" | "gone"}` records and the `end` record lists
  every camera that took part (`TrackingLog.camera_events()`, `.cameras`).
- **One detection model for any number of cameras** (`sportstrack.detection.shared`): `YOLO.track` keeps a private
  copy of the weights per tracker, so memory grew with every camera. The weights are now loaded once per file and
  shared; every camera still has its own tracker (BoT-SORT / ByteTrack, own IDs), and the cameras of one frame set
  go through the model in one batched pass. Equal to the old per-camera models on real weights; set-ups it cannot
  reproduce (appearance re-identification, SAHI tiling) fall back to a model per camera. A camera whose detector
  fails is isolated and counted instead of stopping the session.
- **GUI.** The Cameras page is now **Sources**: connected cameras, streams and files, with *Check*, *Preview* and
  *Remove* per source and **Add stream or file** (the address is validated and the answer says plainly whether the source is connected right now). Saved sources live in
  `gui.json` (mode 0600) and are never sent to the browser; Settings can list the ones that are not connected so
  they can be managed. The start dialog offers *Connected* (its default whenever something is connected), a source
  that connects while a session runs is offered on the Live page with *Add* - or joins by itself - and every
  source has *Remove*; camera tabs, health and the mosaic only list sources that deliver. New API: `GET /api/sources`,
  `GET /api/sources/saved`, `POST /api/sources`, `POST /api/sources/remove`, `POST /api/sources/probe`,
  `GET /api/sources/snapshot.jpg`, `POST /api/session/sources`.
- **Replay follows the video across files**: a recording that continued in a new file (a source joined or left, or
  recording was switched off and on) used to show "No picture" after the first file. The server now picks the overlay
  file that covers the moment, one frame past a file's end counts as its last frame, and the page chooses the file
  by time. A session without events no longer shows an empty "Events" card.
- **Real inputs, end to end.** A video file, an HTTP MJPEG stream and an `rtsp://` stream (H.264 over TCP, served by a
  small RTSP relay of FFmpeg's packets, with a password in its address) that came up while the file was tracked were
  started, recorded (annotated + raw), tracked with real YOLOv8 weights and replayed through the GUI backend and in
  Chromium: a stream's tile appeared when it connected, went when it did and came back, the recording continued in
  new files at each change that Replay plays as one, and the log, raw files and summary agree frame for frame. About
  1.3 tracked frames per second on a 4-core CPU for two sources. Not verified here: a physical IP camera and real
  V4L2 hardware.
- **What the RTSP run found, fixed.** The capture log printed a stream's password in its "open failed" lines. Every
  label, `repr`, message and log line now shows `rtsp://***@host/...`; `mask_target` also hides `?password=`,
  `?token=`, `?key=` ... values; a stream given with `--devices` is named by its path or host - no longer by
  whatever stood in its address, which could be a user name, password or token. And FFmpeg hands over a second of
  read-ahead in one burst when a network stream opens: those stale frames all got the time they were read at and made
  the measured frame rate absurd (190 fps for a 30 fps camera), so they are dropped now.
- New `live` settings: `startup_grace_s`, `open_timeout_s`, `source_poll_s`, `retire_after_s`, `mosaic_max_width`,
  `raw_buffer_mb`. Tests: 139 new ones (630 in all) - registry, dynamic sessions, shared detection (including equivalence
  on stand-ins for the Ultralytics predictor), the sources API, the CLI, recorder roll-over, multi-file Replay - and the
  Chromium test grew to 16 steps (plugging cameras in and out, taking a source into a running session, Replay across
  files).

## 0.6.0

Track a video file - people and the ball - into plain text, and the first run on real footage.

- **`sportstrack track-video`** (`sportstrack.clip`): reads every frame of a clip in order (nothing dropped, unlike
  `live`, which paces a file like a camera), tracks people (pose + BoT-SORT IDs) and the ball, detects shot cuts and
  resets the trackers at them, and writes `tracking.txt` (every parameter in a commented header - run, software
  versions, video + SHA-256, detector weights + SHA-256 and thresholds, the tracker's resolved parameters, ball-tracker
  parameters - then `[players]`, `[ball]` and `[ball_candidates]` tables), `tracking.jsonl`, `players.csv` (with the 17
  keypoints), `ball.csv`, `ball_candidates.csv`, `mot_players.txt`, `parameters.yaml`, `config.yaml`, `summary.json`,
  `report.txt` and an annotated `overlay.mp4` (re-encoded as H.264 when `ffmpeg` is available).
- **`sportstrack.clipio`**: the text format (`sportstrack-clip-text 1`) and `read_clip_text`, which returns the header
  sections and the tables as plain Python values.
- `--detections tracking.jsonl` re-uses an earlier run's detections (and player IDs) so the ball tracker can be
  re-tuned and everything re-rendered in seconds without the networks; the new header records the replay and carries
  over the original detector parameters. `--note "..."` writes reviewer remarks into the header and the report.
- **`BallTracker2D`** (`filtering.ball_tracker2d`): an image-space Kalman + Hungarian ball tracker for a small, noisy,
  fast object - gated by speed and time since the last sighting, merges duplicate boxes, bridges gaps (reported as
  `predicted`) for as long as the sightings behind a track justify, drops tracks that leave the picture, counts a
  sighting on a person's box or keypoints (gloves, helmets, boots) for little, and picks the primary ball with
  hysteresis. `Ball2D` and an optional `ball_tracks` list per camera in 2D log frames (additive: `log_version` is
  unchanged and older readers ignore it).
- 2D overlay: large ID tags in the camera's own colours, thin skeletons, raw ball detections with their scores, the
  tracked ball (solid when detected, dashed when predicted) with a trail that follows one track only, and a
  configurable label. `YoloPoseTracker.reset()` forgets the tracker state at a cut.
- **First run of the Ultralytics wrappers on real weights** (a 10-second NFL broadcast clip, CPU): they ran without
  code changes. Findings, recorded in the README: players mostly hold their IDs (72 IDs for at most 18 people; 16
  tracks carry 66 % of the detections), and the stock COCO `sports ball` class does not find the football - its
  steadiest track on the clip follows what is most likely a penalty flag. A better ball detector is the next step.

## 0.5.0

Tracking many targets at once, and proof that it works.

- **Track-first player fusion** (`fusion.mode: tracks`, the new default; `legacy` keeps the old
  per-frame fuser).  Every player is a Kalman track that is reprojected into every camera and
  matched to detections by pose agreement; views that disagree with the fused pose are shed;
  single-camera sightings still update a track (anisotropic: tight across the line of sight, loose
  along it); unseen players coast, flagged `predicted`, and keep their ID; lost tracks are
  re-identified; phantoms from degenerate (collinear) camera pairs are rejected by negative evidence;
  duplicate tracks and split clusters are merged.  Online jersey-colour **team clustering**
  (`fusion.team_clusters`).
- **Equipment**: per-observation covariance from the camera geometry, an interacting-multiple-model
  filter (rest / manoeuvre / ballistic flight), a **carry hold** (a ball that vanishes next to a player
  keeps its ID and follows them), a hold for stationary equipment, and a gate that widens when
  frames were dropped.
- **Evaluation** (`sportstrack.evaluation`): CLEAR-MOT, IDF1, per-identity coverage / purity, ID
  switches while in contact, jitter, impossible jumps and speed spikes; MOTChallenge and ground-truth
  JSON loaders; ground-truth-free diagnostics (possible ID swaps, fragmentation, identity churn,
  flicker, gaps).
- **Simulated NFL-style play** (`sportstrack.football`): 22 players and 2 officials with bodies in
  contact, a four-man pile-up, geometric occlusion, a snapped / thrown / caught / lost ball, a second
  ball, detector noise, and the local trackers' ID swaps - with exact ground truth.
- `sportstrack benchmark` (runs it through the whole pipeline, writes report / ground truth / log /
  annotated video) and `sportstrack evaluate` (scores any `tracking.jsonl` or MOTChallenge file, or
  checks it without ground truth; `--min-idf1`, `--max-id-switches`, ... for CI).
- **Clear IDs**: large team-coloured number tags above every player (stacked in a scrum), team rings
  on the ground, ghosted drawing for players nobody sees, ball tags that say whose hands it is hidden
  in; a live top-down **field map** in the GUI; `sportstrack live --demo --demo-scene football` and a
  scene picker in the GUI start dialog.
- **Camera chooser** in the GUI's Live page: any one camera at full size (`POST /api/session/focus`, `/live/focus.mjpg`), so every ID tag is readable; `LiveSession.set_focus`.
- Equipment gates widen with the time since an item was last seen, and a confirmed track that continues a lost one is stitched back to it - a thrown ball that moves 2 m between frames (a slow pipeline) keeps its ID instead of being reborn while the old track sits frozen as a ghost.
- Football demo uses its detectors' own appearance features (not a histogram of the stick-figure picture), keeps team labels stable (the smallest group is always the last) and plays once instead of ping-ponging.
- Track log schema 0.2.0: `predicted`, `team`, filtered root and velocity, `held_by`.
- Fixes: crash in the sub-frame corrector when a detection shared no confident keypoint with its
  history; batched DLT triangulation (about 3x faster fusion).

## 0.4.0

- **Graphical interface** (`sportstrack gui`): a local, offline-capable web app in a Nordic design
  (light *Snow* and dark *Polar night* themes, accent colours, speed units, density) with Live,
  Sessions, Replay, Cameras and Settings pages; responsive down to phones.
- **Replay**: recorded video beside speed / joint-angle charts, a top-down track map, per-player
  distance, top speed and averages, exact values at the playhead, events, keyboard control and
  downloads (log, summary, parameters, video, CSV).
- Personal settings: 21 tracking parameters editable in the GUI (validated like the CLI, applied to
  GUI-started sessions) and a configurable sessions folder.
- `sportstrack gui --app` (standalone window), `--install-launcher` (application-menu entry),
  `--host` with automatic access token for network use.
- Recording markers in `tracking.jsonl` locate each recorded take on the session timeline.
- Live-session hooks for front ends (`LiveOptions.frame_sinks` / `on_result`,
  `LiveSession.set_recording`, `FramePublisher`).
- Request hardening: Host / Origin / content-type checks, token mode, strict CSP, id-only file access.

## 0.3.0

- **Live capture on Linux** (`sportstrack live`): connected V4L2 cameras (or RTSP / video files)
  tracked in real time, with the tracking drawn over the live picture - 3D for a calibrated rig,
  2D per camera otherwise.
- Live picture in a desktop window and / or as an MJPEG stream for a browser; recordable (annotated
  mosaic at a constant frame rate, optional raw per-camera streams with timestamp files), switchable
  while running.
- **Tracking text log**: crash-safe JSON Lines `tracking.jsonl` (header with the tracking
  parameters, one line per frame) next to `config.yaml` and `summary.json`; read it back with
  `sportstrack log info|show|csv` or `sportstrack.export.TrackingLog`.
- `sportstrack devices` lists connected capture devices (VIDIOC_QUERYCAP, optional probe).
- Timestamp-based multi-camera synchronisation of free-running cameras onto one reference instant,
  feeding the existing sub-frame correction; automatic re-open of dead cameras.
- `--demo` virtual cameras exercise the whole live stack without hardware or models.
- Shared per-camera fan-out (`fanout.py`) with fault isolation for both pipelines; `export.formats`
  accepts `jsonl`.

## 0.2.0

- **Sub-frame synchronisation**: every camera's 2D keypoints (and unambiguous equipment boxes) are
  moved to the ideal reference instant before fusion (`ingest/subframe.py`,
  `sync.subframe_interpolation`).
- **Ballistic equipment tracking**: free-flying labels (`filtering.ballistic_labels`, default
  `sports ball`) use a gravity-aware Kalman model for more accurate gap bridging.
- **Concurrent per-camera inference** (`runtime.workers`) and **fault isolation**: a single
  camera failing a frame no longer aborts the run; `runtime.max_camera_failures` consecutive
  failures do.
- **ChArUco intrinsic calibration** (`calibrate_from_charuco`, `calibrate-intrinsics --board charuco`).
- **Automatic device selection** (CUDA, then MPS, then CPU) when `device` is unset.
- Config validation (`validate_config`), `-v/-vv` logging in the CLI, progress logs.
- Restored `configs/` (`default.yaml`, `rig.example.yaml`, tennis landmark example).
- Packaging: `pyproject.toml`, ruff configuration, GitHub Actions CI, `py.typed`.

## 0.1.0

- Initial working skeleton of the five-stage multi-camera tracking pipeline.

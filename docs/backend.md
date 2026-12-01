# Running the Sportstrack backend

The backend is the tracking engine plus the server that carries the web interface and the API
(`sportstrack serve`, the same server as `sportstrack gui` without the browser). This page is for putting it on a
machine and keeping it there: installing it, configuring it, checking that it is ready, and finding out why it is not.

| You want | Use |
|---|---|
| a service on a Linux machine, started at boot, with one command | [the installer](#install-with-the-installer) |
| a container | [Docker Compose](#docker) |
| to run it by hand, in a terminal or from your own supervisor | [`sportstrack serve`](#running-it-by-hand) |

Everything is configured with `SPORTSTRACK_*` environment variables ([the table](#configuration)); flags win over
variables, variables win over saved settings.

## Install with the installer

On a Linux machine with Python 3.10 or newer (and `python3-venv` on Debian / Ubuntu):

```bash
# from a checkout
sudo ./packaging/install.sh                      # for every user: a service run by its own user, started at boot
./packaging/install.sh                           # for you only, no root: a user service, started when you log in

# or straight from GitHub (when the repository is public)
curl -fsSL https://raw.githubusercontent.com/NikzuPuhelin/Sportstrack/main/packaging/install.sh | sudo bash
```

It takes a few minutes (PyTorch is the big download) and does, in this order - each step can be switched off, and
running it again updates what is there and keeps your settings:

1. creates a Python environment of its own (`/opt/sportstrack`, or `~/.local/share/sportstrack/venv`); nothing is
   installed into the system Python;
2. installs Sportstrack with the detection stack (Ultralytics, PyTorch - the small CPU build unless an NVIDIA GPU
   is found);
3. puts `sportstrack` on your `PATH` (`/usr/local/bin` or `~/.local/bin`);
4. installs the systemd service and its settings file ([where things go](#where-things-go));
5. downloads the model files (about 72 MB) and checks every one against its checksum;
6. runs the readiness check, starts the service, waits until it answers, and prints how to open it.

Options (`./packaging/install.sh --help` has the same list):

| Option | Meaning |
|---|---|
| `--system` / `--user` | for every user (root; the default as root) or for you only (the default otherwise) |
| `--prefix DIR` | where the Python environment goes |
| `--source SRC` | what to install: a checkout, a `.whl` / `.tar.gz`, a URL or a pip requirement (default: this checkout, else GitHub's `main`; `--ref` picks a branch or tag) |
| `--cpu` / `--gpu` | PyTorch for CPUs only (~200 MB) or the build with CUDA that has kernels for this machine's GPU (several GB; `sportstrack gpu` chooses it from the GPU and the driver - the default wheel has none for GTX 9xx / 10xx, Titan V and V100 cards: [NVIDIA GPUs](gpu.md)); default: `--gpu` if `nvidia-smi` works |
| `--video-models` | also install what `sportstrack aivideo run --engine local` needs (diffusers, transformers ...; the video models download on first use, 5-50 GB) |
| `--without-models` | no detection stack: the demo and replay of recordings still work; the service is ready without models |
| `--no-weights` | do not download the model files now |
| `--weights-from SRC` | take the model files from a folder or mirror (offline installs) |
| `--no-service` | install the command only |
| `--listen ADDR` `--port N` | where the service listens (default `127.0.0.1:8765`; `0.0.0.0` = the network, with a token) |
| `--sessions DIR` | where sessions are written |
| `--autostart` | track every connected camera and stream by itself ([how](#tracking-that-starts-by-itself)) |
| `--no-start` | install the service but do not start it |
| `--dry-run` | show what would be done and change nothing |
| `--uninstall` [`--purge`] | remove it ([below](#uninstall)) |

A few examples:

```bash
sudo ./packaging/install.sh --listen 0.0.0.0 --autostart          # a tracking box on the network
./packaging/install.sh --without-models --no-service              # just the command, for replaying recordings
sudo ./packaging/install.sh --cpu --weights-from /mnt/usb/models  # no internet for the models
./packaging/install.sh --dry-run                                  # what would it do?
```

Without systemd (macOS, containers, WSL 1) the installer stops after the command and the model files and says so;
start the backend yourself with `sportstrack serve`.

**Opening it.** With `127.0.0.1` the address is `http://localhost:8765`. From another machine,
`ssh -L 8765:localhost:8765 user@the-machine` and open `http://localhost:8765` there. On the network
(`--listen 0.0.0.0`) the backend needs a token, made at the first start and kept in a file; `sportstrack token`
shows it:

```bash
sportstrack token --url --env-file /etc/sportstrack/sportstrack.env   # the link that signs a browser in
```

**Updating** is running the installer again. **Uninstalling**:

```bash
sudo ./packaging/install.sh --uninstall            # the service and the Python environment
sudo ./packaging/install.sh --uninstall --purge    # ... and the settings, the access token, the models and the cache
```

Your sessions (tracking files, recordings) are never deleted by it, and the `sportstrack` user stays
(`sudo userdel sportstrack` removes it).

### Where things go

| | system install (root) | user install |
|---|---|---|
| Python environment | `/opt/sportstrack` | `~/.local/share/sportstrack/venv` |
| command | `/usr/local/bin/sportstrack` | `~/.local/bin/sportstrack` |
| service | `/etc/systemd/system/sportstrack.service` | `~/.config/systemd/user/sportstrack.service` |
| **settings file** | `/etc/sportstrack/sportstrack.env` | `~/.config/sportstrack/sportstrack.env` |
| saved GUI settings, access token | `/var/lib/sportstrack/config/` | `~/.config/sportstrack/` |
| model files | `/var/lib/sportstrack/models/` | `~/.local/share/sportstrack/models/` |
| sessions | `/var/lib/sportstrack/sessions/` | `~/.local/share/sportstrack/sessions/` |
| cache (replay analysis; can be rebuilt) | `/var/cache/sportstrack/` | `~/.cache/sportstrack/` |
| runs as | user `sportstrack`, group `video` | you |
| started | at boot | at login (`loginctl enable-linger $USER` = at boot) |

Change a value in the settings file, then `sudo systemctl restart sportstrack` (`systemctl --user restart
sportstrack`). Logs: `journalctl -u sportstrack -f` (`journalctl --user -u sportstrack -f`).

The service waits up to 45 s when it is stopped: a running session is finished properly, so its tracking files get
their end records. It restarts after a crash (not after exit code 2 or 3: a wrong setting or a port in use is not
fixed by trying again - `systemctl status` shows it), and the system unit is sandboxed (read-only system, no new
privileges, only the camera devices) - `sportstrack service print` shows the files without installing anything.

`sportstrack service install | uninstall | status | print` does the service part by itself. On Windows the service is
the installer's *Background service* feature (the Windows service *Sportstrack*): [docs/windows.md](windows.md).

### Upgrading from ReplayMaster

The project was called ReplayMaster before 0.12. On a machine with an installation of that name, the installer (or
`sportstrack service install`) takes it over: the `replaymaster` service is stopped and removed, its settings file
becomes `sportstrack.env` (the `REPLAYMASTER_*` variables renamed, your values kept, your `systemctl edit` drop-ins
carried over), its files - the access token, the saved GUI settings, the models, the sessions, the cache - move to
the new folders above (for the system service: owned by the new `sportstrack` user; a sessions folder of your own
keeps its place and its name), and its Python environment is removed. The old `replaymaster` user stays:
`sudo userdel replaymaster` removes it.

Without the installer nothing is moved, and nothing breaks: `REPLAYMASTER_*` variables are still read (a
`SPORTSTRACK_*` one wins) and the `replaymaster` folders (`~/.config/replaymaster` ...) are still used while there is
no `sportstrack` one. `sportstrack doctor` lists what still has the old name and how to rename it. With Docker the
compose project, its volume and its variables are renamed too: copy the old volume over once, as
`docker-compose.yml` shows.

## Docker

```bash
docker compose up -d --build         # CPU-only PyTorch, model files included in the image
docker compose ps                    # "healthy" once the models and folders are in place
docker compose exec sportstrack sportstrack token --url --link-host localhost    # the link to open
docker compose down                  # a running session is finished first (45 s grace)
```

Settings go in a `.env` file next to `docker-compose.yml`: `SPORTSTRACK_BIND=0.0.0.0` publishes the port on the
network (the default is `127.0.0.1`), `SPORTSTRACK_PORT`, `SPORTSTRACK_TOKEN` (a fixed token; otherwise one is made
once and kept in the data volume), `SPORTSTRACK_AUTOSTART=1`, `VIDEO_GID` (see below). The container runs as an
unprivileged user, listens on `0.0.0.0:8765` inside (so it always has a token) and keeps everything it writes in the
`/data` volume.

* **USB cameras.** Pass the device files and the group that may open them: uncomment `devices:` in the compose file
  and set `VIDEO_GID` to the group id of `/dev/video0` on the host (`stat -c %g /dev/video0`; the default is 44).
  `docker compose exec sportstrack v4l2-ctl --list-devices` shows what the container sees. Network cameras
  (`rtsp://`, `http://`) need none of this.
* **A folder instead of the volume** (`./data:/data`) must belong to uid 10001: `sudo chown -R 10001:10001 ./data`.
* **GPU.** Build with the default PyTorch (`TORCH_INDEX=` in `.env`) and give the container the GPU (the commented
  `deploy:` block; the NVIDIA container toolkit must be installed on the host).
* **Build variants** (build arguments of the `Dockerfile`): `TORCH_INDEX` (`""` = default CUDA build), `BAKE_MODELS=0`
  (leave the model files out; mount them or let `sportstrack models fetch` fill a volume at
  `/opt/sportstrack/models`), `EXTRAS=` with `REQUIRE_MODELS=0` (no detection stack: a small image for replay).
* The image's health check is `sportstrack health --ready`.

## Running it by hand

```bash
sportstrack serve                                      # 127.0.0.1:8765, settings from SPORTSTRACK_* variables
SPORTSTRACK_HOST=0.0.0.0 sportstrack serve --autostart
sportstrack serve --env-file /etc/sportstrack/sportstrack.env   # with a service's settings
python -m sportstrack serve                            # the same, without the command on the PATH
```

`serve` prints log lines on stdout, makes the access token once if the backend listens beyond this machine, checks
readiness at start (problems are logged with their fix), and stops cleanly on `SIGTERM` / `SIGINT`: a running
session is finished first.

| Exit code | Meaning |
|---|---|
| 0 | stopped cleanly |
| 2 | could not start: a malformed setting, the port is in use, the token file cannot be read |
| 3 | `--strict-start` and a readiness check fails |

`sportstrack serve --help` lists the flags: `--host --port --token --token-file --sessions --allow-host --log-level
--autostart/--no-autostart --no-record --no-require-models --strict-start --env-file`.

## Configuration

| Variable | Meaning | Default |
|---|---|---|
| `SPORTSTRACK_HOST` | address `serve` listens on (`0.0.0.0` = every interface) | `127.0.0.1` |
| `SPORTSTRACK_PORT` | port | `8765` |
| `SPORTSTRACK_TOKEN` | access token (required beyond this machine) | made once, kept in the token file |
| `SPORTSTRACK_TOKEN_FILE` | file the token is read from / made in (mode 600) | `<config dir>/token` |
| `SPORTSTRACK_ALLOW_HOSTS` | more `Host` names to accept, comma separated (a name in DNS, a reverse proxy) | none |
| `SPORTSTRACK_SESSIONS_DIR` | where sessions (tracking files, recordings) are written | saved setting, else `./out/live` |
| `SPORTSTRACK_CONFIG_DIR` | saved settings (`gui.json`) and the token | `~/.config/sportstrack` |
| `SPORTSTRACK_DATA_DIR` | what the backend produces and downloads | `~/.local/share/sportstrack` |
| `SPORTSTRACK_MODELS_DIR` | model files | `<data dir>/models` |
| `SPORTSTRACK_MODELS_URL` | mirror to download the model files from (a folder or an `http(s)` URL) | the Ultralytics release |
| `SPORTSTRACK_CACHE_DIR` | what can be rebuilt (replay analysis) | `~/.cache/sportstrack` |
| `SPORTSTRACK_LOG_LEVEL` | `debug`, `info`, `warning`, `error` | `info` |
| `SPORTSTRACK_AUTOSTART` | track every connected camera and stream when nothing is running | off |
| `SPORTSTRACK_AUTOSTART_RECORD` | ... and record the annotated video | on |
| `SPORTSTRACK_REQUIRE_MODELS` | `/readyz` says not ready while the models are missing | on |

Values for switches: `1 true yes on` / `0 false no off`. A malformed value stops `serve` with a message that names
the variable; `sportstrack doctor` reports it too. The tracking parameters themselves (models, thresholds ...) are
the saved settings of the GUI (`gui.json` in the config dir) - set them once in Settings, or edit the file.

## Checking readiness

```bash
sportstrack doctor                          # everything, with the fix for every problem
sportstrack doctor --json                   # for scripts
sportstrack doctor --env-file /etc/sportstrack/sportstrack.env    # with the service's settings
sportstrack doctor --online                 # also: can the model download host be reached?
sportstrack doctor --quick                  # without reading the model files to verify them
```

Exit code 0 = ready (warnings are shown, not failed), 2 = something fails, 1 = warnings with `--strict`. Every
line is `ok`, `warn`, `fail` or `skip`; a problem comes with the command that fixes it.

| Check | Looks at | Fails / warns when |
|---|---|---|
| `python` | the interpreter | older than 3.10 |
| `platform` | the operating system | not Linux (cameras are Linux-only; the rest works) |
| `packages` | numpy, scipy, OpenCV, PyYAML, the web interface files | one does not import - with the usual cause, e.g. OpenCV needing `libGL` |
| `opencv` | video support (FFmpeg, V4L2) | missing, or `opencv-python` and `opencv-python-headless` installed together |
| `models` | Ultralytics and PyTorch, and which device they would use | not installed (fail; a warning with `SPORTSTRACK_REQUIRE_MODELS=0`) |
| `weights` | the model files the tracking is configured for | missing or damaged (checked against their checksums) |
| `hardware` | CPU cores, RAM, bfloat16 units | little RAM (warning) |
| `gpu` | NVIDIA GPUs, and whether the installed PyTorch has kernels for them | a GPU that PyTorch cannot use (CPU-only build, no kernels for this generation, a driver too old for the build): warning, with the pip command that fixes it; no GPU: skipped |
| `cameras` | connected capture devices | one is connected but cannot be opened (permissions - with the fix) |
| `ffmpeg` | the `ffmpeg` binary | missing (warning; optional: annotated clips of `track-video` stay MPEG-4 without it) |
| `storage` | the sessions folder: writable, free space | not writable (fail), under 5 GiB free (warning), under 200 MiB (fail) |
| `settings` | the `SPORTSTRACK_*` variables and `gui.json` | malformed |
| `security` | listening address and token | a token file others can read |
| `port` | the listening port | already in use |
| `network` | the model download host (`--online` only) | not reachable |

## Health endpoints

For systemd, Docker, load balancers, Kubernetes and monitoring. Both answer `GET` and `HEAD`, need no token and no
particular `Host` name, send `Cache-Control: no-store`, and tell nothing beyond what is shown here.

| Endpoint | Answer |
|---|---|
| `/healthz` | `200 {"status": "ok", "version": "..."}` while the process serves requests (liveness) |
| `/readyz` | `200` or `503` with `{"ready": true, "checks": {"packages": "ok", "models": "ok", "weights": "ok", "storage": "ok", "settings": "ok"}}`: whether it can do its job (readiness; kept for 5 s, so asking every second costs nothing) |
| `/api/backend` | behind the token: version, pid, uptime, the running session's state and the full report of the checks with their fixes |

```bash
sportstrack health                    # alive?  (exit code 0 = yes)
sportstrack health --ready            # ready?  names what is missing when it is not
sportstrack health --wait 60 --ready # wait up to a minute for it (installers, CI)
curl -H "Authorization: Bearer $(cat /var/lib/sportstrack/config/token)" http://host:8765/api/backend
```

`sportstrack health` reads the address from the same settings (or `--url`) and never goes through a proxy. A
Kubernetes pod:

```yaml
livenessProbe:  { httpGet: { path: /healthz, port: 8765 }, periodSeconds: 30 }
readinessProbe: { httpGet: { path: /readyz,  port: 8765 }, periodSeconds: 10 }
```

## Security

* By default the backend listens on `127.0.0.1` only and needs no token. On any other address (`0.0.0.0`, a LAN
  address) it **requires an access token**: made once with `secrets.token_urlsafe`, kept in the token file (mode 600)
  so that a link keeps working across restarts, never written to the log (the log says where it is). Give your own with
  `SPORTSTRACK_TOKEN`. To rotate it, delete the token file and restart.
* A browser signs in with the link (`/?token=...` sets a cookie); scripts send `Authorization: Bearer <token>`.
  `sportstrack token [--url]` shows what the token file holds (to whoever may read that file).
* Every request must name this machine in its `Host` header (blocks DNS rebinding) - add other names, such as one in
  DNS or a reverse proxy's, with `SPORTSTRACK_ALLOW_HOSTS`. State-changing requests must be same-origin JSON.
* **The server speaks plain HTTP.** On an untrusted network put a TLS-terminating reverse proxy in front of it
  (and keep `SPORTSTRACK_HOST=127.0.0.1`); the proxy must pass the live picture through unbuffered. Do not expose the
  port to the internet directly.
* The system service runs as an unprivileged user in a sandbox; cameras are the only devices it may open.

## Models

The tracking needs two model files: `yolov8m-pose.pt` (people) and `yolov8s.pt` (balls, rackets ...). They are
Ultralytics' official release files; the installer, the image and `sportstrack models fetch` download them into the
models folder and compare every download with the checksum this project was developed with - a file that does not
match is never used. A tracking session that needs a missing file fetches it itself.

```bash
sportstrack models list                           # what is there, what is missing
sportstrack models fetch                          # the two defaults
sportstrack models fetch --all                    # also yolov8x.pt, yolov8s-pose.pt, yolov8n-pose.pt
sportstrack models verify                         # check what is there against the checksums
sportstrack models fetch --from /mnt/usb/models   # offline: copy from a folder (checked the same way)
SPORTSTRACK_MODELS_URL=http://mirror.lan/models/ sportstrack models fetch    # from a mirror inside your network
```

Your own weights: put the file in the models folder and name it in the tracking parameters (a file that is not on
the list is used as it is, without a checksum).

## Cameras

* USB cameras need access to `/dev/video*`: the system service runs in the group `video`; a user service runs as
  you (`ls -l /dev/video0` shows the group; `sudo usermod -aG video $USER`, then log in again). `sportstrack doctor`
  names a camera that is connected but cannot be opened, with the fix.
* Network cameras and files are added in the GUI (the Sources page; `sportstrack sources` lists what is connected);
  they are saved on that machine and a password in an address is never shown anywhere.

### Tracking that starts by itself

With `SPORTSTRACK_AUTOSTART=1` (`--autostart`) the backend keeps tracking: whenever nothing is running and a camera
or a stream is connected, a session starts on all of them (`follow` mode: sources that connect later join, sources that
go away leave) and records the annotated video unless `SPORTSTRACK_AUTOSTART_RECORD=0`. Video files are not started
by it (a file is tracked once and the session ends). A session that is **stopped by hand stays stopped** until someone
starts one by hand. A session that ends or cannot start is tried again after 10 s, with the pause doubling at every
failure up to 5 minutes; one that ran for a minute before failing starts the pauses over. Each step is in the log.

## Troubleshooting

| Symptom | Look at |
|---|---|
| `/readyz` is `503` | `sportstrack health --ready` names the failing check; `sportstrack doctor` gives the fix. Usually the model files (`sportstrack models fetch`) |
| the service does not start | `systemctl status sportstrack`, `journalctl -u sportstrack -n 50`; `sportstrack serve --env-file /etc/sportstrack/sportstrack.env` as the `sportstrack` user shows the same thing in a terminal |
| "address already in use" (exit code 2) | something else listens on the port: `ss -ltnp \| grep :8765`; change `SPORTSTRACK_PORT` |
| `ImportError: libGL.so.1` | `pip install ultralytics` brought the full OpenCV along with the headless one: `pip uninstall -y opencv-python opencv-python-headless && pip install opencv-python-headless` (the installer and the image do this for you) |
| no camera, or "permission denied" | the `video` group (see [Cameras](#cameras)); in Docker the `devices:` and `VIDEO_GID` of the compose file |
| 401 from a script | send `Authorization: Bearer <token>`; `sportstrack token` shows the token |
| 403 "unexpected Host header" | the name you use is not known: add it to `SPORTSTRACK_ALLOW_HOSTS` |
| a user service does not start at boot | `loginctl enable-linger $USER`; a user service needs a systemd login session |
| tracking is slow | it is a CPU/GPU limit, not the server: see *Speed* in the README (`sportstrack doctor` shows whether the machine has bfloat16 units or a GPU) |
| the models are re-downloaded at every start | `SPORTSTRACK_MODELS_DIR` points at a folder that is not kept (a container without a volume) |

## Verification status

Exercised for this release: the readiness checks against many simulated machines (unit tests) and on this
machine; the headless backend end to end with the real YOLOv8 weights (`serve` on `0.0.0.0` with a made token and
`Authorization: Bearer`, `/healthz` and `/readyz` with the real models, autostart on a saved MJPEG stream playing the
real clip, a session stopped by hand staying stopped, `SIGTERM` finishing the tracking files cleanly); the verified model
downloads over TLS from GitHub and from a folder, including a tampered file being detected and repaired; the
installer in a user environment (a real install, `--dry-run`, `--uninstall` and its refusals); the generated systemd
units with `systemd-analyze verify`; `docker compose config` on the compose file.
**Not verified here:** building and running the Docker image (no Docker daemon was available), the service actually
being started by systemd (the test machine is not booted with it) and the system install as root on a systemd host,
the CPU-only PyTorch index (the host is blocked in the test environment), macOS, and a TLS reverse proxy in front of the
live picture. Expect small fixes on first contact with your machine; `sportstrack doctor` is the place to start.

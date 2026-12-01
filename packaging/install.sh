#!/usr/bin/env bash
# Sportstrack backend installer.
#
#   ./packaging/install.sh                      from a checkout: installs this version
#   curl -fsSL https://raw.githubusercontent.com/NikzuPuhelin/Sportstrack/main/packaging/install.sh | sudo bash
#   ./packaging/install.sh --help               every option
#
# What it does, in order (and can be run again at any time: it updates what is there and keeps your settings):
#   1. a Python environment of its own (a venv) - nothing is installed into the system Python
#   2. Sportstrack and, unless --without-models, the detection stack (PyTorch, Ultralytics)
#   3. the `sportstrack` command on your PATH
#   4. a systemd service with its settings file (unless --no-service)
#   5. the model files, downloaded and checked against their checksums (unless --no-weights)
#   6. a readiness check, then the service is started and asked whether it is up
#
# Remove it again with:  ./packaging/install.sh --uninstall     (--purge: also settings and models)
#
# An installation of the project's old name (ReplayMaster, before 0.12) is taken over: its service is replaced, its
# settings and files move to the new folders and its Python environment is removed.

set -eEuo pipefail
umask 022 # the service user must be able to read what root installs

REPO="NikzuPuhelin/Sportstrack"
LEGACY_NAME="replaymaster" # the project's name before 0.12: an installation of that name is taken over
MIN_PYTHON="3.10"

usage() {
  cat <<'EOF'
Usage: install.sh [options]

Installs the Sportstrack tracking backend: a Python environment, the detection models, a `sportstrack`
command and (on Linux with systemd) a service that starts at boot / at login.  Safe to run again; an
installation of the old name (ReplayMaster) is taken over.

Where
  --system            for every user, as root: /opt/sportstrack, a system service run by its own user
                      `sportstrack` (default when run as root)
  --user              for you only, no root: ~/.local/share/sportstrack, a user service (default otherwise)
  --prefix DIR        where the Python environment goes (default: see above)

What
  --source SRC        what to install: a checkout folder, a .whl / .tar.gz, a git+https:// or http(s):// URL,
                      or a pip requirement.  Default: this checkout when the script is run from one,
                      otherwise GitHub's current `main` (see --ref)
  --ref REF           branch, tag or commit to install from GitHub (default: main)
  --cpu | --gpu       PyTorch for CPUs only (a ~200 MB download) or the build with CUDA that has kernels for this
                      machine's GPU (several GB; `sportstrack gpu` chooses it from the GPU and the driver: the
                      default wheel has none for GTX 9xx / 10xx, Titan V and V100 cards).
                      Default: --gpu when `nvidia-smi` works, else --cpu
  --video-models      also install what `sportstrack aivideo run --engine local` needs (diffusers, transformers,
                      accelerate ...); the video models themselves are downloaded on first use (5-50 GB)
  --without-models    do not install the detection stack: the demo and replay of recordings still work
  --no-weights        do not download the model files now (`sportstrack models fetch` does it later;
                      the first tracking session would otherwise fetch what it needs)
  --weights-from SRC  take the model files from a folder or an http(s) mirror instead of GitHub (offline installs)

The service
  --no-service        no service: only the command
  --listen ADDR       address to listen on (default 127.0.0.1: this machine only; 0.0.0.0: the network - an
                      access token is then required and made for you)
  --port N            port (default 8765)
  --sessions DIR      where sessions (tracking files, recordings) are written
  --autostart         track every camera and stream that is connected, by itself
  --no-start          install the service but do not start it

Other
  --dry-run           show what would be done, change nothing
  --uninstall         remove the service and the Python environment (not your sessions)
  --purge             with --uninstall: also remove the settings, the access token, the models and the cache
  -h, --help          this text

Without systemd (macOS, containers) the installer stops after the command and the model files; start the
backend with `sportstrack serve`.  Docker: see docker-compose.yml.
EOF
}

# ----------------------------------------------------------------------------- small helpers

if [ -t 1 ]; then
  BOLD=$'\033[1m'
  DIM=$'\033[2m'
  RESET=$'\033[0m'
else
  BOLD="" DIM="" RESET=""
fi

DRY_RUN=0
STAGE=""
# the copy of a checkout that pip builds from is removed again
trap '[ -z "$STAGE" ] || rm -rf "$STAGE"' EXIT

say() { printf '%s\n' "$*"; }
step() { printf '\n%s==> %s%s\n' "$BOLD" "$*" "$RESET"; }
note() { printf '    %s%s%s\n' "$DIM" "$*" "$RESET"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

# an unexpected failure (a plain command that fails) says where the installer stopped
trap 'printf "error: the installer stopped at line %s (%s)\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

# run COMMAND...: do it - or, with --dry-run, say what would be done
run() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '    (dry run) '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

have() { command -v "$1" >/dev/null 2>&1; }

# ----------------------------------------------------------------------------- finding things out

# a Python of at least $MIN_PYTHON
find_python() {
  local candidate
  for candidate in "${PYTHON:-}" python3.13 python3.12 python3.11 python3.10 python3 python; do
    [ -n "$candidate" ] || continue
    have "$candidate" || continue
    if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

python_hint() {
  if [ -r /etc/debian_version ]; then
    say "  Debian / Ubuntu:  sudo apt-get install -y python3 python3-venv"
  elif [ -r /etc/fedora-release ] || [ -r /etc/redhat-release ]; then
    say "  Fedora / RHEL:    sudo dnf install -y python3"
  elif [ "$(uname -s)" = Darwin ]; then
    say "  macOS:            brew install python@3.12"
  else
    say "  install Python $MIN_PYTHON or newer (with the venv module), or point PYTHON=/path/to/python at one"
  fi
}

has_gpu() { have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; }

# systemd is what runs this machine (the test sd_booted() makes); SPORTSTRACK_ASSUME_SYSTEMD=1 is for the tests
has_systemd() { [ "${SPORTSTRACK_ASSUME_SYSTEMD:-}" = 1 ] || { [ -d /run/systemd/system ] && have systemctl; }; }

# absolute_path PATH: PATH made absolute (it must exist)
absolute_path() {
  if [ -d "$1" ]; then
    (cd "$1" && pwd)
  else
    printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"
  fi
}

# spec_with_extras SRC EXTRAS: the pip requirement for SRC with [EXTRAS] ("" = none)
spec_with_extras() {
  local src="$1" extras="$2"
  if [ -e "$src" ]; then
    src="$(absolute_path "$src")"
    if [ -n "$extras" ]; then printf '%s[%s]' "$src" "$extras"; else printf '%s' "$src"; fi
    return
  fi
  case "$src" in
    http://* | https://* | git+*)
      if [ -n "$extras" ]; then printf 'sportstrack[%s] @ %s' "$extras" "$src"; else printf 'sportstrack @ %s' "$src"; fi
      ;;
    *)
      if [ -n "$extras" ]; then
        printf '%s' "$src" | sed -E "s/^([A-Za-z0-9._-]+)(.*)\$/\\1[$extras]\\2/"
      else
        printf '%s' "$src"
      fi
      ;;
  esac
}

# ----------------------------------------------------------------------------- the old name

# legacy_prefix: where an installation of the old name keeps its Python environment
legacy_prefix() {
  if [ "$MODE" = system ]; then
    printf '%s' "/opt/$LEGACY_NAME"
  else
    printf '%s' "${XDG_DATA_HOME:-$HOME/.local/share}/$LEGACY_NAME/venv"
  fi
}

# legacy_unit: the unit file of a service of the old name
legacy_unit() {
  if [ "$MODE" = system ]; then
    printf '%s' "/etc/systemd/system/$LEGACY_NAME.service"
  else
    printf '%s' "$HOME/.config/systemd/user/$LEGACY_NAME.service"
  fi
}

# remove_legacy_env: the Python environment of an installation of the old name, once this one is in place (the
# service step has replaced its service and moved its files; one that still runs from it is left alone)
remove_legacy_env() {
  local old
  old="$(legacy_prefix)"
  if [ "$old" = "$PREFIX" ] || [ ! -f "$old/pyvenv.cfg" ]; then return 0; fi
  step "The installation of the old name (ReplayMaster)"
  if [ -f "$(legacy_unit)" ] && [ "$DRY_RUN" = 0 ]; then
    note "its service still runs from $old, so that stays: \`sportstrack service install --$MODE\` replaces the service, then run this again"
    return 0
  fi
  run rm -rf "$old"
  if [ "$MODE" = user ] && [ "$DRY_RUN" = 0 ]; then
    rmdir "$(dirname "$old")" 2>/dev/null || true # the old folder, when nothing else is left in it
  fi
  say "  removed its Python environment: $old"
}

# ----------------------------------------------------------------------------- uninstall

uninstall() {
  local sc="$PREFIX/bin/sportstrack" unit env_file state link old_prefix old_unit old_env old_state
  step "Removing Sportstrack ($MODE)"
  case "$PREFIX" in
    "" | / | /usr | /usr/local | /opt | /home | "$HOME") die "refusing to remove $PREFIX" ;;
  esac
  old_prefix="$(legacy_prefix)"
  old_unit="$(legacy_unit)"
  if [ "$MODE" = system ]; then
    [ "$(id -u)" = 0 ] || [ "$DRY_RUN" = 1 ] || die "--system needs root: run it with sudo"
    unit=/etc/systemd/system/sportstrack.service
    env_file=/etc/sportstrack/sportstrack.env
    state=/var/lib/sportstrack
    link=/usr/local/bin/sportstrack
    old_env="/etc/$LEGACY_NAME/$LEGACY_NAME.env"
    old_state="/var/lib/$LEGACY_NAME"
  else
    unit="$HOME/.config/systemd/user/sportstrack.service"
    env_file="$HOME/.config/sportstrack/sportstrack.env"
    state="${XDG_DATA_HOME:-$HOME/.local/share}/sportstrack"
    link="$HOME/.local/bin/sportstrack"
    old_env="$HOME/.config/$LEGACY_NAME/$LEGACY_NAME.env"
    old_state="${XDG_DATA_HOME:-$HOME/.local/share}/$LEGACY_NAME"
  fi
  if [ -x "$sc" ]; then # (it removes a service of the old name too)
    local args=(service uninstall "--$MODE")
    [ "$PURGE" = 1 ] && args+=(--purge)
    run "$sc" "${args[@]}" || warn "the service could not be removed with $sc"
  else
    local ctl=(systemctl) name u e
    [ "$MODE" = user ] && ctl+=(--user)
    for name in sportstrack "$LEGACY_NAME"; do
      if [ "$name" = sportstrack ]; then u="$unit" e="$env_file"; else u="$old_unit" e="$old_env"; fi
      [ -f "$u" ] || continue
      run "${ctl[@]}" disable --now "$name" || true
      run rm -f "$u"
      [ "$PURGE" = 1 ] && run rm -f "$e"
      run "${ctl[@]}" daemon-reload || true
    done
  fi
  if [ -L "$link" ] && { [ "$(readlink "$link")" = "$sc" ] || [ "$(readlink "$link")" = "$old_prefix/bin/sportstrack" ]; }; then
    run rm -f "$link"
  fi
  if [ -d "$PREFIX" ]; then
    [ -f "$PREFIX/pyvenv.cfg" ] || die "$PREFIX is not a Python environment: not removing it"
    run rm -rf "$PREFIX"
    say "  removed $PREFIX"
  fi
  if [ "$old_prefix" != "$PREFIX" ] && [ -f "$old_prefix/pyvenv.cfg" ]; then
    run rm -rf "$old_prefix"
    say "  removed $old_prefix (the old name)"
  fi
  if [ "$PURGE" = 1 ]; then
    local gone=() p
    if [ "$MODE" = system ]; then
      gone=(/etc/sportstrack /var/cache/sportstrack "$state/config" "$state/models")
      for p in "/etc/$LEGACY_NAME" "/var/cache/$LEGACY_NAME" "$old_state/config" "$old_state/models"; do
        if [ -e "$p" ]; then gone+=("$p"); fi
      done
    else
      gone=("$HOME/.config/sportstrack" "$HOME/.cache/sportstrack" "$state/models")
      for p in "$HOME/.config/$LEGACY_NAME" "$HOME/.cache/$LEGACY_NAME" "$old_state/models"; do
        if [ -e "$p" ]; then gone+=("$p"); fi
      done
    fi
    run rm -rf "${gone[@]}"
    say "  removed the settings, the access token, the models and the cache"
  fi
  say
  say "Your sessions were not touched: ${SESSIONS:-$state/sessions}"
  if [ -d "$old_state/sessions" ]; then say "  (and those from before the rename: $old_state/sessions)"; fi
  if [ "$MODE" = system ]; then
    say "(the service user \`sportstrack\` stays; remove it with: sudo userdel sportstrack)"
    if id "$LEGACY_NAME" >/dev/null 2>&1; then say "(so does the old one: sudo userdel $LEGACY_NAME)"; fi
  fi
}

# ----------------------------------------------------------------------------- the install

install() {
  local py version sc="$PREFIX/bin/sportstrack" link env_file="" models_dir=""
  local service_ok=0 have_env=0 doctor_rc=0 started=0
  local envopt=() doctor_opts=() ctl=(systemctl)
  [ "$MODE" = user ] && ctl+=(--user)

  step "Sportstrack backend installer"
  py="$(find_python)" || {
    printf 'error: Python %s or newer was not found.\n' "$MIN_PYTHON" >&2
    python_hint >&2
    exit 1
  }
  version="$("$py" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
  say "  mode:     $MODE"
  say "  python:   $py ($version)"
  say "  prefix:   $PREFIX"
  say "  source:   $SOURCE"
  if [ "$WITH_MODELS" = 1 ]; then say "  PyTorch:  $TORCH build (--cpu / --gpu to choose)"; fi
  if [ "$DRY_RUN" = 1 ]; then say "  (dry run: nothing is changed)"; fi

  if [ "$MODE" = system ] && [ "$(id -u)" != 0 ] && [ "$DRY_RUN" = 0 ]; then
    die "--system needs root: run it with sudo (or use --user for an install in your home folder)"
  fi
  if [ "$WITH_SERVICE" = 1 ] && ! has_systemd; then
    warn "systemd is not running here: installing the command only (no service). Start the backend with: sportstrack serve"
    WITH_SERVICE=0
  fi
  if [ "$MODE" = system ]; then link=/usr/local/bin/sportstrack; else link="$HOME/.local/bin/sportstrack"; fi
  if [ "$WITH_MODELS" = 0 ] || [ "$FETCH_WEIGHTS" = 0 ]; then
    doctor_opts+=(--no-require-models) # (missing models are then a note, not a failure)
  fi

  # ---- 1. the environment
  step "1. Python environment"
  if [ -f "$PREFIX/pyvenv.cfg" ] && [ -x "$PREFIX/bin/python" ]; then
    say "  using the environment that is already there"
  else
    run mkdir -p "$(dirname "$PREFIX")"
    if ! run "$py" -m venv "$PREFIX"; then
      printf 'error: could not create a Python environment in %s.\n' "$PREFIX" >&2
      python_hint >&2
      exit 1
    fi
  fi
  local pip=("$PREFIX/bin/python" -m pip --disable-pip-version-check)
  run "${pip[@]}" install --quiet --upgrade pip

  # ---- 2. the package
  if [ "$WITH_MODELS" = 1 ] && [ "$TORCH" = cpu ] && [ "$(uname -s)" = Linux ]; then
    step "2a. PyTorch (CPU build)"
    note "a few hundred MB: this takes a minute or two"
    run "${pip[@]}" install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu
  fi
  if [ "$WITH_MODELS" = 1 ]; then step "2. Sportstrack and the detection stack"; else step "2. Sportstrack"; fi
  local extras="" pip_source="$SOURCE"
  if [ "$WITH_MODELS" = 1 ]; then extras="models"; fi
  if [ "$VIDEO_MODELS" = 1 ]; then extras="${extras:+$extras,}gpu"; fi
  if [ -d "$SOURCE" ] && [ -f "$SOURCE/pyproject.toml" ] && [ "$DRY_RUN" = 0 ]; then
    # pip builds in the folder it installs from: build from a copy, so that a checkout (perhaps yours, installed
    # with sudo) is not left with build folders that belong to root
    STAGE="$(mktemp -d)"
    cp -R "$SOURCE/pyproject.toml" "$SOURCE/src" "$STAGE/"
    if [ -f "$SOURCE/README.md" ]; then cp "$SOURCE/README.md" "$STAGE/"; fi
    find "$STAGE" -name __pycache__ -type d -prune -exec rm -rf {} +
    pip_source="$STAGE"
  fi
  if [ "$WITH_MODELS" = 1 ] && [ "$TORCH" = gpu ] && [ "$(uname -s)" = Linux ]; then
    step "2a. PyTorch for this machine's GPU"
    if [ "$DRY_RUN" = 1 ]; then
      note "(dry run) the build is chosen from the GPU and the driver: sportstrack gpu --torch-index"
    else
      local torch_index=""
      # the package first: it knows which build has kernels for these GPUs
      run "${pip[@]}" install --quiet --upgrade "$(spec_with_extras "$pip_source" "")"
      if torch_index="$("$sc" gpu --torch-index 2>&1)"; then
        case "$torch_index" in
          */cpu) torch_index="" ;; # no GPU is visible (yet): keep the default build, which has CUDA
        esac
      else
        warn "no PyTorch build is known for these GPUs: $torch_index"
        torch_index=""
      fi
      if [ -n "$torch_index" ]; then
        note "PyTorch from $torch_index (several GB: this takes a few minutes)"
        run "${pip[@]}" install --quiet torch torchvision --index-url "$torch_index"
      else
        note "the default PyTorch build is installed (run: sportstrack gpu)"
      fi
    fi
  fi
  run "${pip[@]}" install --quiet --upgrade "$(spec_with_extras "$pip_source" "$extras")"
  if [ "$WITH_MODELS" = 1 ]; then
    # Ultralytics asks for `opencv-python` next to our `opencv-python-headless`: the two write the same files over
    # each other, and the full one needs libGL, which a server does not have.  Keep only the headless build.
    if [ "$DRY_RUN" = 1 ]; then
      note "(dry run) if both OpenCV builds are installed, only opencv-python-headless is kept"
    elif "${pip[@]}" show opencv-python >/dev/null 2>&1; then
      local cv_version
      cv_version="$("${pip[@]}" show opencv-python-headless 2>/dev/null | sed -n 's/^Version: //p')"
      note "keeping one OpenCV build (opencv-python-headless${cv_version:+ $cv_version})"
      "${pip[@]}" uninstall -y --quiet opencv-python opencv-python-headless
      "${pip[@]}" install --quiet "opencv-python-headless${cv_version:+==$cv_version}"
    fi
  fi
  if [ "$DRY_RUN" = 0 ]; then
    say "  installed: $("$sc" --version)"
  fi

  # ---- 3. the command
  step "3. The sportstrack command"
  if [ -e "$link" ] && [ ! -L "$link" ]; then
    warn "$link exists and is not a link made by an installer: left alone. Run $sc (or remove that file and run this again)"
  else
    run mkdir -p "$(dirname "$link")"
    run ln -sfn "$sc" "$link"
    say "  $link -> $sc"
    case ":$PATH:" in
      *":$(dirname "$link"):"*) ;;
      *) note "$(dirname "$link") is not in your PATH: add it, or run $sc" ;;
    esac
  fi

  # ---- 4. the service
  step "4. Service"
  if [ "$WITH_SERVICE" = 1 ]; then
    if [ "$MODE" = system ]; then env_file=/etc/sportstrack/sportstrack.env; else env_file="$HOME/.config/sportstrack/sportstrack.env"; fi
    if [ -f "$env_file" ]; then have_env=1; fi
    local svc=("$sc" service install "--$MODE")
    [ -n "$LISTEN" ] && svc+=(--listen "$LISTEN")
    [ -n "$PORT" ] && svc+=(--port "$PORT")
    [ -n "$SESSIONS" ] && svc+=(--sessions "$SESSIONS")
    [ "$AUTOSTART" = 1 ] && svc+=(--autostart)
    [ "$WITH_MODELS" = 0 ] && svc+=(--no-require-models)
    if [ "$have_env" = 1 ] && { [ -n "$LISTEN" ] || [ -n "$PORT" ] || [ -n "$SESSIONS" ] || [ "$AUTOSTART" = 1 ]; }; then
      warn "$env_file exists and is kept as it is: --listen / --port / --sessions / --autostart do not change it - edit it"
    fi
    if run "${svc[@]}"; then
      service_ok=1
      if [ -f "$env_file" ]; then envopt=(--env-file "$env_file"); fi
    else
      warn "the service could not be set up (see above). The command is installed; start the backend with: sportstrack serve"
      if [ "$MODE" = user ]; then
        note "a user service needs a login session with systemd (try: loginctl enable-linger \"${USER:-$(id -un)}\", or log in again)"
      fi
    fi
  else
    say "  skipped"
  fi

  remove_legacy_env

  # ---- 5. the model files
  step "5. Model files"
  if [ "$WITH_MODELS" = 1 ] && [ "$FETCH_WEIGHTS" = 1 ]; then
    local fetch=("$sc" models fetch)
    [ -n "$WEIGHTS_FROM" ] && fetch+=(--from "$WEIGHTS_FROM")
    if run "${fetch[@]}" ${envopt[@]+"${envopt[@]}"}; then
      if [ "$DRY_RUN" = 0 ]; then models_dir="$("$sc" models path ${envopt[@]+"${envopt[@]}"})"; fi
      if [ "$MODE" = system ] && [ -n "$models_dir" ] && id sportstrack >/dev/null 2>&1; then
        chown -R sportstrack:sportstrack "$models_dir" # (so the service may add models itself)
      fi
    else
      warn "the model files could not be downloaded. Retry with: sportstrack models fetch ${envopt[*]:-}"
      note "offline? copy them from another machine: sportstrack models fetch --from /folder/with/the/files"
    fi
  else
    say "  skipped"
  fi

  # ---- 6. readiness
  step "6. Readiness check"
  if [ "$DRY_RUN" = 1 ]; then
    run "$sc" doctor ${envopt[@]+"${envopt[@]}"} ${doctor_opts[@]+"${doctor_opts[@]}"}
  else
    "$sc" doctor ${envopt[@]+"${envopt[@]}"} ${doctor_opts[@]+"${doctor_opts[@]}"} || doctor_rc=$?
  fi

  if [ "$service_ok" = 1 ] && [ "$START" = 1 ]; then
    step "7. Starting the service"
    if run "${ctl[@]}" restart sportstrack; then
      if [ "$DRY_RUN" = 1 ]; then
        run "$sc" health --wait 90 ${envopt[@]+"${envopt[@]}"}
      elif "$sc" health --wait 90 ${envopt[@]+"${envopt[@]}"}; then
        started=1
        "$sc" health --ready ${envopt[@]+"${envopt[@]}"} || note "alive, but not ready yet: see the check above (sportstrack doctor)"
      else
        warn "the service did not come up: ${ctl[*]} status sportstrack   |   journalctl $([ "$MODE" = user ] && printf %s '--user ')-u sportstrack -n 50"
      fi
    fi
  fi

  # ---- summary
  if [ "$DRY_RUN" = 1 ]; then
    step "Dry run finished: nothing was changed"
    exit 0
  fi
  step "Done"
  say "  Sportstrack is installed in $PREFIX"
  say "  command:   sportstrack     ($link)"
  if [ "$service_ok" = 1 ]; then
    local ctl_text="sudo systemctl" log_text="journalctl -u sportstrack -f" state_text="not running"
    if [ "$MODE" = user ]; then ctl_text="systemctl --user"; log_text="journalctl --user -u sportstrack -f"; fi
    if [ "$started" = 1 ]; then state_text="running"; fi
    say "  service:   sportstrack ($MODE), $state_text"
    say "  settings:  $env_file     (change, then: $ctl_text restart sportstrack)"
    say "  logs:      $log_text"
    say "  check:     sportstrack doctor --env-file $env_file"
    say "  link:      sportstrack token --url --env-file $env_file     (the address to open; it carries the access token when the backend listens on the network)"
    if [ "$started" = 1 ] && [ -t 1 ]; then
      local link_url
      link_url="$("$sc" token --url ${envopt[@]+"${envopt[@]}"} 2>/dev/null || true)"
      if [ -n "$link_url" ]; then say "  open:      $link_url"; fi
    fi
  else
    say "  start it:  sportstrack serve        (settings: SPORTSTRACK_* variables, see docs/backend.md)"
  fi
  say "  update:    run this installer again"
  say "  remove:    $SELF --uninstall      (--purge: also settings and models; as root for a system install)"
  if [ "$doctor_rc" != 0 ]; then
    say
    warn "the readiness check found problems (above): the backend is installed, but it cannot do everything yet"
    exit 3
  fi
}

# ----------------------------------------------------------------------------- arguments

main() {
  MODE=""
  PREFIX=""
  SOURCE=""
  REF="main"
  TORCH="auto"
  WITH_MODELS=1
  VIDEO_MODELS=0
  FETCH_WEIGHTS=1
  WEIGHTS_FROM=""
  WITH_SERVICE=1
  LISTEN=""
  PORT=""
  SESSIONS=""
  AUTOSTART=0
  START=1
  UNINSTALL=0
  PURGE=0

  # how to run this script again: from its file, or - when it came through a pipe - from the web
  SELF="${BASH_SOURCE[0]:-}"
  if [ -z "$SELF" ] || [ ! -f "$SELF" ]; then
    SELF="curl -fsSL https://raw.githubusercontent.com/$REPO/main/packaging/install.sh | bash -s --"
  fi

  # --option=value -> --option value
  local args=() a
  for a in "$@"; do
    case "$a" in
      --*=*) args+=("${a%%=*}" "${a#*=}") ;;
      *) args+=("$a") ;;
    esac
  done
  set -- ${args[@]+"${args[@]}"}

  while [ $# -gt 0 ]; do
    case "$1" in
      --system) MODE=system ;;
      --user) MODE=user ;;
      --prefix) [ $# -ge 2 ] || die "--prefix needs a folder"; PREFIX="$2"; shift ;;
      --source) [ $# -ge 2 ] || die "--source needs a value"; SOURCE="$2"; shift ;;
      --ref) [ $# -ge 2 ] || die "--ref needs a value"; REF="$2"; shift ;;
      --cpu) TORCH=cpu ;;
      --gpu) TORCH=gpu ;;
      --without-models) WITH_MODELS=0 ;;
      --video-models) VIDEO_MODELS=1 ;;
      --no-weights) FETCH_WEIGHTS=0 ;;
      --weights-from) [ $# -ge 2 ] || die "--weights-from needs a folder or URL"; WEIGHTS_FROM="$2"; shift ;;
      --no-service) WITH_SERVICE=0 ;;
      --listen) [ $# -ge 2 ] || die "--listen needs an address"; LISTEN="$2"; shift ;;
      --port) [ $# -ge 2 ] || die "--port needs a number"; PORT="$2"; shift ;;
      --sessions) [ $# -ge 2 ] || die "--sessions needs a folder"; SESSIONS="$2"; shift ;;
      --autostart) AUTOSTART=1 ;;
      --no-start) START=0 ;;
      --dry-run) DRY_RUN=1 ;;
      --uninstall) UNINSTALL=1 ;;
      --purge) PURGE=1 ;;
      -h | --help) usage; exit 0 ;;
      *) printf 'error: unknown option %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
  done

  case "$PORT" in
    "") ;;
    *[!0-9]*) die "--port must be a number, not '$PORT'" ;;
  esac

  case "$(uname -s)" in
    Linux | Darwin) ;;
    *) die "this installer supports Linux and macOS (on Windows use WSL 2 or Docker)" ;;
  esac
  if [ -z "$MODE" ]; then
    if [ "$(id -u)" = 0 ]; then MODE=system; else MODE=user; fi
  fi
  if [ -z "$PREFIX" ]; then
    if [ "$MODE" = system ]; then PREFIX=/opt/sportstrack; else PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/sportstrack/venv"; fi
  fi

  if [ "$UNINSTALL" = 1 ]; then
    uninstall
    exit 0
  fi

  # what to install: this checkout, else GitHub
  if [ -z "$SOURCE" ]; then
    local here=""
    if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
      here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    fi
    if [ -n "$here" ] && grep -q '^name = "sportstrack"' "$here/pyproject.toml" 2>/dev/null; then
      SOURCE="$here"
    else
      SOURCE="https://github.com/$REPO/archive/$REF.tar.gz"
    fi
  fi

  if [ "$TORCH" = auto ]; then
    if has_gpu; then TORCH=gpu; else TORCH=cpu; fi
  fi

  install
}

main "$@"

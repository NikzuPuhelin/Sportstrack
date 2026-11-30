# Code audit - 30 November 2026

An audit of the whole repository against common professional practice (correctness, security, maintainability,
testing, build and CI), and the simplifications and fixes it led to. Audited commit: `bf2d03c` on `main`.

| Scope | Size |
|---|---|
| Python package `src/sportstrack` | 31.7k lines, 127 modules |
| GUI frontend (`gui/static`: ES modules, CSS, HTML) | 2.9k lines |
| Tests | 20k lines, 1,018 test functions (1,150 cases with parameters), one real-browser end-to-end test |
| Packaging and CI | installer and uninstaller scripts, Dockerfile, compose file, Makefile, GitHub Actions (8 jobs) |

## How

* **Static analysis**: ruff with nearly every rule family switched on (as a probe, not as the project's
  configuration), mypy with `--check-untyped-defs`, pyright, eslint (the core `eslint:recommended` rules plus
  correctness extras) on the frontend.
* **Structure**: an AST scan for definitions nothing references (the package, the tests, the docs and the
  JavaScript searched), for functions with identical bodies, and for repeated blocks across modules; cyclomatic
  complexity and function length.
* **By hand**: every potential bug the type checkers or ruff flagged was read in context; the HTTP servers
  (authentication, input handling, file serving), subprocess, network and file handling, the cache formats, the
  packaging and the CI workflow.
* **Tests** before and after every change, and the whole suite at the end.

## Overall

The codebase is in good shape. It is organised by pipeline stage, its docstrings explain *why* rather than
*what*, and it has none of the usual red flags: no `shell=True`, `eval` or `exec`, no `yaml.load` without the safe
loader, no unverified TLS, no `tempfile.mktemp`, no secrets compared with `==`, no `print` in library code, no
eagerly formatted log calls, no TODO / FIXME markers. The GUI and backend server is careful: it checks the `Host`
header (DNS rebinding), compares the access token in constant time, sets an `HttpOnly`, `SameSite=Strict` cookie,
sends a Content-Security-Policy, `nosniff` and `no-referrer`, refuses cross-origin writes, accepts only JSON bodies
up to 1 MB, and keeps file serving inside its folders. Model downloads are checked against SHA-256 checksums and
replaced atomically. Lint is clean, the suite is broad (including a real browser), and CI covers Python 3.10 - 3.13
plus the wheel, the installer and the Docker image.

What the audit found is mostly duplication, dead code and a few robustness issues - no exploitable security flaw.

## Findings and what was done

Severity: **medium** = can hurt users or the machine in normal use; **low** = maintainability, clarity, hygiene.

| # | Severity | Finding | Done |
|---|---|---|---|
| 1 | medium | A session file download read the whole file into memory first; recordings can be several gigabytes. | Fixed: streamed from disk in 1 MiB pieces, Content-Length from the file as opened (a growing file is sent as it was), HEAD sends headers only. New test. |
| 2 | medium | The football demo cached its pre-rendered play as a **pickle** in the user's cache folder; loading a pickle runs whatever it contains. | Fixed: an `.npz` of JPEG bytes read with `allow_pickle=False`. New tests (cache hit, damaged cache). |
| 3 | medium | The ComfyUI client accepted any URL scheme for `--server` (`urllib` also opens `file:` URLs). | Fixed: http(s) only, with a clear error. New test. |
| 4 | medium | A test's check that the demo cache was written could never fail (`Path.glob` returns a generator, which is always true). | Fixed: it lists the files; the new cache tests cover the rest. |
| 5 | medium | CI jobs ran with the repository's default token permissions (possibly write). | Fixed: `permissions: contents: read`; superseded pull-request runs are cancelled. |
| 6 | low | Video writers were opened in six places, each with its own open-and-check code and the legacy `cv2.VideoWriter_fourcc` alias. | One helper, `sportstrack.video.open_video_writer` / `fourcc`; each caller keeps its own error type and behaviour. |
| 7 | low | Three SHA-256-of-a-file implementations. | One: `backend.weights.sha256_file`. |
| 8 | low | The same Ultralytics keypoint parsing in two detection modules; the same still-picture and probe code twice in the GUI server; the same copy-hash-progress loop twice in the weights fetcher. | One copy each (`keypoints_with_conf`, `_grab_still`, `_probe_payload`, `_jpeg_response`, `_copy_hashed`). |
| 9 | low | Five definitions nothing used; twelve parameters nothing read (ruff ARG findings went from 42 to 30; the rest are interface parameters such as every route handler's `req`). | Removed. |
| 10 | low | `SessionLibrary.list` shadowed the built-in `list` inside the class, so later annotations named the method (both type checkers tripped). | Renamed `list_sessions`. |
| 11 | low | `assert` guarding API misuse ("call prepare() first") - asserts vanish under `python -O`; NaN checks written `v != v`; SHA-1 cache keys not marked as such. | `RuntimeError`; `math.isnan` / `math.isfinite`; `usedforsecurity=False`. |
| 12 | low | Frontend: an unused import and an unused callback parameter (eslint's only real findings). | Removed. |

Every change keeps the behaviour (the error messages users see are unchanged) and is covered by the existing tests
plus seven new ones. Full suite: 1,150 passed before, 1,157 passed after (8 skipped either way: they need PyTorch or
`diffusers`, which are optional, or a user other than root).

## Reviewed and left as they are

| Item | Why it stays |
|---|---|
| Long functions: `GuiApp._register` (complexity 78), `track_clip` (26), `captions.describe` (25), `render_overlay` (24), `probe_device` (24), `build_pack` (22) | `_register` is ~35 short route handlers declared in one place - the score is their sum, and each handler is a few lines. The others are long but linear (one stage after another) and well tested; splitting them would move code around without making it easier to follow. If they keep growing: route handlers as methods of a class, and named stage functions. |
| 28 `except Exception` | All are deliberate boundaries - a readiness check must report instead of crashing, a failing camera must not stop the session, a best-effort note must not stop a run - and each one logs or reports what happened. |
| 18 `assert x is not None` | Type narrowing for internal invariants, not input validation. |
| 68 remaining mypy errors (80 before) | Mostly the precision of the numpy and OpenCV stubs (`ndarray | None` after a guard, OpenCV overloads) and a few untyped containers. Every `Optional` access they point at was checked and is guarded by the control flow. |
| Unused-argument findings that remain (30) | Interface parameters: all route handlers take `req`, all views share one signature, listeners receive the camera id. |
| The 3D and 2D pipelines' run loops share ~8 lines (callback and periodic log) | The loops differ in what they accumulate; a shared helper would add indirection for little. |
| `gt_actor` set on detections by the football simulator | Ground truth for diagnostics only; works, but invisible to type checkers. A side table would be cleaner. |
| 500 responses carry the exception's type and message | Fine for a local tool; on a network it is shown to signed-in users only. |

## Recommendations

In order of value for the effort:

1. **Run a type checker in CI.** mypy is close: start with the modules that are already clean and a per-module
   allowlist for the rest, and make the allowlist shrink.
2. **Measure test coverage.** Add `pytest-cov` to the `dev` extra and publish the report in CI (no threshold at
   first; then do not let it fall).
3. **Pin what the image and the installer install.** The runtime dependencies (`numpy`, `scipy`,
   `opencv-python-headless`, `pyyaml`) have no lower bounds and there is no lock or constraints file, so two builds
   of the Docker image a month apart can differ. Declare the minimum versions the code needs and build the image and
   the installer from a constraints file.
4. **Update the GitHub Actions.** `actions/checkout@v4` and `actions/setup-python@v5` run on the deprecated Node.js
   20 (CI prints a warning); move to their current major versions, and consider pinning actions to commit SHAs.
   (The versions could not be checked from the environment this audit ran in.)
5. **Prefer events to sleeps in tests.** About 30 tests wait on wall-clock time; that is where last week's flaky
   browser test came from. Conditions, events or fake clocks make them faster and deterministic.
6. **Broaden the lint rules gradually**: ruff's `S` (security), `PERF`, `PTH` and a complexity limit (`C90`) report
   little today and keep it that way.

## Numbers

| | Before | After |
|---|---|---|
| Tests | 1,150 passed | 1,157 passed |
| ruff (project rules) | clean | clean |
| mypy errors (`--check-untyped-defs`) | 80 | 68 |
| Unreferenced definitions | 5 | 0 |
| Unused-argument findings | 42 | 30 (interface parameters) |
| Places that open a video writer by hand | 6 | 0 (one helper) |
| SHA-256 file helpers | 3 | 1 |
| `pickle` in the package | 1 cache | 0 |
| eslint findings (frontend) | 3 | 1 (a false positive: the variable changes in another closure) |
| Python lines in `src` | 31,746 | 31,746 (250 removed, 250 added: the removed duplicates and dead code against the new helper module, the streaming download and the npz cache) |

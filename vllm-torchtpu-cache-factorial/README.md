# vLLM TorchTPU: which compilation cache shortens startup

Startup time of `vllm-torchtpu==0.33.0` serving `Qwen/Qwen3-8B` on one Cloud
TPU v6e chip (`v6e-1`), with stored compile artifacts present or absent at
three locations: eight combinations, three starts each, 24 starts in
randomized order.

Measured 2026-12-18 (UTC) on one on-demand VM. Everything here is an
observation from that run: one VM, one version, one model, one start
configuration. Where something is inferred rather than measured, it says so.

Write-up: [English](https://implicit-none.com/en/torchtpu-compilation-cache/),
[Japanese](https://implicit-none.com/ja/torchtpu-compilation-cache/).

This follows [`vllm-torchtpu-zero-to-serving`](../vllm-torchtpu-zero-to-serving/),
which measured seven starts under three cache conditions and left open which
cache supplied the speedup. `serve.sh` and `setup.sh` here run the same
commands as the ones in that directory.

## What was varied

| Factor | Location | Set by |
|---|---|---|
| `vllm` | `$CACHE_ROOT/vllm` | `VLLM_CACHE_ROOT` |
| `tier3` | `$CACHE_ROOT/tier3` | `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` |
| Tier-2 | `/dev/shm/torch_tpu_cache` | not set by `serve.sh`; the files were at this path in this run |

"Present" and "empty" say whether stored artifacts exist at that location just
before the start. They do not mean the cache feature is on or off: `serve.sh`
set the same cache variables for every start. The model weights were already
on disk for all 24 starts.

Before each of the 24 starts the server was stopped, four locations were
removed (`tier3`, `vllm`, `xla` and `/dev/shm/torch_tpu_cache`), and the
"present" locations were restored with `cp -a` from one saved state taken
after the fifth preparation start.

Startup time is the time from launching `serve.sh` until `GET /health` first
returns 200, polled every 2 s.

## Results

### Startup time, three starts per combination

| `vllm` | `tier3` | Tier-2 | Starts (s) | Median (s) |
|---|---|---|---|---:|
| empty | empty | empty | 318.27, 314.07, 312.21 | **314.07** |
| empty | empty | present | 196.04, 196.04, 196.04 | 196.04 |
| empty | present | empty | 200.04, 206.05, 202.49 | 202.49 |
| empty | present | present | 192.04, 192.04, 190.47 | 192.04 |
| present | empty | empty | 132.37, 136.03, 134.03 | 134.03 |
| present | empty | present | 76.02, 74.41, 74.02 | 74.41 |
| present | present | empty | 78.32, 78.40, 80.02 | 78.40 |
| present | present | present | 74.02, 74.02, 72.39 | **74.02** |

No start timed out. Values are in repetition order, not run order; the run
order is in `results/run_order.json` and in each record's `order_index`.

### Times printed in the server log, median of three

| `vllm` | `tier3` | Tier-2 | Backbone, first `torch.compile` | Six helper functions (sum) | Backbone, second compilation | Remainder |
|---|---|---|---:|---:|---:|---:|
| empty | empty | empty | 22.65 | 88.78 | 156.38 | 46.26 |
| empty | empty | present | 18.31 | 31.25 | 99.58 | 46.90 |
| empty | present | empty | 18.50 | 34.73 | 104.10 | 45.16 |
| empty | present | present | 18.09 | 30.77 | 97.92 | 45.26 |
| present | empty | empty | 3.01 | 89.60 | 6.41 | 35.01 |
| present | empty | present | 2.97 | 30.62 | 6.21 | 34.61 |
| present | present | empty | 2.95 | 34.67 | 6.36 | 34.42 |
| present | present | present | 2.98 | 30.58 | 6.34 | 34.12 |

The first three columns are medians of values the server printed. The
remainder is the median startup time minus those three medians. It is not a
measured span, and its breakdown was not examined. Each median is computed
separately, so a row is not the breakdown of one actual start.

What the two tables show for this configuration:

- With the `vllm` artifacts present, the second compilation of the backbone
  went from about 156 s to about 6 s, also when `tier3` and Tier-2 were empty.
  The helper-function compilations did not get shorter (89.60 s).
- With `tier3` or Tier-2 present, the helper-function sum went from about 89 s
  to about 31–35 s, and with `vllm` empty the second backbone compilation went
  from about 156 s to about 98–104 s.
- A median of 74–78 s needed the `vllm` artifacts and at least one of `tier3`
  and Tier-2.
- `VLLM_XLA_CACHE_PATH` (`xla`) held 0 files before, during and after all 31
  starts.

The shorter times with only `tier3` present are consistent with the `tier3`
files being reused. Whether they were loaded from `tier3` into Tier-2 was not
confirmed; the file counts cannot tell where the executables were loaded from.

### Preparation starts and the saved state

| Start | State before | Startup (s) |
|---|---|---:|
| A1 | no model on disk, four locations empty | 390.57 (weight download in the log: 60.47 s) |
| E0 | model on disk, four locations empty | 318.07 |
| K1 | restart, nothing deleted (first) | 224.34 |
| K2 | restart, nothing deleted (second) | 74.39 |
| K3 | restart, nothing deleted (third) | 72.29 |

Saved state, copied after K3 was stopped (`results/gold_summary.json`,
`results/gold_manifest.json`):

| Location | Files | Size |
|---|---:|---:|
| `vllm` | 535 | 1,183.2 MB |
| `tier3` | 169 | 410.9 MB |
| `/dev/shm/torch_tpu_cache` | 338 (169 `.bin`, 169 `.lock`) | 410.9 MB |

Two more starts after the factorial deleted the model directory as well (A2
310.07 s, A3 318.07 s). Their logs have no weight download record, so they are
not treated as starts with a download.

### The first restart recompiled eight sizes

The directory under `vllm` that holds the artifacts of the eight shape sizes
had a different name depending on whether `vllm` had files before the start:
`torch_compile_cache/918ec683ab/` in the 16 starts with `vllm` empty,
`torch_compile_cache/7dc464341f/` in the 15 starts with files. E0 wrote to the
first; K1 referred to the second and compiled the eight sizes again (156.05 s);
K2 and K3 loaded them. **Why the hash changed was not identified.**

## Limits

- Three starts per combination; one VM, one version, one model, one start
  configuration.
- One saved state, taken after three restarts. Saving and restoring was a copy
  within the same VM; moving caches to another VM was not tried, nor was a VM
  reboot.
- The server was stopped with `SIGTERM` to its process group, without a step
  that waits for cache writes. The file counts at health-200 and after the stop
  were equal in all 31 starts, which does not prove that no write was pending.
- Only A1 is a start with a weight download.

## Versions

Installed with `vllm-torchtpu==0.33.0` pinned (`setup.sh`).

| Package | Version |
|---|---|
| Python | 3.12.16 |
| `vllm-torchtpu` | 0.33.0 |
| `torch` | 2.13.0+cpu |
| `torch-tpu` | 0.2.0 |
| `libtpu` | 0.0.50 |
| `jax`, `jaxlib` | 0.11.2 |
| `transformers` | 5.20.2 |

Full list: `results/pip_versions.txt` (191 packages) and
`results/versions.json`.

## Reproducing

Requires a Cloud TPU VM with one v6e chip (`v6e-1`). Creating one is covered by
`provision.sh` in [`vllm-torchtpu-zero-to-serving`](../vllm-torchtpu-zero-to-serving/).
The published run took about 1.8 hours from VM creation to deletion, on
demand; the 31 startup times alone add up to about 1.5 hours. A v6e-1 VM bills while
it exists, so check the current price for your zone first and delete the VM
afterwards.

### On the TPU VM: the procedure that was measured

These are the commands of the published run. `setup.sh` installs uv, creates
a Python 3.12 virtual environment at `~/uv_venv` with `uv venv`, and installs
`vllm-torchtpu==0.33.0` into it with `uv pip install`. The measurement then
runs inside that environment. It does not use the `pyproject.toml` of this
directory, which covers only the summary, the figure and the linter.

Copy `setup.sh`, `serve.sh` and `factorial_startup.py` to the home directory of
the VM, then on the VM:

```bash
./setup.sh 2>&1 | tee ~/setup.log
source ~/.local/bin/env; source ~/uv_venv/bin/activate

# A1, E0, then restarts until two in a row agree within 10%; saves the state
python ~/factorial_startup.py prep --min-keep 3 --max-keep 5

# the 24 starts; the seed fixes the order
python ~/factorial_startup.py run --reps 3 --seed 20261219

# optional: two more starts that delete the model directory as well
python ~/factorial_startup.py extra-a --count 2
```

`factorial_startup.py` deletes `~/vllm_torchtpu_cache`, `~/cache_gold`,
`/dev/shm/torch_tpu_cache` and, for the A starts, the Qwen3-8B directory in
the Hugging Face cache. Run it only on a VM made for this.

Output goes to `~/factorial/`: `results.jsonl`, `run_order.json`,
`gold_summary.json`, `gold_manifest.json`, `manifests/` and `logs/`.

### Anywhere: summary and figure, with uv

The summary and the figure need no TPU. This directory is a
[uv](https://docs.astral.sh/uv/) project (`pyproject.toml`, `uv.lock`,
Python 3.12, `matplotlib==3.11.2`):

```bash
uv sync
uv run python summarize.py > results/factorial_summary.json
uv run python make_figure.py        # writes figures/
```

`summarize.py` reproduces the committed `results/factorial_summary.json` byte
for byte. `make_figure.py` asks for the Hiragino Sans font, which macOS
ships; elsewhere matplotlib falls back to another font, and the Japanese
labels need a font that has them.

For your own run, put your results in `results/` and your logs in
`results/sanitized_logs.tgz`; `summarize.py` then reads the three log-derived
fields from the logs.

### Code style

Python follows the [Google Python Style Guide][pyguide] and is formatted and
linted with [ruff](https://docs.astral.sh/ruff/) using the settings in
`pyproject.toml` (80 columns, Google docstrings, one import per line). Shell
scripts follow the [Google Shell Style Guide][shguide].

```bash
uv run ruff check .
uv run ruff format --check .
```

The scripts were restyled after the run. `factorial_startup.py`, `setup.sh`
and `serve.sh` as they ran on 2026-12-18 are in the first commit of this
directory; the restyling changed layout, names of
local helpers, docstrings and comments, not the commands. Checked after the
restyling: `parse_log` gives the same values as before on the 31 server logs;
`prep`, `run` and `extra-a` make the same sequence of trial calls, and `run`
reproduces `results/run_order.json`; `setup.sh` and `serve.sh` issue the same
commands and write the same files as before when run against stub commands;
`summarize.py` output and the two PNGs are byte-identical.

The restyled scripts were then run once on a new TPU v6e-1 VM (2026-12-19,
on-demand, `europe-west4-a`), as a check that they work, not as a
measurement. The VM existed for about 19 minutes. Nothing under `results/`
comes from this check.

- `setup.sh` exited 0 in 31 s and installed the same Python (3.12.16) and
  the same versions of `vllm-torchtpu`, `torch`, `torch-tpu`, `libtpu`, `jax`
  and `transformers` as the published run. Ten other packages resolved to newer versions,
  including `anthropic` 2.23.0 and `filelock` 4.7.0 (published run: 2.22.0
  and 4.6.2).
- `python ~/factorial_startup.py --help` exited 0.
- `python ~/factorial_startup.py extra-a --count 1` exited 0 with nothing on
  stderr: one start with no model on disk and the four locations empty.
  `serve.sh` started the server, `GET /health` returned 200 after 380.08 s
  (weight download in the log: 57.01 s), the record, the three file lists and
  the log were written with the same fields as the published records, and no
  server process was left afterwards. The start did not time out. The
  matching start of the published run (A1) took 390.57 s.
- File counts after this start: 158 in `tier3` and 316 in
  `/dev/shm/torch_tpu_cache` (A1: 159 and 318); 149 in `vllm` and 0 in `xla`,
  as in A1.
- Not run with the restyled code: `prep`, `run` (the 24 starts), and starts
  that restore the saved state.

One difference in behaviour, in error handling only: in `trial`, the original
caught every `Exception` around `tpu-info` and around stopping the server, and
ignored a failed stop silently. The restyled code catches only the expected
errors (`OSError` and `subprocess.SubprocessError` for `tpu-info`; `OSError`
and `subprocess.TimeoutExpired` for the `SIGTERM` stop; `OSError` for the
`SIGKILL` fallback) and prints a failed stop to stderr. Any other exception
now ends the run instead of being ignored. All 31 records contain TPU chip
output, indicating that the `tpu-info` exception handler was not triggered.
Whether a stop ever fell back to `SIGKILL` was not recorded by the original
code.

[pyguide]: https://google.github.io/styleguide/pyguide.html
[shguide]: https://google.github.io/styleguide/shellguide.html

## What is and is not published

Published: the scripts, the per-start records, the run order and seed, the
saved-state summary, the summary JSON, the installed versions, the setup
timings, and the file lists (relative file name and bytes only) taken before
each start, at health-200 and after the stop.

Not published: the server logs. `results/results.jsonl` holds the values
parsed from them (`milestones`), and `results/log_derived.json` holds three
more values per start that `summarize.py` needs. In `results.jsonl` the home
directory in logged paths is replaced with `/home/USER`. The `log` field names
a log file that is not in this repository.

## Layout

| Path | Contents |
|---|---|
| `factorial_startup.py` | controls the measurement: `prep`, `run`, `extra-a` |
| `serve.sh` | the published v6e-1 recipe, with all three cache roots set |
| `setup.sh` | install, record versions, verify the backend is TorchTPU |
| `summarize.py` | `results/` → `results/factorial_summary.json` |
| `make_figure.py` | the stacked-bar figure of the write-up, JA and EN |
| `results/results.jsonl` | one record per start, 31 lines |
| `results/run_order.json` | seed and the order of the 24 starts |
| `results/gold_summary.json`, `results/gold_manifest.json` | the saved state: counts, and file list |
| `results/factorial_summary.json` | output of `summarize.py` |
| `results/log_derived.json` | three log-derived values per start |
| `results/manifests/` | 93 file lists: 31 starts × before, running, after |
| `results/pip_versions.txt`, `results/versions.json`, `results/setup_timings.txt` | installed versions and setup timestamps (unix seconds) |
| `pyproject.toml`, `uv.lock`, `.python-version` | uv project for the summary, the figure and ruff |

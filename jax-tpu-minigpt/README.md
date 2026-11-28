# jax-tpu-minigpt

Train a miniGPT language model with JAX and Flax NNX on the **single TPU chip** that Colab
provides. Adapted from the official
[JAX miniGPT tutorial](https://docs.jaxstack.ai/en/latest/JAX_for_LLM_pretraining.html).

**Open in Colab:**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tsho/tsho-lab/blob/main/jax-tpu-minigpt/minigpt_tpu.ipynb)

Pick a TPU runtime: **Runtime > Change runtime type > TPU**.

## What changed from the original, and why

The original builds its headline feature on a `(4, 2)` device mesh — 4-way data parallel by
2-way tensor parallel — which needs **8 devices** and targets Kaggle TPU v5e-8. Colab offers
**v5e-1 and v6e-1, one chip**, and the original itself notes that free-tier Colab "can no longer
support SPMD" while its prose still tells readers to expect eight devices.

So the sharding is removed rather than left behind a `device_count() == 1` branch that
demonstrates nothing, and the notebook spends that space on what one chip can actually show:
compilation versus steady-state cost, and how batch size moves throughput. Multi-device
parallelism belongs in its own notebook on 8-chip hardware.

## Two things that bite before any of this runs

**Colab's preinstalled pair cannot import `flax.nnx`.** The runtime ships `jax 0.11.2` with
`flax 0.11.2`; that Flax reaches for `jax._src.core.mutable_array`, which this JAX no longer
has, so `from flax import nnx` raises `ImportError` out of the box. Upgrading Flax is required,
not optional.

**`pip install` alone does not take effect.** Python keeps the already-imported modules, so the
new JAX sits on disk unused until the runtime restarts. Skipping the restart produces the same
`mutable_array` error, which makes it look like a version incompatibility rather than a stale
import. The notebook asserts the versions right after the restart so this cannot pass silently.

Run `env_check.py` to verify a runtime independently of the notebook.

## Pinned versions

| Package | Pinned | Colab default (2026-11-01) |
|---|---|---|
| `jax[tpu]` | 0.12.1 | 0.11.2 |
| `libtpu` | 0.0.53.x (pulled in by `jax[tpu]`) | 0.0.50 |
| `flax` | 0.12.12 | 0.11.2 (cannot import `nnx`) |
| `optax` | 0.2.8 | 0.2.8 |
| `grain` | 0.2.18 | 0.2.18 |
| `tiktoken` | 0.14.0 | not installed |

`jax[tpu]==0.12.1` requires **`libtpu 0.0.53.*`**, so the install cell replaces the TPU runtime
library that the Colab image ships (0.0.50 when last checked). The notebook and `env_check.py`
both assert the `libtpu` version after the restart. The earlier pin, `jax 0.12.0.1`, kept
`libtpu 0.0.50` and left the runtime untouched.

**Verified on Colab TPU v5e-1, 2026-11-25:** after the install cell and a restart, the runtime
reports `jax 0.12.1`, `flax 0.12.12`, `optax 0.2.8`, `libtpu 0.0.53.1` and one TPU device, and
every cell runs to the end. v6e-1 was not tried.

The notebook's code cells were restyled after that run (docstrings, import order, line wrapping;
see [Code style](#code-style)) and the notebook has not been re-run on Colab since. An AST
comparison shows no change beyond docstrings, import order and `open(path, "r")` becoming
`open(path)`.

## Learning rate

The notebook trains with `optax.adam(3e-4)`. With `1e-3` and no warmup this model does not
train. Measured on Colab v5e-1 (300 to 500 steps, batch 144):

| Learning rate | Loss | Sample from "Once upon a time" |
|---|---|---|
| `1e-3` | stays between 4.7 and 5.4 for 500 steps | mostly `!` (token 0, the padding value) |
| `3e-4` | 3.1 at step 300, 2.6 to 3.3 by steps 400-450 | reads as TinyStories |

Excluding padding from the loss does not rescue `1e-3`: the loss over real tokens stays near 5.9.
About 24% of the label positions are padding at `maxlen=256`.

## Measurements (Colab TPU v5e-1, 2026-11-25, `jax 0.12.1`)

One run per batch size; steady is the median of ten steps after the first. The same sweep on
the previous pin (`jax 0.12.0.1`, 2026-11-01) gave 23.2, 34.7, 65.1 and 128.7 ms: every batch size is within 4% of
its earlier value, with single runs on both sides.

miniGPT: `maxlen=256`, `embed_dim=256`, `num_heads=8`, `ff_dim=256`, 8 blocks, GPT-2 vocab.

| batch | first step | steady | tokens/s |
|---:|---:|---:|---:|
| 16 | 32.98 s | 23.2 ms | 176,384 |
| 32 | 44.12 s | 35.1 ms | 233,080 |
| 64 | 42.93 s | 62.8 ms | 260,976 |
| **144** | 45.80 s | 130.3 ms | **282,828** |

Nine times the batch buys 1.6x the throughput: step time grows more slowly than the batch at the
small end and closer to proportion at the large end. Where the fixed per-step time goes was not
profiled. No out-of-memory at 144, so `batch_size = 144` — the value the original picked for
eight devices — stays a reasonable default on one chip.

The first step costs 33 to 46 seconds regardless of batch, which is tracing plus XLA
compilation, not work. Timing it without `jax.block_until_ready` measures how fast Python queued
the dispatch instead.

`nnx.jit` reuses the compiled program only for the same model and optimizer objects. Measured
on Colab v5e-1 with `jax 0.12.1` and `flax 0.12.12`: a new model and optimizer take 45.6 s on the
first call and 0.13 s on the second; the same model with a **new optimizer** takes 46.0 s again;
an earlier pair called afterwards is still 0.13 s. Build both once and keep passing the same
objects. Why the cache is keyed this way was not investigated.

## Note on `nnx.List`

Assigning a plain Python list of blocks makes Flax treat it as a *static* attribute:

```
ValueError: Found data on value of type '<class 'list'>' assigned to static attribute 'blocks'
```

Use `nnx.List([...])`.

## Script form

`minigpt_tpu.py` is a standalone training program, written by hand and separate from the
notebook. It does the notebook's job without the parts that only teach. In order, it:

1. checks the pinned versions (`jax 0.12.1`, `flax 0.12.12`, `optax 0.2.8`, `libtpu 0.0.53.x`)
   and that a TPU device is visible, and exits with an error otherwise
2. downloads TinyStories if the data file is missing
3. builds the tokenizer, the data loader, the model and the optimizer, and prints the parameter
   count
4. trains, printing `step`, `loss` and `elapsed` every 50 steps in the same format as the
   notebook
5. prints a timing summary taken from the training loop: the first step (tracing plus XLA
   compilation) and the median of the later steps, with tokens/s
6. generates a sample from the prompt

```bash
pip install -r requirements.txt
python minigpt_tpu.py                      # 500 steps, batch 144, lr 3e-4
python minigpt_tpu.py --max-steps 20       # quick check
python minigpt_tpu.py --help
```

| Flag | Default |
|---|---|
| `--data-file` | `TinyStories-train.txt` (downloaded if missing) |
| `--max-steps` | 500 |
| `--batch-size` | 144 |
| `--learning-rate` | 3e-4 |
| `--prompt` | `Once upon a time` |
| `--max-new-tokens` | 48 |
| `--seed` | 0 (model initialisation and sampling) |

The model size is fixed by constants at the top of the file. The model, loss, train step, data
pipeline and sampling are the same as the notebook's, with the same seeds. The script times each
step with `jax.block_until_ready`. The notebook's training loop does not, so its `elapsed`
values are not directly comparable with the script's. The script does not print the first lines
of the data, count the stories or repeat the notebook's first-call versus later-call experiment.

**Verified on a Cloud TPU VM, 2026-11-29** (`v5litepod-1`, runtime image `v2-alpha-tpuv5-lite`,
Python 3.13.18 from uv, `libtpu 0.0.53.2`), with `uv sync` and `uv run python minigpt_tpu.py`:

| Quantity | Value |
|---|---|
| Parameters | 29,013,585 |
| Loss at step 0 / 50 / 400 / 450 | 11.5752 / 4.5609 / 2.5837 / 3.3406 |
| First step (tracing + XLA compilation) | 29.80 s |
| Steady step (median of 499) | 124.8 ms |
| Throughput | 295,398 tokens/s |
| 500 steps, as logged by the training loop | 150.5 s |
| Whole run including the 1.8 GB download | 3 min 33 s |

The losses and the generated sample are the same as in the Colab run of the notebook. A second
run with `--max-steps 20 --prompt "One day" --max-new-tokens 24` also completed (124.4 ms per
steady step); 20 steps are too few to produce readable text.

Note: the 500 steps take 150.5 s, but the first step plus 499 steady steps account for only
about 92 s. The remaining time, roughly 115 ms per step, is spent outside the timed span, which
in this loop is fetching the next batch. Because the script waits for every step, that work no
longer overlaps the device step. What the data loader spends that time on was not profiled.

Installing `requirements.txt` with pip into a fresh environment on a TPU VM was not tried; the
VM run used uv.

## Running with uv

`pyproject.toml` declares the same pins as `requirements.txt`, and `uv.lock` locks them. On a
Linux x86_64 TPU host:

```bash
uv sync
uv run python minigpt_tpu.py
```

Note: `libtpu` ships Linux x86_64 wheels only, so `uv sync` (and a plain `uv run`, which syncs
first) fails on macOS and other platforms. The lock itself is universal. When this was locked,
`jax[tpu]==0.12.1` resolved to `libtpu 0.0.53.2`; the Colab run above used `0.0.53.1`.

`requires-python` is `>=3.12,<3.15` and `.python-version` selects 3.13, the version Colab runs.
Without the upper bound uv picked Python 3.15 on the TPU VM, and `grain 0.2.18` has no wheel for
it (it ships `cp312` to `cp314`).

`requirements.txt` stays for the pip path (Colab, plain `pip`); keep its pins equal to
`pyproject.toml`.

## Code style

The Python code follows the
[Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), enforced by
[ruff](https://docs.astral.sh/ruff/) with the settings in `pyproject.toml` (80 columns, Google
docstrings, one import per line). The linter lives in the `dev` dependency group, so it can be
run without the TPU stack, on any platform:

```bash
uv run --only-group dev ruff check .
uv run --only-group dev ruff format --check .
```

On a Linux x86_64 host, where the full environment installs, `uv run ruff check .` and
`uv run ruff format --check .` work as well.

`minigpt_tpu.ipynb` is generated: edit `build_notebook.py`, then run
`python3 build_notebook.py`, which writes the notebook next to itself. `minigpt_tpu.py` is not
generated; edit it directly. One rule is relaxed for one file: `E501` in `build_notebook.py`,
whose Markdown cells are long string literals.

## Files

| File | Purpose |
|---|---|
| `minigpt_tpu.ipynb` | the notebook, for Colab |
| `minigpt_tpu.py` | standalone training program with command-line flags |
| `requirements.txt` | the pinned stack for the script, for pip |
| `pyproject.toml` | the same pins for uv, plus the ruff configuration |
| `uv.lock` | the uv lock file |
| `.python-version` | the Python version uv uses (3.13) |
| `build_notebook.py` | generates the notebook from plain-string cells |
| `env_check.py` | verifies the pinned stack on a runtime |

License: Apache-2.0

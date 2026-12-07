# jax-tpu-getting-started

A first JAX notebook for a TPU: check that the TPU is visible, run a matrix
product, and time things correctly. It was written for the article
[Getting Started with JAX on TPU](https://implicit-none.com/en/jax-tpu-getting-started/)
([Japanese](https://implicit-none.com/ja/jax-tpu-getting-started/)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tsho/tsho-lab/blob/main/jax-tpu-getting-started/jax_tpu_getting_started.ipynb)

## Files

| File | Contents |
|---|---|
| `jax_tpu_getting_started.ipynb` | The current measurement notebook (version 3), stored without outputs |
| `results_colab_tpu_v5e1_run2.json` | The `results` dict printed by the current notebook (second run) |
| `jax_tpu_getting_started_run1.ipynb` | The notebook as it was for the first run (version 2) |
| `results_colab_tpu_v5e1_run1.json` | The `results` dict of the first run |
| `versions.json` | The environment of both runs |
| `requirements.txt` | Packages for running the notebook on a local CPU machine |

## How to run

On Colab: open the notebook with the badge above, choose
**Runtime > Change runtime type > TPU**, then **Run all**. The notebook installs
nothing; it uses the JAX and libtpu that the TPU runtime ships with.

Check the output of the environment cell before reading any number. If
`devices` shows `CpuDevice`, the runtime is not a TPU runtime. The notebook
still runs to the end on a CPU, so the only sign is that output.

Locally (CPU): `pip install -r requirements.txt`, then run the notebook. The
numbers will be different, and the matmul precision setting has no effect on
CPU backends.

## What it measures

1. Environment: versions, `jax.devices()`, `jax.default_backend()`
2. `jax.numpy` vs NumPy: immutable arrays, 32-bit default, device placement
3. A 4096 x 4096 float32 matrix product
4. Async dispatch: dispatch latency vs synchronized latency
   (`block_until_ready()`), and the device-to-host transfer measured separately
5. Matmul precision: the default setting vs
   `jax.default_matmul_precision("float32")`, with errors against a float64
   NumPy reference computed on the host
6. `jax.jit`: no jit, first call, steady state, and a recompile on a new shape
7. `jax.grad` against an analytic derivative
8. `jax.vmap`: per-example gradients in five variants (Python loop and `vmap`,
   each with and without `jit`, plus the jitted `vmap` on 1,024 examples)
9. PRNG keys
10. A small training loop in pure JAX (2-layer MLP, 200 steps)

Every timed call blocks on its result, and the first call is reported
separately from later calls.

## Results of the first run

Google Colab TPU runtime (TPU v5e, 1 chip), 2026-12-07, Python 3.13.18,
JAX 0.11.2, jaxlib 0.11.2, libtpu 0.0.50, NumPy 2.4.6. Not a controlled
benchmark. Full values are in `results_colab_tpu_v5e1_run1.json`. The article
uses these numbers unless it says otherwise.

Matrix product, 4096 x 4096 float32 (medians of 20 calls):

| Measurement | Time |
|---|---|
| First call (includes tracing and compilation) | 558.8 ms |
| Dispatch only (no `block_until_ready()`) | 0.068 ms |
| Synchronized (`block_until_ready()`) | 0.915 ms |
| `np.asarray(out)`, once (64 MiB to the host) | 26.8 ms |

Counting the product as 2N^3 operations, 0.915 ms corresponds to about
150 TFLOPS. This is an effective rate computed from elapsed time, not a
measured utilization of the matrix unit.

Matmul precision (a separate measurement of the same product, medians of 20
calls). The relative error is `||C - C_ref||_F / ||C_ref||_F`, where `C_ref`
is the float64 NumPy product of the same inputs:

| | Default | `"float32"` |
|---|---|---|
| Precision attribute in the lowered program | `DEFAULT` | `HIGHEST` |
| Time | 0.968 ms | 4.738 ms |
| Relative error | 2.3e-3 | 2.5e-7 |
| Maximum absolute element error | 0.79 | 2.4e-4 |
| `C.mean()` | -0.0033286705 | -0.0032813679 |

Per-example gradients (32 features):

| Variant | Examples | Median time |
|---|---|---|
| Python loop over `grad(loss)` | 64 | 233.6 ms |
| Python loop over `jit(grad(loss))` | 64 | 42.1 ms |
| `vmap(grad(loss))` | 64 | 3.07 ms |
| `jit(vmap(grad(loss)))` | 64 | 0.153 ms |
| `jit(vmap(grad(loss)))` | 1,024 | 0.155 ms |

Training loop: first step 214.1 ms, later steps 0.256 ms (median of 199),
loss 1.073 to 0.305.

## Second run (re-verification)

After review, four things were changed in the notebook and the whole notebook
was run again on the same day and the same kind of runtime:

- the recompile cell creates its inputs from fresh PRNG keys and waits for
  them before timing
- the precision cell also measures a per-operation
  `jnp.matmul(a, b, precision="highest")`
- the PRNG cell uses a separate key for the `split` check
- the training cell waits for the parameters and minibatches before the loop

| Measurement | First run | Second run |
|---|---|---|
| Matmul, first call | 558.8 ms | 568.9 ms |
| Matmul, dispatch only | 0.068 ms | 0.068 ms |
| Matmul, synchronized | 0.915 ms | 0.927 ms |
| `np.asarray(out)` | 26.8 ms | 28.2 ms |
| Matmul, default precision (precision cell) | 0.968 ms | 0.958 ms |
| Matmul, `"float32"` | 4.738 ms | 4.722 ms |
| Matmul, `precision="highest"` | not measured | 4.726 ms |
| 3-layer MLP, no `jit` | 0.546 ms | 0.360 ms |
| 3-layer MLP, `jit`, first call | 246.7 ms | 240.0 ms |
| 3-layer MLP, `jit`, steady | 0.224 ms | 0.175 ms |
| Recompile: shape (1024, 1024), steady | 0.237 ms | 0.203 ms |
| Recompile: shape (512, 1024), first call | 232.8 ms | 272.3 ms |
| Gradients 1: loop, no `jit` (64) | 233.6 ms | 215.2 ms |
| Gradients 2: loop, `jit` (64) | 42.1 ms | 38.3 ms |
| Gradients 3: `vmap`, no `jit` (64) | 3.07 ms | 3.28 ms |
| Gradients 4: `jit(vmap)` (64) | 0.153 ms | 0.218 ms |
| Gradients 5: `jit(vmap)` (1,024) | 0.155 ms | 0.180 ms |
| Training, first step | 214.1 ms | 200.3 ms |
| Training, later steps | 0.256 ms | 0.263 ms |

The computed values (matmul errors, `C.mean()`, the loss curve) are identical
in the two runs. `precision="highest"` lowered to `HIGHEST` and gave the same
errors and mean as the `"float32"` setting. Timings of 1 ms or more agree
within about 10%, except the first call at the new shape in the recompile
cell (about 17% longer in the second run). Sub-millisecond timings vary more
from run to run (up to about 40%), so ratios built from them are rough.

## Notes

- Not run on TPU v6e or on a Cloud TPU VM. Numbers change with the TPU
  generation, the runtime, and the JAX and libtpu versions.
- Colab chooses the preinstalled versions. Compare the environment cell with
  `versions.json` before comparing numbers.

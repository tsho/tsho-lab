# distributed-training-bench

Write-up:
- [DeepSpeed ZeRO vs PyTorch FSDP2, Measured on A100 NVLink and L4 PCIe](https://implicit-none.com/en/deepspeed-zero-vs-fsdp2-benchmark/) (English)
- [Japanese version](https://implicit-none.com/ja/deepspeed-zero-vs-fsdp2-benchmark/)

**Correction (2026-12-07).** The first version of the write-up concluded that
FSDP2 reshard was 1.83x faster than ZeRO-3 on A100 x4. That ZeRO-3 run did not
set `leaf_module`, so ZeRO-3 gathered parameters at a finer granularity than
FSDP2's per-layer sharding. With `leaf_module` set, the gap is about 5%. See
[Re-measurement results](#re-measurement-results-a100-x4-2026-12-07).

What sharded training actually costs — **DeepSpeed ZeRO vs PyTorch-native FSDP2**,
measured on GCP under one harness.

The companion to [`pytorch-quality-bench`](https://github.com/tsho/pytorch-quality-bench)
(inference side) — this one measures the training side.

## The two questions

**1. ZeRO vs FSDP2 — same problem, two engines.** DeepSpeed ZeRO and PyTorch's
native FSDP2 both shard parameters, gradients, and optimizer state so a model too
big for one GPU fits across N. They are different implementations. Which is
faster / lighter / less communication-bound, for the same model on the same
hardware? Run both through the identical harness and find out.

| DeepSpeed | ~ | PyTorch FSDP2 |
|---|---|---|
| ZeRO-3 | ≈ | `fully_shard(reshard_after_forward=True)` |
| ZeRO-2 | ≈ | `fully_shard(reshard_after_forward=False)` |
| ZeRO-1 | (no exact FSDP equivalent) | — |
| ZeRO-3 + offload | ≈ | `+ CPUOffloadPolicy` |

**2. The interconnect decides the price.** Sharding trades GPU memory for
communication — stage 3 / reshard re-gathers params every forward. Whether that
is free or ruinous depends on how the GPUs are wired.

So: run the identical workload on hardware that differs *only* in interconnect.

| | GPUs | Interconnect |
|---|---|---|
| `a2-ultragpu-4g` | A100 80GB × 4 | **NVLink** (~600 GB/s) |
| `g2-standard-48` | L4 24GB × 4 | **PCIe Gen4 only** (~64 GB/s) |

Three numbers per configuration: throughput, peak memory per rank, and the
fraction of GPU time spent inside NCCL collectives.

## Quick start

```bash
# 1. check quota. check-quota.sh lives in a separate repo: https://github.com/tsho/vllm-benchmark-scripts
#    It reports A100 80GB / H100 quota and the zones that offer those machine types.
curl -sLO https://raw.githubusercontent.com/tsho/vllm-benchmark-scripts/main/check-quota.sh
PROJECT=my-proj bash check-quota.sh gpu
#    It does not cover L4. For TYPE=l4x4, check the region's L4 quota directly:
gcloud compute regions describe us-central1 --project=my-proj --format="value(quotas)" \
    | tr ';' '\n' | grep -i 'NVIDIA_L4'
#    Quota is only the right to request GPUs. It says nothing about physical stock in a zone.

# 2. bring up a box (SPOT=1 is ~1/3 the price and fine for this)
SPOT=1 PROJECT=my-proj ZONE=us-central1-a TYPE=a100x4 ./launch-gpu.sh

# 3. copy and set up
gcloud compute scp --recurse setup.sh common.py bench_zero_stages.py bench_fsdp.py \
    ds_configs run_all.sh summarize.py \
    dtb-a100x4:~/ --zone=us-central1-a --project=my-proj
gcloud compute ssh dtb-a100x4 --zone=us-central1-a --project=my-proj

# on the VM
HF_TOKEN=hf_xxx bash setup.sh

# DeepSpeed ZeRO 0/1/2/3 (+offload)
bash run_all.sh

# PyTorch-native FSDP2 — launched with torchrun, not the deepspeed launcher
torchrun --nproc_per_node=4 bench_fsdp.py --reshard-after-forward --profile     # ~ ZeRO-3
torchrun --nproc_per_node=4 bench_fsdp.py --no-reshard-after-forward --profile  # ~ ZeRO-2
torchrun --nproc_per_node=4 bench_fsdp.py --reshard-after-forward --offload --profile

# 4. same thing on the PCIe box, then compare ZeRO and FSDP2 side by side
python3 summarize.py --markdown --plot
```

Both engines write to the same `results/*.jsonl` and `summarize.py` prints them in
one table, so ZeRO-3 vs FSDP2(reshard) is a direct read.

**Delete the instance when done.** `gcloud compute instances delete dtb-a100x4 --zone=... --quiet`

## What gets measured

| Metric | Why it's here |
|---|---|
| `tokens_per_sec_global` | the headline. all ranks combined |
| `step_ms_median` / p10 / p90 | median, because Spot preemption and thermal noise make means lie |
| `peak_alloc_gb` | what ZeRO actually bought you |
| `peak_reserved_gb` | allocator reservation — the number that decides whether the *next* config OOMs |
| `profile.comm_fraction` | NCCL kernels as a share of total CUDA time. **the interesting one** |
| `profile.top_comm_ops` | which collective dominates. ZeRO-3 should show all-gather |
| `oom` | a config that OOMs is a result, not a failure. it gets recorded and the sweep continues |
| `env.nvlink_active_links` | read from NVML — proves which side of the comparison you're on |
| `env.p2p_matrix` | whether GPUs can reach each other directly at all |
| `env.deepspeed` / `transformers` / `accelerate` / `torch` | library versions the run actually used |
| `env.alloc_conf` | `PYTORCH_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF` if set (they change peak reserved memory) |
| `leaf_modules` | ZeRO-3 only: how many modules DeepSpeed flagged as ZeRO-3 leaf modules (0 for plain ZeRO-3) |
| `seed` / `trial` | the seed for model init and inputs, and the repeat index (see below) |

Results append to `results/<host>-<gpu>-<n>gpu.jsonl`, one line per run.
Nothing is overwritten, so a sweep can be resumed or extended freely.

## Configurations

`run_all.sh` covers:

| Config | What it shards |
|---|---|
| stage 0 | nothing — plain data parallel. the baseline |
| stage 1 | optimizer state |
| stage 2 | optimizer state + gradients |
| stage 3 | optimizer state + gradients + **parameters** |
| stage 3 + leaf | stage 3, with each decoder layer marked as a ZeRO-3 leaf module (see below) |
| stage 3 + offload | the above, plus optimizer and params pushed to CPU |

The offload run is there to show the other end of the trade: memory stops being
the constraint and PCIe becomes it.

## ZeRO-3 leaf modules

By default ZeRO-3 installs its parameter-gathering hooks recursively on every
submodule, so a decoder layer is fetched piece by piece (attention projections,
MLP, norms). Marking a module class as a ZeRO-3 *leaf module* makes ZeRO-3 gather
all parameters under that module at once when it is entered and stop installing
hooks below it ([source](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/utils/z3_leaf_module.py),
[docs](https://deepspeed.readthedocs.io/en/latest/training.html#configuring-zero-leaf-modules)).
Marking each `Qwen2DecoderLayer` gives ZeRO-3 the same per-decoder-layer
granularity that `bench_fsdp.py` uses for FSDP2 (one `fully_shard` per layer).

`ds_configs/zero3_leaf.json` is `zero3.json` plus one entry under
`zero_optimization`:

```json
"leaf_module": {"classes": ["Qwen2DecoderLayer"]}
```

`zero3.json` is unchanged, so earlier ZeRO-3 numbers stay reproducible. The
config key needs DeepSpeed 0.18.0 or later; the Python equivalent is
`deepspeed.utils.set_z3_leaf_modules(model, [type(model.model.layers[0])])`
before `deepspeed.initialize()`.

`bench_zero_stages.py --stage 3 --leaf` loads that file and records the run as
`zero-3-leaf` (`zero-3-leaf-offload` with `--offload`). After
`deepspeed.initialize()` it counts the modules DeepSpeed actually flagged, prints
the count, stores it as `leaf_modules`, and aborts when `--leaf` was requested but
the count is 0, so an ignored config key cannot produce a number under the
`zero-3-leaf` label.

The suggestion and the reproduction come from a DeepSpeed maintainer:
[tohtana/qwen-zero3-fsdp2-bench](https://github.com/tohtana/qwen-zero3-fsdp2-bench).

## Flags and environment variables

Bench scripts (`bench_zero_stages.py` and `bench_fsdp.py`):

| Flag | Default | Meaning |
|---|---|---|
| `--leaf` | off | `bench_zero_stages.py` only, requires `--stage 3`: use `ds_configs/zero3_leaf.json` |
| `--seed N` | 1234 | seeds model init; rank `r` draws its synthetic inputs from a generator seeded with `N + 9000 + r`, so every trial and both engines see the same token ids |
| `--trial N` | none | repeat index, recorded in the results record |

`run_all.sh` also accepts `SEED` (default 1234).

`gke/submit-jobs.sh` (and `gke/run-gke.sh jobs-l4` / `jobs-a100`, which pass these through):

| Variable | Default | Meaning |
|---|---|---|
| `ONLY` | all | regex on config names: `zero0` `zero1` `zero2` `zero3` `zero3-leaf` `zero3-offload` `fsdp2-reshard` `fsdp2-noreshard` `fsdp2-offload` |
| `REPEATS` | 1 | submit each selected config N times as `<tag>-<config>-r<N>` with `--trial N`. Order is round-robin (every config for round 1, then round 2, ...) so drift on the node is spread across configs |
| `PYTORCH_ALLOC_CONF` | unset | passed to the bench process, e.g. `expandable_segments:True` for L4. Also exported as `PYTORCH_CUDA_ALLOC_CONF`, because torch 2.8 reads only that name |
| `EXTRA_ENV` | empty | extra space-separated `KEY=VALUE` pairs for the bench process |
| `DRY_RUN` | 0 | `1` prints job names and commands, `yaml` prints the rendered manifests. Nothing is applied |

Note: GKE job names now always end in `-r<N>`, and the FSDP2 configs are named
`fsdp2-*` (previously `fsdp-*`), so results land under new GCS prefixes.

`summarize.py` groups records by hardware and config. With several trials it
reports the median of the per-trial medians, the min-max of tok/s, the number of
trials, the median step time and the max peak memory over trials, plus
`leaf_modules` when present.

## Pinned versions

`gke/Dockerfile` (base image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`) and
`setup.sh` install `deepspeed==0.19.6` and `transformers==4.57.6`, the versions
used in the reproduction above on the same base image. `setup.sh` still keeps
the DLVM's own torch, so the VM path and the GKE image do not share a torch
build; `env.torch` in each record says which one ran.

## Re-measurement

ZeRO-3 with and without leaf modules, with FSDP2 reshard / no-reshard as
controls, five trials each, on GKE (build the image first so it has the pinned
versions and `zero3_leaf.json`):

```bash
PROJECT=YOUR_PROJECT BUCKET=YOUR_PROJECT-dtb ./gke/run-gke.sh build

# check what will be submitted (no kubectl call)
DRY_RUN=1 ONLY='^(zero3|zero3-leaf|fsdp2-reshard|fsdp2-noreshard)$' REPEATS=5 \
  PROJECT=YOUR_PROJECT GKE_ACCEL=nvidia-tesla-a100 ./gke/submit-jobs.sh a100

# A100 x4
ONLY='^(zero3|zero3-leaf|fsdp2-reshard|fsdp2-noreshard)$' REPEATS=5 MODE=all \
  PROJECT=YOUR_PROJECT BUCKET=YOUR_PROJECT-dtb ./gke/run-gke.sh jobs-a100

# L4 x4, with the expandable-segments allocator setting
ONLY='^(zero3|zero3-leaf|fsdp2-reshard|fsdp2-noreshard)$' REPEATS=5 MODE=all \
  PYTORCH_ALLOC_CONF=expandable_segments:True \
  PROJECT=YOUR_PROJECT BUCKET=YOUR_PROJECT-dtb ./gke/run-gke.sh jobs-l4

# afterwards: copy this round's jsonl files (job names ending in -r<N>) into an
# empty results/ and summarize
mkdir -p results && gsutil -m cp 'gs://YOUR_PROJECT-dtb/*-r[0-9]*/*.jsonl' results/
python3 summarize.py --markdown
```

Note: `summarize.py` groups by hardware and config label only. Do not mix these
files with earlier runs in the same `results/` directory: an older `zero-3`
record (no `trial`) would be pooled with the new trials.

On a VM, the same four configs by hand (repeat with `--trial 1` ... `--trial 5`):

```bash
deepspeed --num_gpus=4 bench_zero_stages.py --stage 3 --steps 15 --profile --trial 1
deepspeed --num_gpus=4 bench_zero_stages.py --stage 3 --leaf --steps 15 --profile --trial 1
torchrun --nproc_per_node=4 bench_fsdp.py --reshard-after-forward --steps 15 --profile --trial 1
torchrun --nproc_per_node=4 bench_fsdp.py --no-reshard-after-forward --steps 15 --profile --trial 1
```

## Re-measurement results (A100 x4, 2026-12-07)

GKE Spot node, 4x A100-SXM4-40GB with NVLink (12 active links), torch
2.8.0+cu128, CUDA 12.8, NCCL 2.27.3, DeepSpeed 0.19.6, Transformers 4.57.6.
Qwen2.5-3B (random init), bf16, micro-batch 1, seq 2048, 15 steps, seed 1234.
Five trials per config, submitted round-robin on one node. All 20 records are
in [`data/a100-leaf-rerun-2026-12/`](data/a100-leaf-rerun-2026-12/).

| Config | tok/s (median) | tok/s (min - max) | step ms (median) | peak alloc GB | leaf modules |
|---|---:|---:|---:|---:|---:|
| ZeRO-3 | 8,290 | 8,112 - 8,325 | 988.2 | 18.19 | 0 |
| ZeRO-3 + leaf | 14,292 | 14,104 - 14,487 | 573.2 | 18.33 | 36 |
| FSDP2 reshard | 14,944 | 14,865 - 14,979 | 548.2 | 13.34 | n/a |
| FSDP2 no-reshard | 17,415 | 17,355 - 17,474 | 470.4 | 13.99 | n/a |

- Leaf modules make ZeRO-3 1.72x faster here. FSDP2 reshard is 1.80x plain
  ZeRO-3 and 1.05x ZeRO-3 + leaf.
- The numbers of the first write-up (one run each, 2026-09) reproduce: ZeRO-3
  8,151, FSDP2 reshard 14,936, FSDP2 no-reshard 17,449 tok/s.
- The reproduction linked above measured ZeRO-3 + leaf about 3% ahead of FSDP2
  reshard on AWS; here FSDP2 reshard is about 5% ahead. The order depends on
  the environment.
- The two engines are still not configured identically: ZeRO uses
  `gradient_clipping: 1.0` and FSDP2 does not clip; FSDP2 reduces gradients in
  float32 (`reduce_dtype`) with bf16 parameters. The memory difference
  therefore also reflects precision settings, not only the engine.
- NCCL share (`profile.comm_fraction`, a 5-step profiled window) varied widely
  between trials of the same config: ZeRO-3 24.3 - 46.7%, ZeRO-3 + leaf
  14.2 - 34.5%, FSDP2 reshard 22.8 - 28.5%, FSDP2 no-reshard 18.8 - 29.2%.
  Do not compare single-run values of it.

Note on the allocator setting: torch 2.8.0 reads `PYTORCH_CUDA_ALLOC_CONF`
only; `PYTORCH_ALLOC_CONF` is read from torch 2.9.0. `gke/submit-jobs.sh`
exports both names, and each record stores what was set. L4 was not
re-measured.

## Synthetic data, on purpose

Batches are random token ids. This is a systems benchmark — step time and memory
are the signal, and a real dataloader would add noise and a dependency for no
benefit.

**Loss values here are meaningless. Do not report them.** Pass `--real-weights`
if you want real weights loaded (systems behaviour is the same; it just takes
longer to start).

## Notes

- Gradient checkpointing is on for every config. Without it, stage 0 OOMs early
  and the comparison loses its baseline.
- `use_cache=False` — incompatible with gradient checkpointing.
- The DLVM image ships a CUDA-optimized torch. `setup.sh` deliberately does not
  reinstall torch; it installs DeepSpeed against whatever is already there.
- L4 is 24GB vs A100's 80GB, so the two boxes will not OOM at the same point.
  That asymmetry is itself worth reporting — pick a model size that fits both if
  you want a like-for-like throughput comparison (Qwen2.5-3B at seq 2048 does).

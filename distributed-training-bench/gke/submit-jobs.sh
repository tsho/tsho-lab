#!/usr/bin/env bash
# Render job.yaml.tmpl per config and run SEQUENTIALLY (one 4-GPU node).
#
#   PROJECT=... GKE_ACCEL=nvidia-l4 ./submit-jobs.sh l4
#
# Environment:
#   ONLY                regex on config names (default: all). Config names:
#                         zero0 zero1 zero2 zero3 zero3-leaf zero3-offload
#                         fsdp2-reshard fsdp2-noreshard fsdp2-offload
#                       e.g. ONLY='^(zero3|zero3-leaf|fsdp2-reshard|fsdp2-noreshard)$'
#   REPEATS             submit each selected config N times (default 1). Job names
#                       get a -r1, -r2, ... suffix and the bench scripts record
#                       --trial N. Submission order is round-robin (every config
#                       for round 1, then round 2, ...) so drift on the node is
#                       spread across configs instead of landing on one of them.
#   PYTORCH_ALLOC_CONF  passed to the bench process when set (default: unset),
#                       e.g. PYTORCH_ALLOC_CONF=expandable_segments:True for L4.
#                       Also exported as PYTORCH_CUDA_ALLOC_CONF (see below).
#   EXTRA_ENV           extra space-separated KEY=VALUE pairs for the bench
#                       process (default: empty).
#   MODE                watch (default) waits for each job; all submits every job
#                       and exits.
#   DRY_RUN             1 prints job names and commands, yaml prints the rendered
#                       manifests. Nothing is applied and kubectl is not called.
set -euo pipefail
TAG=${1:?l4|a100}
DRY_RUN=${DRY_RUN:-0}
if [ "$DRY_RUN" != "0" ]; then
  # Placeholders so a dry run needs no real project.
  PROJECT=${PROJECT:-PROJECT_ID}
  GKE_ACCEL=${GKE_ACCEL:-GKE_ACCELERATOR}
fi
PROJECT=${PROJECT:?}; REGION=${REGION:-us-central1}
BUCKET=${BUCKET:-${PROJECT}-dtb}; REPO=${REPO:-dtb}
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/bench:latest"
GKE_ACCEL=${GKE_ACCEL:?}
ONLY=${ONLY:-}
REPEATS=${REPEATS:-1}
PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-}
EXTRA_ENV=${EXTRA_ENV:-}
MODE=${MODE:-watch}   # MODE=all submits every job and exits (K8s runs them one at a time; results upload to GCS)

case "$REPEATS" in
  ''|*[!0-9]*) echo "REPEATS must be a positive integer, got '${REPEATS}'" >&2; exit 2 ;;
esac
if [ "$REPEATS" -lt 1 ]; then echo "REPEATS must be >= 1" >&2; exit 2; fi

# ---- configs ---------------------------------------------------------------
declare -a CFG_NAMES CFG_CMDS
add() { CFG_NAMES+=("$1"); CFG_CMDS+=("$2"); }
for S in 0 1 2 3; do
  add "zero${S}"        "deepspeed --num_gpus=4 bench_zero_stages.py --stage ${S} --steps 15 --profile"
done
add "zero3-leaf"        "deepspeed --num_gpus=4 bench_zero_stages.py --stage 3 --leaf --steps 15 --profile"
add "zero3-offload"     "deepspeed --num_gpus=4 bench_zero_stages.py --stage 3 --offload --steps 15 --profile"
add "fsdp2-reshard"     "torchrun --nproc_per_node=4 bench_fsdp.py --reshard-after-forward --steps 15 --profile"
add "fsdp2-noreshard"   "torchrun --nproc_per_node=4 bench_fsdp.py --no-reshard-after-forward --steps 15 --profile"
add "fsdp2-offload"     "torchrun --nproc_per_node=4 bench_fsdp.py --reshard-after-forward --offload --steps 15 --profile"

# ---- environment prefix for the bench process -------------------------------
ENV_PREFIX=""
ENV_PAIRS="$EXTRA_ENV"
if [ -n "$PYTORCH_ALLOC_CONF" ]; then
  # Note: torch 2.8 (the gke/Dockerfile base image) reads only
  # PYTORCH_CUDA_ALLOC_CONF; PYTORCH_ALLOC_CONF is read from torch 2.9 on (and
  # wins when both are set). Set both so the value applies on either version.
  ENV_PAIRS="PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_ALLOC_CONF} ${ENV_PAIRS}"
fi
for PAIR in $ENV_PAIRS; do
  if ! [[ "$PAIR" =~ ^[A-Za-z_][A-Za-z0-9_]*=.*$ ]]; then
    echo "bad env entry '${PAIR}' (expected KEY=VALUE)" >&2; exit 2
  fi
  ENV_PREFIX="${ENV_PREFIX}$(printf '%q' "$PAIR") "
done
if [ -n "$ENV_PREFIX" ]; then ENV_PREFIX="env ${ENV_PREFIX}"; fi

# ---- selection x repeats, round-robin ---------------------------------------
selected() { [ -z "$ONLY" ] || [[ "$1" =~ $ONLY ]]; }
declare -a NAMES CMDS
SELECTED=0
for C in "${CFG_NAMES[@]}"; do
  if selected "$C"; then SELECTED=$((SELECTED + 1)); fi
done
if [ "$SELECTED" -eq 0 ]; then
  echo "ONLY='${ONLY}' matches no config. Configs: ${CFG_NAMES[*]}" >&2; exit 2
fi
for R in $(seq 1 "$REPEATS"); do
  for i in "${!CFG_NAMES[@]}"; do
    selected "${CFG_NAMES[$i]}" || continue
    NAMES+=("${TAG}-${CFG_NAMES[$i]}-r${R}")
    CMDS+=("${ENV_PREFIX}${CFG_CMDS[$i]} --trial ${R}")
  done
done

cd "$(dirname "$0")"
render() {
  JOB_NAME="$1" BENCH_CMD="$2" IMAGE="$IMAGE" BUCKET="$BUCKET" GKE_ACCEL="$GKE_ACCEL" python3 - <<'PY'
import os, pathlib, re
t = pathlib.Path("job.yaml.tmpl").read_text()
print(re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), t))
PY
}

if [ "$DRY_RUN" != "0" ]; then
  echo "# DRY_RUN: ${#NAMES[@]} jobs (configs=${SELECTED}, repeats=${REPEATS}), in submission order"
  for i in "${!NAMES[@]}"; do
    if [ "$DRY_RUN" = "yaml" ]; then
      echo "---"
      render "${NAMES[$i]}" "${CMDS[$i]}"
    else
      echo "dtb-${NAMES[$i]}: ${CMDS[$i]}"
    fi
  done
  exit 0
fi

if [ "$MODE" = "all" ]; then
  for i in "${!NAMES[@]}"; do
    echo "=== submit ${NAMES[$i]} ==="
    render "${NAMES[$i]}" "${CMDS[$i]}" | kubectl apply -f -
  done
  echo ""
  echo "Submitted ${#NAMES[@]} jobs. The node has 4 GPUs, so K8s runs them one at a time."
  echo "You can close this session. To check progress (any time, also after reconnecting):"
  echo "  kubectl get jobs"
  echo "  kubectl get pods"
  echo "  gsutil ls gs://${BUCKET}/"
  exit 0
fi

for i in "${!NAMES[@]}"; do
  N="${NAMES[$i]}"; C="${CMDS[$i]}"
  echo "=== ${N} ==="
  render "$N" "$C" | kubectl apply -f -
  for _ in $(seq 1 240); do
    # Newer Kubernetes lists other conditions (e.g. SuccessCriteriaMet) before
    # Complete/Failed, so look at every condition that is True, not only the first.
    ST=$(kubectl get job "dtb-${N}" -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type}{" "}{end}' 2>/dev/null || echo "")
    case " $ST " in
      *" Complete "*) break ;;
      *" Failed "*) echo "!! ${N} FAILED"; kubectl logs "job/dtb-${N}" --tail=40 || true; break ;;
    esac
    sleep 10
  done
  kubectl logs "job/dtb-${N}" --tail=12 2>/dev/null || true
done
echo "done. results: gs://${BUCKET}/"

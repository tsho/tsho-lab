#!/bin/bash
#
# Install vllm-torchtpu on a fresh Cloud TPU v6e VM.
#
# Usage (on the TPU VM):
#   ./setup.sh 2>&1 | tee ~/setup.log
#
# Records timings to ~/setup_timings.txt so the install cost is measurable.
set -euo pipefail

VENV="${VENV:-$HOME/uv_venv}"
TIMINGS="$HOME/setup_timings.txt"

#######################################
# Record the start of a step and print it.
# Globals:
#   TIMINGS
# Arguments:
#   Name of the step.
# Outputs:
#   Appends "<name> <unix seconds>" to TIMINGS; writes a marker to stdout.
#######################################
mark() {
  echo "$1 $(date +%s)" >> "${TIMINGS}"
  echo "--- $1 ($(date +%H:%M:%S)) ---"
}

#######################################
# Wait until apt and dpkg are no longer locked.
#
# A freshly created TPU VM runs its own apt work at boot (unattended-upgrades
# and the image's package setup), so dpkg is locked for the first minutes and
# an immediate install dies with:
#   E: Could not get lock /var/lib/dpkg/lock-frontend
# Globals:
#   TIMINGS
# Arguments:
#   None
# Outputs:
#   Appends "dpkg_lock_wait_seconds <seconds>" to TIMINGS.
# Returns:
#   0 when the lock is free, 1 if it is still held after 600 seconds.
#######################################
wait_for_dpkg() {
  local waited=0
  while sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1 \
    || sudo fuser /var/lib/apt/lists/lock >/dev/null 2>&1; do
    if [[ "${waited}" -ge 600 ]]; then
      echo "dpkg still locked after ${waited}s; giving up" >&2
      return 1
    fi
    echo "  dpkg locked, waiting... (${waited}s)"
    sleep 10
    waited=$((waited + 10))
  done
  echo "  dpkg free after ${waited}s"
  echo "dpkg_lock_wait_seconds ${waited}" >> "${TIMINGS}"
}

#######################################
# Write facts about the VM to ~/environment.txt, before anything is installed.
# Globals:
#   HOME
# Arguments:
#   None
#######################################
record_environment() {
  {
    echo "## uname"; uname -a
    echo "## os-release"; cat /etc/os-release
    echo "## cpu"; nproc; grep -m1 "model name" /proc/cpuinfo || true
    echo "## memory"; free -g
    echo "## disk"; df -h /
    echo "## default python"; python3 --version
    echo "## tpu devices"; ls -l /dev/vfio/ || echo "no /dev/vfio"
    echo "## accel devices"
    ls -l /dev/accel* 2>/dev/null || echo "no /dev/accel*"
  } > "${HOME}/environment.txt" 2>&1
}

#######################################
# Write the installed versions to ~/pip_versions.txt and ~/versions.json.
# Globals:
#   HOME
# Arguments:
#   None
#######################################
record_versions() {
  uv pip freeze > "${HOME}/pip_versions.txt"
  python - <<'PY' > "${HOME}/versions.json"
import importlib.metadata as md
import json
import platform


def ver(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


NAMES = (
    "vllm",
    "vllm-torchtpu",
    "torch",
    "torch-tpu",
    "torch_tpu",
    "libtpu",
    "libtpu-nightly",
    "jax",
    "jaxlib",
    "tpu-sync-torch",
    "tpu-info",
    "transformers",
)
info = {
    "python": platform.python_version(),
    "packages": {n: ver(n) for n in NAMES},
}
try:
    import torch

    info["torch_version_runtime"] = torch.__version__
except Exception as e:
    info["torch_import_error"] = repr(e)
try:
    import torch_tpu

    info["torch_tpu_version_runtime"] = getattr(
        torch_tpu, "__version__", "unknown"
    )
except Exception as e:
    info["torch_tpu_import_error"] = repr(e)
print(json.dumps(info, indent=2))
PY
}

#######################################
# Print which backend vLLM selected, and check that no JAX-backend package
# is installed.
# Arguments:
#   None
#######################################
verify_backend() {
  echo "## current_platform.device_name"
  python -c "from vllm.platforms import current_platform; \
print(current_platform.device_name)"
  echo "## tpu-info"
  tpu-info || echo "tpu-info failed"
  echo "## JAX-backend packages that must NOT be present"
  uv pip list 2>/dev/null | grep -iE "tpu-inference|vllm-jax" \
    || echo "none (expected)"
}

#######################################
# Install vllm-torchtpu into a new virtual environment and record the result.
# Globals:
#   HOME
#   TIMINGS
#   VENV
#   VLLM_TORCHTPU_VERSION
#   UV_TORCH_BACKEND
# Arguments:
#   None
# Outputs:
#   Writes step markers and the timings to stdout. Writes
#   ~/setup_timings.txt, ~/environment.txt, ~/pip_versions.txt and
#   ~/versions.json.
#######################################
main() {
  : > "${TIMINGS}"

  mark begin

  mark record_environment
  record_environment

  # Prerequisite: libibverbs.so.1. Without it, tpu-sync-torch fails to import.
  # https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/getting_started/installation/
  mark apt_libibverbs
  wait_for_dpkg
  sudo apt-get update -qq
  sudo apt-get install -y -qq libibverbs1

  mark install_uv
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  # shellcheck disable=SC1091
  source "${HOME}/.local/bin/env"

  # vllm-torchtpu requires Python >=3.12,<3.13. The TPU VM image ships 3.10,
  # so the interpreter has to be installed rather than assumed.
  mark install_python312
  uv python install 3.12

  mark create_venv
  uv venv --python 3.12 "${VENV}"
  # shellcheck disable=SC1091
  source "${VENV}/bin/activate"

  # UV_TORCH_BACKEND=cpu routes torch/torchvision to the PyTorch CPU index.
  # Without it, pip pulls gigabytes of nvidia-* wheels that are useless on
  # TPU.
  mark install_vllm_torchtpu
  export UV_TORCH_BACKEND=cpu
  # Pinned to the version this experiment measured, so the published results
  # stay reproducible as upstream moves. Override to track latest:
  #   VLLM_TORCHTPU_VERSION= ./setup.sh     (empty = unpinned)
  VLLM_TORCHTPU_VERSION="${VLLM_TORCHTPU_VERSION-0.33.0}"
  if [[ -n "${VLLM_TORCHTPU_VERSION}" ]]; then
    uv pip install "vllm-torchtpu==${VLLM_TORCHTPU_VERSION}"
  else
    uv pip install vllm-torchtpu
  fi

  mark record_versions
  record_versions

  mark verify_backend
  verify_backend

  mark end
  echo
  echo "=== timings (unix seconds) ==="
  cat "${TIMINGS}"
  echo
  echo "Wrote: ~/environment.txt ~/pip_versions.txt ~/versions.json" \
    "~/setup_timings.txt"
}

main "$@"

#!/usr/bin/env python3
"""Verify the pinned JAX/Flax stack on a Colab TPU runtime.

Colab's preinstalled pair (jax 0.11.2 + flax 0.11.2) cannot import flax.nnx at
all, so the notebook pins a newer stack. Run this after the install cell and a
kernel restart; a version mismatch here means the restart was skipped.
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
import sys

EXPECTED = {
    "jax": "0.12.1",
    "jaxlib": "0.12.1",
    "flax": "0.12.12",
    "optax": "0.2.8",
    "grain": "0.2.18",
    "tiktoken": "0.14.0",
}
# jax[tpu]==0.12.1 requires libtpu 0.0.53.*; it has no __version__, so read
# the metadata.
LIBTPU_PREFIX = "0.0.53."


def main() -> int:
    """Prints the installed versions and the visible devices.

    Returns:
        0 if every pin matches and a TPU is visible, 1 otherwise.
    """
    print("python:", sys.version.split()[0])
    bad = []
    for name, want in EXPECTED.items():
        try:
            got = getattr(
                importlib.import_module(name), "__version__", "(none)"
            )
        except Exception as e:  # noqa: BLE001
            got = f"import failed: {type(e).__name__}"
        ok = got == want
        status = "ok" if ok else f"expected {want}"
        print(f"  {name:9s} {got:<24s} {status}")
        if not ok:
            bad.append(name)

    try:
        libtpu = version("libtpu")
    except PackageNotFoundError:
        libtpu = "(not installed)"
    ok = libtpu.startswith(LIBTPU_PREFIX)
    status = "ok" if ok else f"expected {LIBTPU_PREFIX}x"
    print(f"  {'libtpu':9s} {libtpu:<24s} {status}")
    if not ok:
        bad.append("libtpu")

    import jax

    devices = jax.devices()
    print("devices:", devices)
    if not any(d.platform == "tpu" for d in devices):
        print(
            "\nNo TPU device. "
            "Pick a TPU runtime: Runtime > Change runtime type."
        )
        return 1

    from flax import nnx

    wanted = ("Optimizer", "value_and_grad", "jit", "List")
    missing = [a for a in wanted if not hasattr(nnx, a)]
    print("flax.nnx:", "ok" if not missing else f"missing {missing}")

    if bad:
        print(
            "\nVersions differ from the pins. "
            "If you just ran the install cell, "
            "restart the runtime (Runtime > Restart session) "
            "and run this again: "
            "pip writes to disk, but the already-imported modules stay loaded."
        )
        return 1
    print("\nEnvironment OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

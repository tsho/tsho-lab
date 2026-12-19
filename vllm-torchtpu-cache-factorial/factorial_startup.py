#!/usr/bin/env python3
"""Startup-time factorial for the vllm-torchtpu compilation caches (Day 19 follow-up).

Factors (model cache always present in the factorial):
  V  = VLLM_CACHE_ROOT directory            empty | gold
  T3 = TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT empty | gold
  T2 = /dev/shm/torch_tpu_cache             empty | gold
Every trial starts from the same state: server stopped, all four locations
(tier3, vllm, xla, shm) removed, then the "gold" parts of the cell restored
with cp -a. Startup time = launch of serve.sh until GET /health first returns
200, polled every 2 s (same definition as the earlier measurement).

Subcommands (run on the TPU VM inside the venv):
  prep    A1 (model download), E0 (all empty), K1.. (keep everything) and save gold
  run     the 24 randomized factorial trials
  extra-a additional cold starts that delete the model cache as well
Each trial appends one JSON line to results.jsonl, so an interruption keeps
what was measured.
"""
from __future__ import annotations

import argparse, json, os, random, re, shutil, signal, subprocess, sys, time
import urllib.error, urllib.request
from pathlib import Path

HOME = Path.home()
CACHE_ROOT = Path(os.environ.get("CACHE_ROOT", HOME / "vllm_torchtpu_cache"))
SHM = Path(os.environ.get("TIER2_DIR", "/dev/shm/torch_tpu_cache"))
GOLD = Path(os.environ.get("GOLD_ROOT", HOME / "cache_gold"))
WORK = Path(os.environ.get("WORK_ROOT", HOME / "factorial"))
HF_MODEL = Path(os.environ.get("HF_HOME", HOME / ".cache" / "huggingface")) / "hub" / "models--Qwen--Qwen3-8B"
SERVE = Path(os.environ.get("SERVE_SH", Path(__file__).resolve().parent / "serve.sh"))
PORT = int(os.environ.get("PORT", "8000"))
LOC = {"tier3": CACHE_ROOT / "tier3", "vllm": CACHE_ROOT / "vllm", "xla": CACHE_ROOT / "xla", "shm": SHM}
FACTOR_LOC = {"V": "vllm", "T3": "tier3", "T2": "shm"}
POLL_S = 2.0


def manifest(path: Path) -> list[list]:
    """[relative name, bytes] of every regular file; symlinks are not followed."""
    out = []
    if path.exists():
        for p in sorted(path.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            try:
                out.append([str(p.relative_to(path)), p.stat().st_size])
            except OSError:
                pass
    return out


def snapshot(tag: str, trial_id: str) -> dict:
    summary = {}
    full = {}
    for name, path in LOC.items():
        m = manifest(path)
        full[name] = m
        summary[name] = {"exists": path.exists(), "files": len(m), "bytes": sum(s for _, s in m)}
    mdir = WORK / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / f"{trial_id}_{tag}.json").write_text(json.dumps(full))
    summary["hf_model_exists"] = HF_MODEL.exists()
    return summary


def stop_server() -> None:
    subprocess.run(["pkill", "-TERM", "-f", "vllm serve"], check=False)
    for _ in range(60):
        if subprocess.run(["pgrep", "-f", "vllm serve"], capture_output=True).returncode != 0:
            return
        time.sleep(1)
    subprocess.run(["pkill", "-KILL", "-f", "vllm serve"], check=False)
    time.sleep(2)


def clear(names) -> None:
    for n in names:
        p = LOC[n]
        if p.exists():
            shutil.rmtree(p)


def restore(name: str) -> None:
    src = GOLD / name
    if not src.exists():
        raise SystemExit(f"gold copy missing: {src}")
    dst = LOC[name]
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", str(src), str(dst)], check=True)


def wait_for_health(deadline: float):
    url = f"http://127.0.0.1:{PORT}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(POLL_S)
    return False


def parse_log(text: str) -> dict:
    f = lambda pat: [float(x) for x in re.findall(pat, text)]
    passes = []
    name = None
    for line in text.splitlines():
        m = re.search(r"Compiling (.+?) with different input shapes", line)
        if m:
            name = m.group(1)
        m = re.search(r"Compilation finished in ([\d.]+) \[secs\]", line)
        if m:
            passes.append([name, float(m.group(1))])
            name = None
    init = re.search(r"init engine .*?took ([\d.]+) s(?: \(compilation: ([\d.]+) s\))?", text)
    return {
        "weights_load_s": f(r"Loading weights took ([\d.]+) seconds"),
        "torch_compile_total_s": f(r"torch\.compile took ([\d.]+) s in total"),
        "dynamo_transform_s": f(r"Dynamo bytecode transform time: ([\d.]+) s"),
        "compile_range_s": [[int(a), float(b)] for a, b in re.findall(r"Compiling a graph for compile range \((\d+), \d+\) takes ([\d.]+) s", text)],
        "precompile_passes": passes,
        "init_engine_s": float(init.group(1)) if init else None,
        "init_engine_compilation_s": float(init.group(2)) if init and init.group(2) else None,
        "saved_artifact_lines": len(re.findall(r"Saved compiled artifact", text)),
        "compiling_fx_graph_lines": len(re.findall(r"Compiling FX graph for range", text)),
        "load_or_hit_lines": len(re.findall(r"(?i)cache hit|loaded from|loading compiled|load(ed|ing)? .*artifact|reus(e|ing)", text)),
        "compile_prefix_warnings": len(re.findall(r"compile_prefix isolation", text)),
        "recompilation_mentions": len(re.findall(r"(?i)recompil", text)),
        "cache_dir_lines": sorted(set(re.findall(r"Using cache directory: (\S+)", text))),
        "log_lines": text.count("\n"),
    }


def trial(trial_id: str, label: str, *, keep_all=False, gold=(), clear_model=False,
          timeout_s=600, extra=None) -> dict:
    stop_server()
    if clear_model and HF_MODEL.exists():
        shutil.rmtree(HF_MODEL)
    if not keep_all:
        clear(LOC)
        for fac in gold:
            restore(FACTOR_LOC[fac])
    subprocess.run(["sync"], check=False)
    before = snapshot("before", trial_id)
    logdir = WORK / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    logpath = logdir / f"serve_{trial_id}.log"
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.monotonic()
    with logpath.open("wb") as logf:
        proc = subprocess.Popen(["bash", str(SERVE)], stdout=logf, stderr=subprocess.STDOUT,
                                env={**os.environ, "PORT": str(PORT), "CACHE_ROOT": str(CACHE_ROOT)},
                                start_new_session=True)
        ok = wait_for_health(time.monotonic() + timeout_s)
        total = time.monotonic() - t0
        running = snapshot("running", trial_id) if ok else None
        tpu_info = ""
        if ok:
            try:
                tpu_info = subprocess.run(["tpu-info"], capture_output=True, text=True, timeout=60).stdout
            except Exception as e:  # noqa: BLE001
                tpu_info = f"tpu-info failed: {e!r}"
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=120)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
    stop_server()
    after = snapshot("after", trial_id)
    rec = {
        "trial_id": trial_id, "label": label, "gold_factors": list(gold), "keep_all": keep_all,
        "clear_model": clear_model, "started_utc": started_utc,
        "startup_seconds": round(total, 2) if ok else None, "timed_out": not ok,
        "timeout_s": timeout_s, "poll_s": POLL_S,
        "cache_before": before, "cache_running": running, "cache_after": after,
        "milestones": parse_log(logpath.read_text(errors="replace")),
        "tpu_info_chip_lines": [l for l in tpu_info.splitlines() if "TPU" in l or "GiB" in l][:6],
        "log": logpath.name,
    }
    if extra:
        rec.update(extra)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "results.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("trial_id", "label", "startup_seconds", "timed_out")}), flush=True)
    return rec


def save_gold() -> dict:
    stop_server()
    if GOLD.exists():
        shutil.rmtree(GOLD)
    GOLD.mkdir(parents=True)
    out = {}
    for name in ("tier3", "vllm", "shm"):
        src = LOC[name]
        if src.exists():
            subprocess.run(["cp", "-a", str(src), str(GOLD / name)], check=True)
        else:
            (GOLD / name).mkdir()
        m = manifest(GOLD / name)
        out[name] = {"source_existed": src.exists(), "files": len(m), "bytes": sum(s for _, s in m)}
    (WORK / "gold_manifest.json").write_text(json.dumps({n: manifest(GOLD / n) for n in out}))
    (WORK / "gold_summary.json").write_text(json.dumps(out, indent=2))
    print("GOLD", json.dumps(out), flush=True)
    return out


def past(deadline_epoch: float) -> bool:
    return bool(deadline_epoch) and time.time() > deadline_epoch


def cmd_prep(a) -> None:
    recs = [trial("A1", "A: no model cache, all empty", clear_model=True, timeout_s=1800)]
    recs.append(trial("E0", "all empty, model cached"))
    k = 0
    while k < a.max_keep:
        k += 1
        if past(a.deadline):
            print("DEADLINE reached in prep", flush=True)
            break
        recs.append(trial(f"K{k}", "keep everything (process restart)", keep_all=True))
        s = [r["startup_seconds"] for r in recs if r["trial_id"].startswith("K")]
        if k >= a.min_keep and None not in s[-2:] and abs(s[-1] - s[-2]) <= 0.10 * s[-2]:
            break
    save_gold()
    print("PREP_DONE", flush=True)


def cmd_run(a) -> None:
    cells = [(v, t3, t2) for v in (0, 1) for t3 in (0, 1) for t2 in (0, 1)]
    plan = [(c, r) for c in cells for r in range(1, a.reps + 1)]
    random.Random(a.seed).shuffle(plan)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "run_order.json").write_text(json.dumps({"seed": a.seed, "order": plan}))
    done = set()
    rp = WORK / "results.jsonl"
    if rp.exists():
        for line in rp.read_text().splitlines():
            done.add(json.loads(line)["trial_id"])
    for i, ((v, t3, t2), rep) in enumerate(plan, 1):
        tid = f"F{i:02d}_V{v}T3{t3}T2{t2}_r{rep}"
        if tid in done:
            continue
        if past(a.deadline):
            print(f"DEADLINE reached before {tid}", flush=True)
            break
        gold = [f for f, on in (("V", v), ("T3", t3), ("T2", t2)) if on]
        trial(tid, f"V={'gold' if v else 'empty'} T3={'gold' if t3 else 'empty'} T2={'gold' if t2 else 'empty'}",
              gold=gold, extra={"order_index": i, "cell": {"V": v, "T3": t3, "T2": t2}, "rep": rep})
    print("RUN_DONE", flush=True)


def cmd_extra_a(a) -> None:
    for i in range(2, 2 + a.count):
        if past(a.deadline):
            print("DEADLINE reached before extra A", flush=True)
            break
        trial(f"A{i}", "A: no model cache, all empty", clear_model=True, timeout_s=1800)
    print("EXTRA_A_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("--min-keep", type=int, default=3); p.add_argument("--max-keep", type=int, default=5)
    r = sub.add_parser("run"); r.add_argument("--reps", type=int, default=3); r.add_argument("--seed", type=int, default=20261219)
    x = sub.add_parser("extra-a"); x.add_argument("--count", type=int, default=2)
    for s in (p, r, x):
        s.add_argument("--deadline", type=float, default=0.0, help="epoch seconds; no new trial starts after it")
    a = ap.parse_args()
    {"prep": cmd_prep, "run": cmd_run, "extra-a": cmd_extra_a}[a.cmd](a)


if __name__ == "__main__":
    main()

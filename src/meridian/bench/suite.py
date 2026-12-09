"""A/B benchmark on simulated sessions with known truth (book §9.2; metrics in bench/METRICS.md).

    python -m meridian.bench.suite --work DIR --version base=/path/to/old/src --version new=/path/to/src

Every version runs on the same simulated raw sessions (generated once, by this tree's simulator), in a
subprocess with its own source tree first on PYTHONPATH; the products are scored by this tree's
metrics. Results: DIR/results.json and a Markdown table DIR/report.md (mean and spread over seeds).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from ..sim.session import SimConfig, simulate
from .metrics import evaluate

SCENARIOS = {
    "mono": lambda s: SimConfig(n_frames=24, seed=s),
    "osc": lambda s: SimConfig(osc=True, n_frames=64, seed=s),
    "osc_bright": lambda s: SimConfig(osc=True, n_frames=64, seed=s, n_bright=12),
}
SEEDS = (11, 12, 13)


def _tree_rss(pid: int) -> int:
    kids: dict[int, list[int]] = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open(f"/proc/{p}/stat") as f:
                    parts = f.read().rsplit(")", 1)[1].split()
                kids.setdefault(int(parts[1]), []).append(int(p))
            except OSError:
                pass
    tot, stack = 0, [pid]
    while stack:
        q = stack.pop()
        try:
            with open(f"/proc/{q}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        tot += int(line.split()[1]) * 1024
        except OSError:
            pass
        stack += kids.get(q, [])
    return tot


def run_version(src: str, raw: str, out: str, eta: float, workers: int) -> dict:
    env = dict(os.environ, PYTHONPATH=src, PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-c", "import sys; from meridian.cli import main; sys.exit(main(sys.argv[1:]))",
           "run", raw, "--out", out, "--eta", f"{eta:g}", "--workers", str(workers)]
    t0 = time.time()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".log", "w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        peak = 0
        while p.poll() is None:
            peak = max(peak, _tree_rss(p.pid))
            time.sleep(0.2)
    return {"returncode": p.returncode, "wall_s": round(time.time() - t0, 2), "peak_rss_mib": round(peak / 2 ** 20, 1)}


def _sha(path: str) -> str:
    from ..contract import read_record
    r = read_record(path)
    return hashlib.sha256(np.ascontiguousarray(r.sci).tobytes()).hexdigest()[:16]


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
            out[key] = float(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--version", action="append", required=True, help="label=path/to/src")
    ap.add_argument("--scenario", action="append", help=f"subset of {list(SCENARIOS)}")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    versions = dict(v.split("=", 1) for v in a.version)
    seeds = [int(s) for s in a.seeds.split(",")]
    scen = a.scenario or list(SCENARIOS)
    os.makedirs(a.work, exist_ok=True)
    rpath = os.path.join(a.work, "results.json")
    results = json.load(open(rpath)) if os.path.exists(rpath) else {}
    for sc in scen:
        for s in seeds:
            raw = os.path.join(a.work, "sims", f"{sc}_s{s}")
            if not os.path.exists(os.path.join(raw, "truth", "truth.json")):
                simulate(SCENARIOS[sc](s), raw)
            for label, src in versions.items():
                key = f"{label}/{sc}/s{s}"
                out = os.path.join(a.work, "runs", label, f"{sc}_s{s}")
                if key in results and os.path.exists(os.path.join(out, "coadd_linear.fits")):
                    continue
                run = run_version(os.path.abspath(src), raw, out, a.eta, a.workers)
                entry = {"run": run}
                if run["returncode"] == 0:
                    try:
                        entry["metrics"] = evaluate(raw, out, a.eta)
                        entry["sha_coadd"] = _sha(os.path.join(out, "coadd_linear.fits"))
                    except Exception as e:     # a metric failure is a result, not a crash of the suite
                        entry["metrics_error"] = repr(e)
                results[key] = entry
                json.dump(results, open(rpath, "w"), indent=1)
                print(f"{key}: rc={run['returncode']} {run['wall_s']}s {run['peak_rss_mib']} MiB", flush=True)
    # reproducibility: rerun the first scenario/seed once more per version and compare the coadd bytes
    sc, s = scen[0], seeds[0]
    raw = os.path.join(a.work, "sims", f"{sc}_s{s}")
    for label, src in versions.items():
        key = f"{label}/repro"
        if key in results:
            continue
        out = os.path.join(a.work, "runs", label, f"{sc}_s{s}_again")
        run_version(os.path.abspath(src), raw, out, a.eta, a.workers)
        first = results.get(f"{label}/{sc}/s{s}", {}).get("sha_coadd")
        again = _sha(os.path.join(out, "coadd_linear.fits")) if os.path.exists(os.path.join(out, "coadd_linear.fits")) else None
        results[key] = {"identical": first is not None and first == again, "first": first, "again": again}
        json.dump(results, open(rpath, "w"), indent=1)
    write_report(results, list(versions), scen, seeds, os.path.join(a.work, "report.md"))
    return 0


def write_report(results: dict, labels: list[str], scen: list[str], seeds: list[int], path: str) -> None:
    lines = ["# Benchmark: " + " vs ".join(labels), "",
             f"Simulated sessions, seeds {seeds}; mean ± sd over seeds. Metrics: bench/METRICS.md.", ""]
    for sc in scen:
        flat = {lb: [_flatten({"run": results.get(f"{lb}/{sc}/s{s}", {}).get("run", {}),
                               **results.get(f"{lb}/{sc}/s{s}", {}).get("metrics", {})}) for s in seeds]
                for lb in labels}
        keys = sorted(set().union(*[set().union(*[set(f) for f in v]) for v in flat.values()]))
        lines += [f"## {sc}", "", "| metric | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for k in keys:
            if k.startswith(("grid.", "run.returncode")):
                continue
            cells = []
            for lb in labels:
                v = np.array([f[k] for f in flat[lb] if k in f])
                cells.append(f"{v.mean():.4g} ± {v.std():.2g}" if v.size else "—")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Reproducibility", ""]
    for lb in labels:
        r = results.get(f"{lb}/repro", {})
        lines.append(f"- {lb}: coadd bytes identical on a rerun: {r.get('identical')}")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())

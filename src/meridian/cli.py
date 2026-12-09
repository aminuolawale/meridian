"""Command-line entry point (DESIGN §11)."""

from __future__ import annotations

import argparse
import sys

from .contract import GateAction, read_record

_NOT_YET = {
    "bench": "M8",
}


def _parse_mem(text: str | None) -> int:
    if not text:
        return 0
    t = text.strip().lower().replace("ib", "").replace("b", "")
    mult = {"k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
    if t[-1] in mult:
        return int(float(t[:-1]) * mult[t[-1]])
    return int(float(t))


def _run(args) -> int:
    import os
    from .pipeline.run import RunOptions, run
    etas = [float(e) for e in args.eta.split(",") if e.strip()]
    if any(not 0 <= e <= 1 for e in etas):
        print("eta values must be in [0, 1]", file=sys.stderr)
        return 2
    out = args.out or os.path.join(os.path.abspath(args.input), "meridian_out")
    opts = RunOptions(input=args.input, out=out, etas=etas, seed=args.seed,
                      workers=args.workers or max(1, os.cpu_count() or 1), mem_bytes=_parse_mem(args.mem),
                      star_split=not args.no_star_split, exclude=args.exclude or [], keep_work=args.keep_work,
                      drizzle=not args.superpixel, coadd_only=args.coadd_only)
    run(opts)
    first = "coadd_linear.fits" if args.coadd_only else "science_eta" + format(etas[0], "g") + ".fits"
    print(f"\nNext: meridian inspect {os.path.join(out, first)}")
    return 0


def _replay(args) -> int:
    import json
    import os
    import numpy as np
    from astropy.io import fits
    from .pipeline.run import RunOptions, run
    with open(args.run_json) as f:
        rj = json.load(f)
    o = rj["options"]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.run_json)), "_replay")
    opts = RunOptions(input=o["input"], out=out, etas=o["etas"], seed=o["seed"], workers=o["workers"],
                      mem_bytes=o["mem_bytes"], star_split=o["star_split"], exclude=o.get("exclude", []),
                      drizzle=o.get("drizzle", True), coadd_only=o.get("coadd_only", False))
    run(opts)
    worst = 0.0
    sciences = [] if opts.coadd_only else [f"science_eta{e:g}.fits" for e in o["etas"]]
    for name in ["coadd_linear.fits"] + sciences:
        a = fits.getdata(os.path.join(os.path.dirname(os.path.abspath(args.run_json)), name), "SCI")
        b = fits.getdata(os.path.join(out, name), "SCI")
        d = float(np.nanmax(np.abs(a - b)) / max(float(np.nanmax(np.abs(a))), 1e-30))
        worst = max(worst, d)
        print(f"{name:<28} max |diff| / max |value| = {d:.3e}")
    ok = worst < 1e-4
    print("replay " + ("REPRODUCED" if ok else "DIFFERS"))
    return 0 if ok else 1


def _restore(args) -> int:
    """Stages 3-4 again from an archived coadd_linear.fits: colour, PSF, restoration, display."""
    import json
    import os
    import numpy as np
    from .pipeline.run import Reporter
    from .pipeline.stage34 import finish
    etas = [float(e) for e in args.eta.split(",") if e.strip()]
    if any(not 0 <= e <= 1 for e in etas):
        print("eta values must be in [0, 1]", file=sys.stderr)
        return 2
    rec = read_record(args.coadd)
    # keep the coadd's own ledger (Pass 1, Pass 2, stack surface); drop any earlier Stage 3-4 entries
    rec.meta.entries = [e for e in rec.meta.entries if not e.stage.startswith(("stage3.", "stage4"))]
    out = args.out or os.path.dirname(os.path.abspath(args.coadd))
    os.makedirs(out, exist_ok=True)
    stored = rec.psf

    def fallback(x, y):
        H, W = rec.shape
        p = np.maximum(stored.evaluate(2 * x / max(W - 1, 1) - 1, 2 * y / max(H - 1, 1) - 1), 0)
        return (p / p.sum()).astype(np.float32)
    log: list[str] = []
    outputs = finish(rec, out, etas, not args.no_star_split, Reporter(print), log,
                     fallback_psf_at=fallback if stored is not None else None)
    with open(os.path.join(out, "restore.json"), "w") as f:
        json.dump({"coadd": os.path.abspath(args.coadd), "etas": etas, "log": log,
                   "outputs": {k: {str(e): v for e, v in d.items()} for k, d in outputs.items() if isinstance(d, dict)},
                   "provenance": rec.meta.to_dict()}, f, indent=1, default=str)
    print(f"\nNext: meridian inspect {outputs['science'][etas[0]]}")
    return 0


def _inspect(path: str) -> int:
    rec = read_record(path)
    print(f"File:            {path}")
    print(f"Evidence level:  {rec.evidence.label}")
    shape = "x".join(map(str, rec.sci.shape))
    print(f"SCI:             {shape} float32; VAR: "
          f"{'full RGB covariance' if rec.has_full_rgb_covariance else 'diagonal'}")
    print(f"WCS:             {'yes' if rec.wcs is not None else 'none'}; "
          f"PSF modes: {rec.psf.n_modes if rec.psf else 0}")
    if rec.noise.is_white:
        print("Noise model:     diagonal only (correlations unknown, not shown to be absent)")
    else:
        print(f"Noise model:     common-mode {sorted(rec.noise.common_mode)}, "
              f"PSD for {len(rec.noise.tile_psd)} tiles")

    events = rec.meta.gate_events()
    print(f"\nGate decisions other than accept: {len(events)}")
    for e in events:
        g = e.gate
        marker = "⚠" if g.action in (GateAction.FALLBACK, GateAction.FAIL, GateAction.WARN) else "·"
        print(f"  {marker} {e.stage} [{g.gate}] {g.action.value}: {g.reason}")

    print(f"\nLedger ({len(rec.meta.entries)} entries):")
    for e in rec.meta.entries:
        inferred = ", ".join(f"{k}={v}" for k, v in e.params_inferred.items())
        print(f"  {e.stage:<24} {e.impl:<22} {e.evidence.label:<4} {inferred}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="meridian", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect", help="show evidence level, gate decisions and provenance of a product")
    p.add_argument("path")
    r = sub.add_parser("run", help="process a folder of raw frames (lights, and any bias/dark/flat)")
    r.add_argument("input", help="session folder; searched recursively, unsorted is fine")
    r.add_argument("--out", help="output folder (default: <input>/meridian_out)")
    r.add_argument("--eta", default="0.3,0.5,0.8", help="restoration dial value(s) in [0,1], comma-separated")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=0, help="parallel workers (default: all cores)")
    r.add_argument("--mem", help="memory budget for Pass 2, e.g. 8GiB (default: half of available)")
    r.add_argument("--no-star-split", action="store_true", help="render without PSF star/nebula separation")
    r.add_argument("--exclude", action="append", help="folder to skip (repeatable)")
    r.add_argument("--keep-work", action="store_true", help="keep intermediate work files")
    r.add_argument("--coadd-only", action="store_true",
                   help="write only coadd_linear.fits (and run.json); skip colour, restoration and display")
    r.add_argument("--superpixel", action="store_true",
                   help="OSC: stack 2x2 superpixels at half resolution instead of Bayer drizzle at full resolution")
    rp = sub.add_parser("replay", help="rerun from run.json and compare with the archived products")
    rp.add_argument("run_json")
    rp.add_argument("--out")
    rs = sub.add_parser("restore", help="rerun Stages 3-4 (colour, PSF, restoration, display) from coadd_linear.fits")
    rs.add_argument("coadd", help="a coadd_linear.fits written by `meridian run`")
    rs.add_argument("--out", help="output folder (default: the coadd's folder)")
    rs.add_argument("--eta", default="0.3,0.5,0.8", help="restoration dial value(s) in [0,1], comma-separated")
    rs.add_argument("--no-star-split", action="store_true", help="restore and render without the star layer")
    sim = sub.add_parser("simulate", help="write a synthetic raw session with known truth")
    sim.add_argument("out")
    sim.add_argument("--frames", type=int, default=16)
    sim.add_argument("--osc", action="store_true", help="one-shot-colour (RGGB) instead of mono")
    sim.add_argument("--size", default="480x360", help="raw WxH")
    sim.add_argument("--seed", type=int, default=1)
    for name in _NOT_YET:
        sp = sub.add_parser(name, help=f"not implemented (milestone {_NOT_YET[name]})")
        sp.add_argument("args", nargs="*")

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        return _inspect(args.path)
    if args.cmd == "run":
        return _run(args)
    if args.cmd == "replay":
        return _replay(args)
    if args.cmd == "restore":
        return _restore(args)
    if args.cmd == "simulate":
        from .sim.session import SimConfig, simulate
        w, h = (int(v) for v in args.size.lower().split("x"))
        cfg = SimConfig(width=w, height=h, n_frames=args.frames, osc=args.osc, seed=args.seed)
        simulate(cfg, args.out)
        print(f"wrote a synthetic session to {args.out} (truth in {args.out}/truth/)")
        return 0
    print(f"meridian {args.cmd}: not implemented yet (milestone {_NOT_YET[args.cmd]}, see DESIGN.md §10)",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

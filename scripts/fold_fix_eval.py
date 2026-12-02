#!/usr/bin/env python
"""Test bed for fixing folds: garments laid flat with one known fold
(scripts/make_fold_states.py), the robots only check the shape and fix it
(spread_run --strategy fix-only). Several trials at once on one GPU.

    python scripts/fold_fix_eval.py --out results/ --seeds 0 1 [--workers 8] [--video] [--only shirt_sleeve]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-time", type=float, default=400.0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="state name prefixes to run, e.g. shirt_sleeve towel")
    args = ap.parse_args()
    states = args.out / "states"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_fold_states.py"), "--out", str(states), "--seeds",
                    *map(str, args.seeds)], check=True, stdout=subprocess.DEVNULL)
    index = json.loads((states / "index.json").read_text())
    if args.only:
        index = [e for e in index if any(e["tag"].startswith(p) for p in args.only)]
    t0 = time.time()

    def run(e):
        cmd = [sys.executable, "-m", "laundrybot.eval.spread_run", "--item", e["item"], "--seed", str(e["seed"]),
               "--strategy", "fix-only", "--start-state", str(states / f"{e['tag']}.npz"), "--tag", e["tag"],
               "--out", str(args.out / "trials"), "--max-time", str(args.max_time)] + (["--video"] if args.video else [])
        with open(args.out / f"{e['tag']}.log", "w") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        rf = args.out / "trials" / f"{e['tag']}.json"
        r = json.loads(rf.read_text()) if rf.exists() else {"error": f"exit {code}"}
        r.update(fold=e["fold"], side=e["side"], state=e["tag"])
        print(f"[{time.time() - t0:5.0f}s] {e['tag']}: {r.get('start')} -> {r.get('final')} {r.get('error') or ''}", flush=True)
        return r

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, index))
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    lines = ["| garment, fold | seed | folded | start | final | sweeps (level: gain) | errors |", "|---|---|---|---|---|---|---|"]
    for r in results:
        sweeps = ", ".join(f"{s.get('level', s.get('mode'))}: {s.get('gain', 0):+.2f}" if s.get("done") else f"{s.get('mode')}: not done"
                           for s in r.get("samples", []) if s.get("strategy") == "fix")
        lines.append(f"| {r.get('item')} {r['fold']} | {r.get('seed')} | {r['side']} | {r.get('start', '-')} | {r.get('final', '-')} | {sweeps or '-'} | "
                     f"{r.get('error') or ''} |")
    ok = [r for r in results if "final" in r]
    for side in ("over", "under"):
        rs = [r for r in ok if r["side"] == side]
        if rs:
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            lines.append(f"| **mean, folded {side}** | | {side} | {m('start'):.3f} | {m('final'):.3f} | | |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

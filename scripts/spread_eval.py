#!/usr/bin/env python
"""Compare flattening strategies on many crumpled garments, several at once on
one GPU. Writes results.json, a summary table (summary.md) and a contact sheet
(sheet.png: before | after for every trial).

    python scripts/spread_eval.py --out results/ --items towel shirt pants --seeds 0 1 2 --strategies diagonal edge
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
    ap.add_argument("--items", nargs="+", default=["towel", "shirt", "pants"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seed-range", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="instead of --seeds")
    ap.add_argument("--trial-args", default="", help='extra arguments for each trial, e.g. "--model edge_scorer.json"')
    ap.add_argument("--strategies", nargs="+", default=["diagonal", "edge"])
    ap.add_argument("--workers", type=int, default=4, help="trials running at once on the GPU")
    ap.add_argument("--max-time", type=float, default=None, help="sim seconds per trial (testing edges takes longer)")
    ap.add_argument("--video", action="store_true", help="record each trial as an mp4")
    args = ap.parse_args()
    if args.video:
        args.trial_args += " --video"
    if args.max_time is not None:
        args.trial_args += f" --max-time {args.max_time}"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.seed_range:
        args.seeds = list(range(args.seed_range[0], args.seed_range[1] + 1))
    # garment by garment, every strategy on each, so a run cut short is still a fair comparison
    trials = [(i, s, st) for s in args.seeds for i in args.items for st in args.strategies]
    t0 = time.time()

    def run(trial):
        item, seed, strategy = trial
        log = args.out / f"{item}_s{seed}_{strategy}.log"
        cmd = [sys.executable, "-m", "laundrybot.eval.spread_run", "--item", item, "--seed", str(seed),
               "--strategy", strategy, "--out", str(args.out / "trials")] + args.trial_args.split()
        with open(log, "w") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        res_file = args.out / "trials" / f"{item}_s{seed}_{strategy}.json"
        res = json.loads(res_file.read_text()) if res_file.exists() else {"item": item, "seed": seed, "strategy": strategy, "error": f"exit {code}"}
        print(f"[{time.time() - t0:5.0f}s] {item} seed {seed} {strategy}: {res.get('start')} -> {res.get('final')} {res.get('error') or ''}", flush=True)
        return res

    def prepare(case):  # one crumple per (item, seed), so every strategy starts from the same one
        item, seed = case
        cmd = [sys.executable, "-m", "laundrybot.eval.spread_run", "--item", item, "--seed", str(seed), "--prepare",
               "--out", str(args.out / "trials")]
        subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, [(i, s) for i in args.items for s in args.seeds]))
        print(f"[{time.time() - t0:5.0f}s] crumples ready", flush=True)
        results = list(pool.map(run, trials))
    (args.out / "results.json").write_text(json.dumps(results, indent=1))

    lines = ["| strategy | item | trials | start (mean) | final (mean) | gain (mean) | best (mean) | errors |", "|---|---|---|---|---|---|---|---|"]
    for st in args.strategies:
        for item in args.items + ["ALL"]:
            rs = [r for r in results if r["strategy"] == st and (item == "ALL" or r["item"] == item) and "final" in r]
            errs = sum(1 for r in results if r["strategy"] == st and (item == "ALL" or r["item"] == item) and r.get("error"))
            if rs:
                m = lambda k: sum(r[k] for r in rs) / len(rs)
                lines.append(f"| {st} | {item} | {len(rs)} | {m('start'):.2f} | {m('final'):.2f} | {m('gain'):+.2f} | {m('best'):.2f} | {errs} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import cv2
    import numpy as np

    imgs = []
    for r in results:
        f = args.out / "trials" / f"{r['item']}_s{r['seed']}_{r['strategy']}.png"
        if f.exists():
            im = cv2.imread(str(f))
            cv2.putText(im, f"{r['item']} s{r['seed']} {r['strategy']}: {r.get('start')} -> {r.get('final')}", (8, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            imgs.append(im)
    if imgs:
        cols = len(args.strategies)
        while len(imgs) % cols:
            imgs.append(np.zeros_like(imgs[0]))
        sheet = np.vstack([np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)])
        cv2.imwrite(str(args.out / "sheet.png"), sheet)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

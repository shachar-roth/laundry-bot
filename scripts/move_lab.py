#!/usr/bin/env python
"""The move lab: which physical move lays out which fold, recognition aside.

Every move is tried from the very same saved garment state, told the truth by
the simulator's oracle (eval/oracle.py: what is folded, which side, where every
point belongs). The true coverage gain says what each move can do when
recognition is perfect.

States:
  - planted folds: the flat garment with one known fold (make_fold_states.py),
    the standard ones and/or random ones (any direction, 8-24 cm, on top or tucked);
  - crumples after spreading: a normal run (edge-learned-more) from each crumple,
    its last state saved - what fold fixing really faces.

    python scripts/move_lab.py --out results/ --random 12 --moves peel tuck-any rod-over
    python scripts/move_lab.py --out results/ --crumples 300 305 --moves peel place

Writes trials/<state>__<move>.json (spread_run results), lab.json (one row per
trial: the flap the first move went for and the true gains) and summary.md.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = [sys.executable, "-m", "laundrybot.eval.spread_run"]
MOVES = ["rod-over", "rod-under", "tuck", "tuck-any", "peel", "peel1", "place"]


def size_class(a: float) -> str:
    return "small (<300 cm2)" if a < 0.03 else "medium (300-800)" if a < 0.08 else "big (>=800)"


def row_of(r: dict, state: dict, move: str) -> dict:
    fx = [s for s in r.get("samples", []) if s.get("strategy") == "fix"]
    first = fx[0] if fx else {}
    checks = r.get("checks", [])
    folded0 = sum(a for _, a in checks[0]["missing"]) if checks else None
    folded1 = sum(a for _, a in checks[-1]["missing"]) if checks else None
    return {
        "state": state["tag"], "kind": state["kind"], "item": state["item"], "move": move, "error": r.get("error"),
        "start": r.get("start"), "final": r.get("final"),
        "part": first.get("part"), "on_top": first.get("p_on_top"), "flap_m2": first.get("missing_m2"), "depth": first.get("depth"),
        "started": bool(first.get("done")), "first_gain": first.get("gain"),
        "gain": round(sum(s.get("gain", 0.0) for s in fx), 4), "moves": len(fx), "moves_done": sum(bool(s.get("done")) for s in fx),
        "folded_before": folded0, "folded_after": folded1,
        "before": first.get("before"),
    }


def summarise(rows: list[dict]) -> str:
    out = ["# Move lab", "",
           "True coverage gain of each move from the same state (oracle recognition). A trial runs the one move, repeated "
           "while it helps, on the biggest flaps (up to --fix-max moves). 'first' = the first move on the biggest flap; "
           "'all' = every move of the trial. 'n/a' = the move couldn't start.", ""]
    by_state = defaultdict(dict)
    for r in rows:
        by_state[r["state"]][r["move"]] = r
    moves = [m for m in MOVES if any(m in v for v in by_state.values())]
    # the situation: the oracle's view of the biggest flap, from any trial of the state
    situ = {}
    for st, v in by_state.items():
        s = next((r for r in v.values() if r["part"] is not None), None)
        if s is None:
            situ[st] = None
            continue
        side = "on top" if s["on_top"] == 1.0 else "tucked"
        situ[st] = (s["item"], s["kind"], side, size_class(s["flap_m2"]), s["part"])
    groups = defaultdict(list)
    for st, k in situ.items():
        if k is not None:
            groups[(k[0], k[2], k[3])].append(st)
    out += ["## By situation (garment, side, flap size): mean true gain of all moves in a trial", "",
            "| situation | n | " + " | ".join(moves) + " | best |", "|---" * (len(moves) + 3) + "|"]
    for key in sorted(groups):
        sts = groups[key]
        cells, means = [], {}
        for m in moves:
            g = [by_state[s][m]["gain"] for s in sts if m in by_state[s] and by_state[s][m]["started"]]
            n_all = sum(m in by_state[s] for s in sts)
            means[m] = np.mean(g) if g else None
            cells.append(f"{np.mean(g):+.3f} ({len(g)}/{n_all})" if g else f"n/a (0/{n_all})")
        best = max((m for m in moves if means[m] is not None), key=lambda m: means[m], default="-")
        out.append(f"| {key[0]}, {key[1]}, {key[2]} | {len(sts)} | " + " | ".join(cells) + f" | {best} |")
    out += ["", "Each cell: mean gain over the trials where the move started (started / tried).", "",
            "## Every state", "", "| state | flap | before | " + " | ".join(moves) + " |", "|---" * (len(moves) + 3) + "|"]
    for st in sorted(by_state):
        k = situ[st]
        v = by_state[st]
        before = next((r["before"] for r in v.values() if r["before"] is not None), None)
        desc = f"{k[4]}, {k[2]}, {next(r['flap_m2'] for r in v.values() if r['flap_m2'] is not None) * 1e4:.0f} cm2" if k else "no fold"
        cells = []
        for m in moves:
            r = v.get(m)
            cells.append("-" if r is None else "err" if r["error"] else "n/a" if not r["started"] else f"{r['gain']:+.3f}")
        out.append(f"| {st} | {desc} | {before if before is not None else '-'} | " + " | ".join(cells) + " |")
    # what's still unsolved: states where no move got the flap out
    out += ["", "## Unsolved: no move gained 0.02 or more", ""]
    for st in sorted(by_state):
        best = max((r["gain"] for r in by_state[st].values() if r["started"]), default=None)
        if situ[st] is not None and (best is None or best < 0.02):
            out.append(f"- {st}: {situ[st][4]}, {situ[st][2]} (best {best if best is not None else 'nothing started'})")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--moves", nargs="+", default=MOVES, choices=MOVES)
    ap.add_argument("--standard", type=int, nargs="*", default=[], help="seeds for the standard planted folds")
    ap.add_argument("--random", type=int, default=0, help="N random planted folds")
    ap.add_argument("--first", type=int, default=0, help="--random: first seed")
    ap.add_argument("--crumples", type=int, nargs="*", default=[], help="crumple seeds: spread normally first, then try the moves")
    ap.add_argument("--items", nargs="+", default=["towel", "shirt", "pants"], help="--crumples: garments")
    ap.add_argument("--only", nargs="+", default=None, help="state name prefixes to keep")
    ap.add_argument("--fix-max", type=int, default=3)
    ap.add_argument("--settle", type=float, default=10.0, help="seconds the cloth settles before the start is measured")
    ap.add_argument("--max-time", type=float, default=500.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--video", nargs="*", default=None, help="record videos (of these state prefixes; none listed: all)")
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary.md from the trials already in --out")
    args = ap.parse_args()
    out, trials, states_dir = args.out, args.out / "trials", args.out / "states"
    for d in (trials, states_dir):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    states = []
    index_f = out / "states.json"
    if args.summary_only:
        states = json.loads(index_f.read_text())
    else:
        for gen in ([["--seeds", *map(str, args.standard)]] if args.standard else []) + \
                   ([["--random", str(args.random), "--first", str(args.first)]] if args.random else []):
            sub = states_dir / ("random" if gen[0] == "--random" else "standard")
            subprocess.run([sys.executable, str(ROOT / "scripts" / "make_fold_states.py"), "--out", str(sub), *gen],
                           check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
            for e in json.loads((sub / "index.json").read_text()):
                states.append({"tag": e["tag"], "item": e["item"], "seed": e["seed"], "kind": "planted",
                               "path": str(sub / f"{e['tag']}.npz")})

        def spread_first(case):
            item, seed = case
            tag = f"{item}_crumple_s{seed}"
            sdir = states_dir / "crumples" / tag
            with open(out / f"{tag}_spread.log", "w") as f:
                subprocess.run(RUN + ["--item", item, "--seed", str(seed), "--strategy", "edge-learned-more", "--no-images",
                                      "--tag", tag, "--save-states", str(sdir), "--out", str(out / "spreads"),
                                      "--max-time", "900"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            saved = sorted(sdir.glob(f"{tag}_after*.npz"), key=lambda p: int(p.stem.rsplit("after", 1)[1]))
            if not saved:
                say(f"{tag}: no state saved")
                return None
            say(f"{tag}: spread, {len(saved)} states, last coverage {float(np.load(saved[-1])['coverage']):.3f}")
            return {"tag": tag, "item": item, "seed": seed, "kind": "crumple", "path": str(saved[-1])}

        if args.crumples:
            with ThreadPoolExecutor(args.workers) as pool:
                states += [s for s in pool.map(spread_first, [(i, s) for i in args.items for s in args.crumples]) if s]
        if args.only:
            states = [s for s in states if any(s["tag"].startswith(p) for p in args.only)]
        index_f.write_text(json.dumps(states, indent=1))
        say(f"{len(states)} states x {len(args.moves)} moves")

        def trial(job):
            st, move = job
            tag = f"{st['tag']}__{move}"
            cmd = RUN + ["--item", st["item"], "--seed", str(st["seed"]), "--strategy", "fix-only-oracle", "--moves", move,
                         "--fix-max", str(args.fix_max), "--start-state", st["path"], "--tag", tag, "--out", str(trials),
                         "--max-time", str(args.max_time), "--no-images", "--settle", str(args.settle), "--save-states", str(out / "after" / st["tag"])]
            if args.video is not None and (not args.video or any(st["tag"].startswith(p) for p in args.video)):
                cmd.append("--video")
            with open(out / f"{tag}.log", "w") as f:
                code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            rf = trials / f"{tag}.json"
            r = json.loads(rf.read_text()) if rf.exists() else {"error": f"exit {code}"}
            row = row_of(r, st, move)
            say(f"{tag}: {row['start']} -> {row['final']} gain {row['gain']:+.3f} ({row['moves_done']}/{row['moves']} moves)"
                f" {row['error'] or ''}")
            return row

        jobs = [(s, m) for s in states for m in args.moves]
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(trial, jobs))
    rows = []
    for st in states:
        for m in MOVES:
            rf = trials / f"{st['tag']}__{m}.json"
            if rf.exists():
                rows.append(row_of(json.loads(rf.read_text()), st, m))
    (out / "lab.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.md").write_text(summarise(rows))
    print(summarise(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

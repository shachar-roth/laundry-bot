#!/usr/bin/env python
"""Combine move-lab runs (scripts/move_lab.py) into one report.

    python scripts/move_lab_report.py output/cloud/<run> [<run> ...] [--out report.md]

Each state was tried with every move on one machine; a state's trials are only
compared with each other. For every situation (garment, side the flap lies on,
flap size; planted fold or crumple) it gives the mean true gain of each move,
the best single move for that situation, and the best move per state (what is
physically possible if you also knew which move to pick), and lists what no
move solved.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from move_lab import MOVES, size_class  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    by_state = defaultdict(dict)
    for run in args.runs:
        f = run / "lab.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text()):
            by_state[r["state"]][r["move"]] = r | {"run": run.name}
    lines = []
    say = lines.append
    situ = {}
    for st, v in by_state.items():
        s = next((r for r in v.values() if r["part"] is not None), None)
        if s is not None:
            situ[st] = (s["kind"], s["item"], "on top" if s["on_top"] == 1.0 else "tucked", size_class(s["flap_m2"]), s["part"], s["before"])
    moves = [m for m in MOVES if any(m in v for v in by_state.values())]
    gain = lambda st, m: by_state[st][m]["gain"] if m in by_state[st] and by_state[st][m]["started"] and not by_state[st][m]["error"] else None

    say(f"# Move lab: {len(situ)} states with a fold ({sum(1 for s in by_state if s not in situ)} without), {len(moves)} moves\n")
    say("Mean true coverage gain of each move from the same start (oracle recognition, up to 3 moves per trial). "
        "In brackets: trials where the move could start / tried. **Bold**: the best move for the situation.\n")
    groups = defaultdict(list)
    for st, k in situ.items():
        groups[(k[0], k[1], k[2], k[3])].append(st)
    say("| situation | n | " + " | ".join(moves) + " | best per state |")
    say("|---" * (len(moves) + 3) + "|")
    for key in sorted(groups):
        sts = groups[key]
        means = {}
        for m in moves:
            g = [gain(s, m) for s in sts if gain(s, m) is not None]
            means[m] = (np.mean(g), len(g)) if g else None
        best = max((m for m in moves if means[m]), key=lambda m: means[m][0], default=None)
        cells = []
        for m in moves:
            n_all = sum(m in by_state[s] for s in sts)
            if means[m] is None:
                cells.append(f"- (0/{n_all})")
            else:
                c = f"{means[m][0]:+.3f} ({means[m][1]}/{n_all})"
                cells.append(f"**{c}**" if m == best else c)
        oracle_best = [max((gain(s, m) for m in moves if gain(s, m) is not None), default=0.0) for s in sts]
        say(f"| {key[0]}: {key[1]}, {key[2]}, {key[3]} | {len(sts)} | " + " | ".join(cells) + f" | {np.mean(oracle_best):+.3f} |")

    say("\n## Overall\n")
    for kind in ("planted", "crumple"):
        sts = [s for s in situ if situ[s][0] == kind]
        if not sts:
            continue
        say(f"**{kind}** ({len(sts)} states):\n")
        for m in moves:
            g = [gain(s, m) for s in sts if gain(s, m) is not None]
            hurt = sum(x < -0.02 for x in g)
            if g:
                say(f"- {m}: mean {np.mean(g):+.3f} over {len(g)} started, made it worse (< -0.02) in {hurt}")
        best = [max((gain(s, m) for m in moves if gain(s, m) is not None), default=0.0) for s in sts]
        say(f"- best move per state: mean {np.mean(best):+.3f}; gains >= 0.02 in {sum(b >= 0.02 for b in best)} of {len(sts)}")
        for m in moves + ["best"]:
            fb, fa, cov = [], [], []
            for s in sts:
                cands = [(gain(s, mm), mm) for mm in moves if gain(s, mm) is not None]
                mm = max(cands)[1] if m == "best" and cands else m
                r = by_state[s].get(mm)
                if r is None or not r["started"] or r["error"] or r["folded_before"] is None:
                    continue
                fb.append(r["folded_before"]); fa.append(r["folded_after"]); cov.append(r["final"])
            if fb:
                say(f"  - folded area left, {m}: {1e4 * np.mean(fb):.0f} -> {1e4 * np.mean(fa):.0f} cm2 "
                    f"({100 * (1 - np.sum(fa) / max(np.sum(fb), 1e-9)):.0f}% unfolded); final coverage {np.mean(cov):.3f}")
        say("")

    say("## Unsolved: no move gained 0.02\n")
    for st in sorted(situ):
        b = max(((gain(st, m), m) for m in moves if gain(st, m) is not None), default=(None, None))
        if b[0] is None or b[0] < 0.02:
            k = situ[st]
            say(f"- {st} ({by_state[st][next(iter(by_state[st]))]['run']}): {k[4]}, {k[2]}, {k[3]}, start {k[5]}; best {b[1]} {b[0]}")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Train the edge-choice CNN (laundrybot/edge_net.py) on side-by-side spreads.

Inputs: branch runs (scripts/spread_branch.py: branches.json, and decisions/
with what the robots saw at the choice) and, for older branch runs, replayed
decisions (scripts/replay_decisions.py).

    python scripts/train_edge_net.py --branches output/cloud/*-spread_branch --replays output/cloud/*-replay_decisions

Cross-validates by garment and reports, on held-out garments, the mean gain of
the edge the network would choose next to the hand-written pick, the average
edge and the best edge tried. --save trains on everything and writes
laundrybot/models/edge_net.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laundrybot.edge_net import NET_PATH, SCALARS, SIZE, EdgeNet, decision_inputs  # noqa: E402


class Net(nn.Module):
    def __init__(self, n_scalar: int, width=(16, 32, 32), hidden=64, dropout=0.3):
        super().__init__()
        c = [4, *width]
        for k in range(3):
            setattr(self, f"conv{k}", nn.Conv2d(c[k], c[k + 1], 3, padding=1))
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(c[3] * (SIZE // 8) ** 2 + n_scalar, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x, s):
        for k in range(3):
            x = torch.max_pool2d(torch.relu(getattr(self, f"conv{k}")(x)), 2)
        z = torch.cat([x.flatten(1), s], 1)
        return self.fc2(torch.relu(self.fc1(self.drop(z))))[:, 0]


def load(branch_dirs: list[Path], replay_dirs: list[Path]):
    """One row per (state, distinct edge): patch, scalars, gain, gain relative to the state's mean."""
    decisions = {}
    for r in replay_dirs:
        for f in (r / "decisions").rglob("*.npz"):
            decisions[(f.parent.name, f.stem)] = f
    for b in branch_dirs:
        for f in (b / "decisions").glob("*_p0_r0.npz") if (b / "decisions").exists() else []:
            decisions.setdefault((b.name, f.stem.rsplit("_p0_r0", 1)[0]), f)
    P, S, gain, rel, group, garment, pick = [], [], [], [], [], [], []
    skipped = 0
    for b in branch_dirs:
        f = b / "branches.json"
        if not f.exists():
            continue
        by = defaultdict(lambda: defaultdict(list))
        for r in json.loads(f.read_text()):
            by[r["state"]][r["pick"]].append(r)
        for st, picks in by.items():
            if len(picks) < 2 or (b.name, st) not in decisions:
                skipped += 1
                continue
            z = np.load(decisions[(b.name, st)])
            patches, _ = decision_inputs(z)
            feats = json.loads(str(z["features"]))
            if any(k >= len(feats) or abs(feats[k]["edge_len"] - rs[0]["features"]["edge_len"]) > 2e-3 for k, rs in picks.items()):
                skipped += 1  # replay's candidates differ from the run's
                continue
            g = {k: float(np.mean([r["gain"] for r in rs])) for k, rs in picks.items()}
            m = float(np.mean(list(g.values())))
            for k, rs in picks.items():
                f0 = rs[0]["features"]
                P.append(patches[k])
                S.append([float(f0.get(n, 0.0)) if np.isfinite(f0.get(n, 0.0)) else 0.0 for n in SCALARS])
                gain.append(g[k]); rel.append(g[k] - m); pick.append(k)
                group.append(f"{b.name}/{st}"); garment.append(f"{rs[0]['item']}{rs[0]['seed']}")
    print(f"{len(P)} edges from {len(set(group))} states ({skipped} states skipped)")
    return (np.array(P, np.float32), np.array(S, np.float32), np.array(gain), np.array(rel), np.array(group),
            np.array(garment), np.array(pick))


def fit(P, S, y, epochs=80, seed=0, lr=1e-3, wd=1e-3, **kw):
    torch.manual_seed(seed)
    s_mean, s_std = S.mean(0), S.std(0) + 1e-6
    net = Net(S.shape[1], **kw)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    X, Sn, Y = torch.tensor(P), torch.tensor((S - s_mean) / s_std), torch.tensor(y / 0.05, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // 32)):
            x = X[idx]
            flip = torch.tensor(rng.random(len(idx)) < 0.5)
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)  # mirror = same action
            loss = ((net(x, Sn[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, s_mean, s_std


def predict(model, P, S):
    net, s_mean, s_std = model
    with torch.no_grad():
        X, Sn = torch.tensor(P), torch.tensor((S - s_mean) / s_std)
        return 0.5 * (net(X, Sn) + net(X.flip(-1), Sn)).numpy() * 0.05


def policy(pred, gain, group, pick):
    ch, ha, av, be = [], [], [], []
    for g in np.unique(group):
        i = np.where(group == g)[0]
        if not (pick[i] == 0).any():
            continue
        ch.append(gain[i[np.argmax(pred[i])]]); ha.append(gain[i[pick[i] == 0][0]]); av.append(gain[i].mean()); be.append(gain[i].max())
    return {"chosen": round(float(np.mean(ch)), 4), "hand": round(float(np.mean(ha)), 4), "average edge": round(float(np.mean(av)), 4),
            "best edge": round(float(np.mean(be)), 4), "states": len(ch),
            "chosen_beats_hand": round(float(np.mean(np.array(ch) > np.array(ha))), 3),
            "chosen_below_hand": round(float(np.mean(np.array(ch) < np.array(ha))), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branches", type=Path, nargs="+", required=True)
    ap.add_argument("--replays", type=Path, nargs="*", default=[])
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ensemble", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", type=Path, default=NET_PATH)
    args = ap.parse_args()
    torch.set_num_threads(4)
    P, S, gain, rel, group, garment, pick = load(args.branches, args.replays)
    ug = np.unique(garment)
    fold_of = dict(zip(ug, np.random.default_rng(0).permutation(len(ug)) % args.folds))
    F = np.array([fold_of[g] for g in garment])
    pred = np.zeros(len(P))
    for k in range(args.folds):
        tr, te = F != k, F == k
        for e in range(args.ensemble):
            m = fit(P[tr], S[tr], rel[tr], epochs=args.epochs, seed=e, wd=args.wd, dropout=args.dropout)
            pred[te] += predict(m, P[te], S[te]) / args.ensemble
    report = {"edges": len(P), "states": len(np.unique(group)), "garments": len(ug), "cv": policy(pred, gain, group, pick),
              "epochs": args.epochs, "wd": args.wd, "dropout": args.dropout, "ensemble": args.ensemble}
    for it in ["towel", "shirt", "pants"]:
        sel = np.array([g.startswith(it) for g in garment])
        report[f"cv_{it}"] = policy(pred[sel], gain[sel], group[sel], pick[sel])
    print(json.dumps(report, indent=1))
    if args.save:
        params = {}
        models = [fit(P, S, rel, epochs=args.epochs, seed=e, wd=args.wd, dropout=args.dropout) for e in range(args.ensemble)]
        for e, (net, s_mean, s_std) in enumerate(models):
            sd = {k: v.numpy() for k, v in net.state_dict().items()}
            params.update({f"m{e}/{k}": v for k, v in sd.items()})
            params[f"m{e}/s_mean"], params[f"m{e}/s_std"] = s_mean, s_std
        params["info"] = json.dumps({**report, "scalars": SCALARS, "members": args.ensemble, "scale": 0.05})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **params)
        # check the numpy forward pass against torch
        net = EdgeNet.load(args.out)
        a = net.predict(P[0], S[0])
        b = float(np.mean([predict(m, P[:1], S[:1])[0] for m in models]))
        print(f"model written to {args.out} (numpy {a:.5f} vs torch {b:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

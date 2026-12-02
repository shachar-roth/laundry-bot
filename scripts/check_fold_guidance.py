#!/usr/bin/env python
"""Offline: does knowing what's still folded help choose the next edge?
For every branch state: flat-shape check on the camera outline, then for each of the
6 edges tried: does its spread pull toward the missing part? Compare with the gains.

    python scripts/check_fold_guidance.py output/cloud/<branch run> ...
"""
import sys, json, glob, collections
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from laundrybot.garment_check import check
from laundrybot.spreading import EdgeScorer

scorer = EdgeScorer.load()
rows = []
for run in sys.argv[1:]:
    br = json.load(open(f"{run}/branches.json"))
    by = collections.defaultdict(dict)
    for b in br:
        if b.get("error") is None and b.get("gain") is not None and b["rep"] == 0:
            by[b["state"]][b["rank"]] = b["gain"]
    for state, gains in by.items():
        dumps = sorted(glob.glob(f"{run}/decisions/{state}_p0_r0.npz"))
        if not dumps or len(gains) < 4:
            continue
        z = np.load(dumps[0])
        outl, plen = z["outline"], z["piece_len"]
        pieces = np.split(outl, np.cumsum(plen)[:-1])
        item = state.split("_")[0]
        chk = check(item, pieces)
        feats = json.loads(str(z["features"]))
        for k, g in gains.items():
            if k >= len(z["grabs"]):
                continue
            e = z["grabs"][k].mean(axis=0)
            pull = -z["normals"][k] / np.linalg.norm(z["normals"][k])
            toward = align = 0.0
            if chk.missing:
                tot = sum(m.area for m in chk.missing)
                for m in chk.missing:
                    d = m.centre - e
                    toward += m.area / tot * float(pull @ (d / max(np.linalg.norm(d), 1e-6)))
                    align += m.area / tot * float(pull @ m.direction)
            rows.append(dict(state=state, item=item, garment=state.rsplit("_", 1)[0], k=k, gain=g, learned=scorer.predict(feats[k]),
                             hand=-k, toward=toward, align=align, coverage=chk.coverage, fit=chk.fit))
print("states", len({r['state'] for r in rows}), "edges", len(rows))

def within(key, sel=None):
    rho = []
    st = collections.defaultdict(list)
    for r in rows:
        if sel is None or sel(r): st[r["state"]].append(r)
    for s, rs in st.items():
        if len(rs) < 4: continue
        a = np.argsort(np.argsort([r[key] for r in rs])); b = np.argsort(np.argsort([r["gain"] for r in rs]))
        if np.std(a) > 0: rho.append(np.corrcoef(a, b)[0, 1])
    return round(float(np.nanmean(rho)), 3), len(rho)

for key in ("hand", "learned", "toward", "align"):
    print(f"within-state rank correlation with gain, {key:8s}: all {within(key)}  fit>=0.85 {within(key, lambda r: r['fit'] >= 0.85)}")

# policy: pick argmax(learned_z + w * toward) per state; w chosen by leave-garment-out
st = collections.defaultdict(list)
for r in rows: st[r["state"]].append(r)
states = [s for s, rs in st.items() if len(rs) >= 4]
garments = sorted({st[s][0]["garment"] for s in states})
def pick_gain(s, w, key="toward"):
    rs = st[s]; L = np.array([r["learned"] for r in rs]); L = (L - L.mean()) / (L.std() + 1e-9)
    T = np.array([r[key] for r in rs]); j = int(np.argmax(L + w * T)); return rs[j]["gain"]
ws = [0, 0.25, 0.5, 1, 2, 4]
for key in ("toward", "align"):
    res = []
    rng = np.random.default_rng(0); folds = {g: rng.integers(5) for g in garments}
    for f in range(5):
        tr = [s for s in states if folds[st[s][0]["garment"]] != f]; te = [s for s in states if folds[st[s][0]["garment"]] == f]
        w = max(ws, key=lambda w: np.mean([pick_gain(s, w, key) for s in tr]))
        res += [pick_gain(s, w, key) for s in te]
    print(f"{key}: learned alone {np.mean([pick_gain(s, 0) for s in states]):.4f}  learned+{key} (CV) {np.mean(res):.4f}  "
          f"per w: " + " ".join(f"{w}:{np.mean([pick_gain(s, w, key) for s in states]):.4f}" for w in ws))
print("hand pick", round(float(np.mean([[r for r in st[s] if r["k"] == 0][0]["gain"] for s in states if any(r["k"] == 0 for r in st[s])])), 4),
      "best", round(float(np.mean([max(r["gain"] for r in st[s]) for s in states])), 4))
print("--- by how laid out the state is (estimated coverage)")
for lo, hi in ((0, 0.4), (0.4, 0.55), (0.55, 1.01)):
    sel = lambda r: lo <= r["coverage"] < hi and r["fit"] >= 0.85
    ss = [s for s in states if sel(st[s][0])]
    print(f"coverage {lo}-{hi}: states {len(ss)}  toward {within('toward', sel)}  learned {within('learned', sel)}  "
          f"gain learned {np.mean([pick_gain(s, 0) for s in ss]):.4f}  +toward w=1 {np.mean([pick_gain(s, 1) for s in ss]):.4f}  "
          f"-toward w=1 {np.mean([pick_gain(s, -1) for s in ss]):.4f}")

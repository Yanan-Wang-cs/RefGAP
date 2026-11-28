# -*- coding: utf-8 -*-
"""Build the main table (Table 1) from per-clip scores.

Input: a scores directory with headswap.json / faceswap.json / tryon.json / bgswap.json, each
  {backbone: {"base": {clip: {metric: value}}, "refgap": {clip: {metric: value}}}},
and lists/units.json (clustering units for the paired bootstrap). Every cell is checked against the numbers printed in the
paper (results/paper_scores/paper_table.json).
Our per-clip scores are in results/paper_scores and reproduce the paper table; `collect_scores.py` (called by
scripts/evaluate.sh) writes the same format from your own runs to $REFGAP_OUT/scores.

    python eval/make_table.py                      # our scores (results/paper_scores)
    python eval/make_table.py --scores outputs/scores [--ci 10000]   # your scores

Cell = mean of each arm over its own clips (face-swap ID: over clips scored in both arms), as in the paper.
--ci B adds the 95% paired multi-way clustered bootstrap intervals of Table supp_main_ci.
"""
import os, json, argparse, collections
import numpy as np

COLS = [("headswap", "repl"), ("headswap", "id"), ("headswap", "kpt"), ("headswap", "lpips"),
        ("faceswap", "repl"), ("faceswap", "id"), ("faceswap", "retr"), ("faceswap", "kpt"), ("faceswap", "lpips"),
        ("tryon", "dino"), ("tryon", "lpips"), ("bgswap", "dino"), ("bgswap", "lpips")]
PCT = {"repl", "retr"}                       # shown in %
ROWS = ["joyai", "loom", "klein", "kleinb", "vace", "qwen", "omnigen2"]
NAME = {"joyai": "JoyAI", "loom": "LoomVideo", "klein": "Klein", "kleinb": "Klein-base", "vace": "VACE", "qwen": "Qwen", "omnigen2": "OmniGen2"}
PRE = {"headswap": "hs", "faceswap": "fs", "tryon": "to", "bgswap": "bg"}

ap = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, "..", "results", "paper_scores")
ap.add_argument("--scores", default=PAPER, help="directory with <task>.json (default: our scores, results/paper_scores)")
ap.add_argument("--ci", type=int, default=0, help="bootstrap replicates (0 = no intervals; the paper uses 10000)")
a = ap.parse_args()
S = {t: json.load(open(f"{a.scores}/{t}.json")) for t in ("headswap", "faceswap", "tryon", "bgswap") if os.path.exists(f"{a.scores}/{t}.json")}
UF = [f"{a.scores}/units.json", os.path.join(HERE, "..", "lists", "units.json")]
U = next((json.load(open(f)) for f in UF if os.path.exists(f)), {})
P = json.load(open(f"{PAPER}/paper_table.json"))
print(f"scores: {os.path.abspath(a.scores)}  ({', '.join(S) or 'no <task>.json found'})")

def arms(task, bk, m):
    d = S.get(task, {}).get(bk)
    if not d: return None
    b = {k: v[m] for k, v in d["base"].items() if m in v}; g = {k: v[m] for k, v in d["refgap"].items() if m in v}
    return (b, g) if b and g else None

def boot(task, keys, diff, B, seed):
    rng = np.random.default_rng(seed); fac = collections.defaultdict(list)
    for k in keys:
        for f, us in U[task][k].items(): fac[f].append(us)
    W = np.ones((B, len(keys)))
    for f, lst in fac.items():
        pool = sorted({u for us in lst for u in us}); ix = {u: i for i, u in enumerate(pool)}
        C = rng.multinomial(len(pool), np.full(len(pool), 1.0 / len(pool)), size=B).astype(np.float64)
        for j, us in enumerate(lst):
            for u in us: W[:, j] *= C[:, ix[u]]
    s = W.sum(1); ok = s > 0
    return np.percentile((W[ok] @ diff) / s[ok], [2.5, 97.5])

# Table 1 averages these two cells over all frames pooled across clips; the released per-clip scores average per clip.
POOLED = {("joyai", "tryon", "lpips"), ("loom", "tryon", "lpips")}
fmt = lambda v, m: f"{v:.0f}%" if m in PCT else f"{v:.3f}".replace("0.", ".", 1)
print(f"{'':11s}" + "".join(f"{(t[:4] + '.' + m):>14s}" for t, m in COLS))
mism = []; ci_rows = []
for bk in ROWS:
    line = f"{NAME[bk]:11s}"
    for ci, (t, m) in enumerate(COLS):
        L = arms(t, bk, m)
        if L is None: line += f"{'--':>14s}"; continue
        b, g = L; sc = 100 if m in PCT else 1; keys = sorted(set(b) & set(g))
        if (t, m) == ("faceswap", "id"): mb, mg = np.mean([b[k] for k in keys]) * sc, np.mean([g[k] for k in keys]) * sc
        else: mb, mg = np.mean(list(b.values())) * sc, np.mean(list(g.values())) * sc
        line += f"{fmt(mb, m) + '→' + fmt(mg, m):>14s}"
        ref = P.get(bk, {}).get(f"{PRE[t]}_{m}")
        if ref:
            tol = (1 if m in PCT else 0.001) - 1e-9           # within one display unit (values near a rounding tie may print either way)
            if abs(mb - ref[0]) > tol or abs(mg - ref[1]) > tol:
                note = " (paper pools frames across clips; released scores average per clip, see README)" if (bk, t, m) in POOLED else ""
                mism.append(f"{NAME[bk]} {t}.{m}: paper {ref[0]}→{ref[1]}, recomputed {mb:.4f}→{mg:.4f}{note}")
        if a.ci and U and all(k in U.get(t, {}) for k in keys):
            d = np.array([g[k] - b[k] for k in keys]) * sc; lo, hi = boot(t, keys, d, a.ci, ci)
            ci_rows.append(f"{NAME[bk]:11s} {t + '.' + m:15s} n={len(keys):4d}  Δ={d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(line)
if P:
    print(f"\nchecked against paper_table.json: {len(mism)} cell(s) differ by one display unit or more")
    for x in mism: print("  -", x)
if ci_rows:
    print("\npaired clustered bootstrap (B=%d)" % a.ci); print("\n".join(ci_rows))

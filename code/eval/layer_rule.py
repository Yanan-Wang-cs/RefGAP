# -*- coding: utf-8 -*-
"""Layer selection rule (Sec. 3, Eq. layer_rule): which layers RefGAP corrects for a given editor.

From one profiling pass of the *base* model on the 40-clip head-swap validation split
(`bash scripts/generate.sh headswap <backbone> profile`, which writes <out>/diag/<clip>.json), compute per layer l
  rho_edit(l), rho_keep(l) = reference-attention mass of edit / keep queries, averaged over steps, then over clips,
and the two statistics
  B     = max_l rho_edit(l) / (rho_keep(l) + 1e-6)       (edit-to-keep selectivity)
  b_bar = mean_l log(1 / rho_edit(l))                    (strength proxy; layer selection only)
Rule: second half of the layers if B >= 2.7 or b_bar >= 3.7, otherwise all layers.

    python eval/layer_rule.py outputs/headswap/<backbone>/profile/diag     # your profile
    python eval/layer_rule.py --paper                                      # the seven profiles of the paper

--paper reads results/paper_profiles.json (our per-layer means) and reproduces B, b_bar and the layer sets used in
scripts/env.sh (Fig. rho_seven, Table supp_calib).
"""
import os, sys, json, glob, argparse
import numpy as np

TAU_B, TAU_b, EPS_B = 2.7, 3.7, 1e-6
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, "..", "results", "paper_profiles.json")

def ok(v):   # degenerate entries (all or no mass, e.g. JoyAI server idle calls) are dropped, as in the paper
    return not (v >= 0.999 or v <= 1e-4)

def profile(diag_dir):
    """diag json dir -> (layers, rho_edit, rho_keep, n_clips)"""
    E, K = {}, {}; fs = sorted(f for f in glob.glob(f"{diag_dir}/*.json") if not os.path.basename(f).startswith("__"))
    for f in fs:
        for l, v in json.load(open(f))["layers"].items():
            e = [x for x in v["edit"] if x == x]; k = [x for x in v["rest"] if x == x]
            if e and k and ok(np.mean(e)) and ok(np.mean(k)):
                E.setdefault(int(l), []).append(np.mean(e)); K.setdefault(int(l), []).append(np.mean(k))
    ls = sorted(E)
    return ls, np.array([np.mean(E[l]) for l in ls]), np.array([np.mean(K[l]) for l in ls]), len(fs)

def rule(ls, e, k):
    B = float((e / (k + EPS_B)).max()); bb = float(np.mean(np.log(1 / e))); L = len(ls)
    half = B >= TAU_B or bb >= TAU_b
    return B, bb, (f"{L // 2}-{L - 1}" if half else "all")

ap = argparse.ArgumentParser()
ap.add_argument("diag", nargs="?", help="directory of per-clip diagnostics json (<out>/diag)")
ap.add_argument("--paper", action="store_true", help="the seven profiles of the paper (results/paper_profiles.json)")
ap.add_argument("--layers", action="store_true", help="also print the per-layer profile")
a = ap.parse_args()
if not a.paper and not a.diag: ap.error("give a diag directory or --paper")

rows = []
if a.paper:
    for bk, p in json.load(open(PAPER)).items():
        ls = sorted(int(l) for l in p["layers"]); v = np.array([p["layers"][str(l)] for l in ls])
        rows.append((bk, ls, v[:, 0], v[:, 1], p["clips"]))
else:
    ls, e, k, n = profile(a.diag)
    if not ls: sys.exit(f"no usable diagnostics in {a.diag}")
    rows.append((os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.diag)))) or a.diag, ls, e, k, n))

print(f"rule: second half if B >= {TAU_B} or b_bar >= {TAU_b}, else all layers (layer indices 0-based)")
print(f"{'backbone':10s} {'clips':>5s} {'L':>3s} {'B':>6s} {'b_bar':>6s}  layers")
for bk, ls, e, k, n in rows:
    B, bb, sel = rule(ls, e, k)
    print(f"{bk:10s} {n:5d} {len(ls):3d} {B:6.2f} {bb:6.2f}  {sel}")
    if a.layers:
        for l, x, y in zip(ls, e, k): print(f"    layer {l:3d}  rho_edit {x:.4f}  rho_keep {y:.4f}  ratio {x / (y + EPS_B):6.2f}")
if not a.paper:
    print(f"RefGAP config for this backbone: 0,{sel},head,tmode=powerlayer,gamma=0.6,rneg=0.8   (add it to refgap_cfg in scripts/env.sh)")

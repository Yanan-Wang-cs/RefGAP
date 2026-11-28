# -*- coding: utf-8 -*-
"""换头 (图像骨干): 每条视频判"模型是否执行了换头" = 输出脸更像参考 (ref) 还是更像输入 (drv)。
用法: python hs_changed.py --dirs A B ... --out out.json   (每个 dir 含 <c>.png 输出, <c>_drv.png 输入帧, <c>_ref.png 参考)
输出: 每臂 n / changed / 仍像输入, 逐条 sim_ref / sim_in"""
import os, sys, glob, json, argparse, cv2, numpy as np
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
from pathlib import Path
import eval_adaface as EA
ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
app = EA.make_detector(0, 640); model = EA.load_adaface("ir_50", Path(os.environ["REFGAP_WEIGHTS"] + "/adaface_ir50_ms1mv2.ckpt"), "cuda:0")
def feat(p):
    im = cv2.imread(p)
    if im is None: return None
    f = EA.embed(model, app, cv2.cvtColor(im, cv2.COLOR_BGR2RGB), "cuda:0")
    return None if f is None else f / np.linalg.norm(f)
res = {}
for d in a.dirs:
    per = {}; n = ch = 0
    for p in sorted(glob.glob(os.path.join(d, "*.png"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.endswith(("_drv", "_ref", "_gt", "_full", "_in", "_mask", "_src")) or stem == "grid": continue
        eo = feat(p); ei = feat(os.path.join(d, stem + "_drv.png")); er = feat(os.path.join(d, stem + "_ref.png"))
        if eo is None or ei is None or er is None: per[stem] = None; continue
        sr, si = float(eo @ er), float(eo @ ei); n += 1; c = int(sr > si); ch += c
        per[stem] = {"sim_ref": sr, "sim_in": si, "changed": c}
    res[d] = {"n": n, "changed": ch, "still_input": n - ch, "per_clip": per}
    print(f"{d.split('/')[-2]}/{d.split('/')[-1]:5s} n={n:4d} changed={ch:4d} ({100*ch/max(n,1):.1f}%) still_input={n-ch}", flush=True)
json.dump(res, open(a.out, "w"))

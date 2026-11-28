# -*- coding: utf-8 -*-
"""换头 (视频骨干 JoyAI/Loom, 输入 = data/final/test/inpaint 带原头): 每条判"是否执行了换头" = 输出脸更像参考 (ref/<c>.jpg) 还是更像输入 (inpaint/<c>.mp4 的人)。
用法: python hs_changed_video.py --dirs A B ... --out out.json [--stride 8]"""
import os, sys, glob, json, argparse, cv2, numpy as np
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
from pathlib import Path
import eval_adaface as EA
DS = os.environ["REFGAP_HSB"]
ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stride", type=int, default=8); a = ap.parse_args()
app = EA.make_detector(0, 640); model = EA.load_adaface("ir_50", Path(os.environ["REFGAP_WEIGHTS"] + "/adaface_ir50_ms1mv2.ckpt"), "cuda:0")
def femb(bgr):
    f = EA.embed(model, app, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "cuda:0"); return None if f is None else f
def vemb(p, stride):
    c = cv2.VideoCapture(p); i = 0; fs = []
    while True:
        ok, fr = c.read()
        if not ok: break
        if i % stride == 0:
            f = femb(fr)
            if f is not None: fs.append(f)
        i += 1
    c.release()
    if not fs: return None
    e = np.mean(fs, 0); return e / np.linalg.norm(e)
cache = {}
def inp_emb(stem):
    if stem not in cache: cache[stem] = vemb(f"{DS}/inpaint/{stem}.mp4", 16)
    return cache[stem]
def ref_emb(stem):
    im = cv2.imread(f"{DS}/ref/{stem}.jpg"); f = femb(im) if im is not None else None
    return None if f is None else f / np.linalg.norm(f)
res = {}
for d in a.dirs:
    per = {}; n = ch = 0
    for p in sorted(glob.glob(os.path.join(d, "*.mp4"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        eo = vemb(p, a.stride); ei = inp_emb(stem); er = ref_emb(stem)
        if eo is None or ei is None or er is None: per[stem] = None; continue
        sr, si = float(eo @ er), float(eo @ ei); n += 1; c = int(sr > si); ch += c
        per[stem] = {"sim_ref": sr, "sim_in": si, "changed": c}
    res[d] = {"n": n, "changed": ch, "still_input": n - ch, "per_clip": per}
    print(f"{d.split('/')[-2]}/{d.split('/')[-1]:5s} n={n:4d} changed={ch:4d} ({100*ch/max(n,1):.1f}%) still_input={n-ch}", flush=True)
    json.dump(res, open(a.out, "w"))

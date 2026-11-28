# -*- coding: utf-8 -*-
"""FF++ 换脸身份: 输出 vs **模型实际看到的那张 reference 图** 的 AdaFace 余弦 (换脸领域的常规口径)。
与 eval_ffpp_dump.py 的差别: 参照物从 gallery/<id>.jpg (每个身份一张, 模型没见过) 换成 ref/<pair>.jpg。
嵌入方式不变: 视频按 stride 逐帧取平均嵌入; 单帧 png 直接取。
用法: eval_ffpp_ref.py --set SET --pred-dirs A B ... --out pairs.json [--stride 4]
"""
import os, sys, glob, json, argparse, cv2, numpy as np
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
from pathlib import Path
import eval_adaface as EA
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--pred-dirs", nargs="+", required=True)
ap.add_argument("--stride", type=int, default=4); ap.add_argument("--out", required=True); a = ap.parse_args()
app = EA.make_detector(0, 640)
model = EA.load_adaface("ir_50", Path(os.environ["REFGAP_WEIGHTS"] + "/adaface_ir50_ms1mv2.ckpt"), "cuda:0")
def feat(bgr):
    f = EA.embed(model, app, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "cuda:0")
    return None if f is None else f/np.linalg.norm(f)
# 每对的 reference 图 (模型的条件输入); 嵌入缓存复用, 否则每个打分进程都要重算 1000 张
CACHE = os.environ.get("REF_CACHE", f"{a.set}/_refemb_adaface.npz")
REF = {}
if os.path.exists(CACHE):
    z = np.load(CACHE); REF = {k: z[k] for k in z.files}
    print(f"ref 嵌入 从缓存载入 {len(REF)}", flush=True)
else:
    for p in sorted(glob.glob(f"{a.set}/ref/*.jpg")):
        im = cv2.imread(p)
        if im is None: continue
        f = feat(im)
        if f is not None: REF[os.path.basename(p)[:-4]] = f
    try:
        tmp = CACHE + f".tmp{os.getpid()}"
        np.savez(tmp, **REF); os.replace(tmp, CACHE)
        print(f"ref 嵌入 {len(REF)} 已缓存 -> {CACHE}", flush=True)
    except Exception as e:
        print(f"ref 嵌入 {len(REF)} (缓存失败: {e})", flush=True)
def vemb(v):
    if v.endswith(".png"):
        im = cv2.imread(v); return None if im is None else feat(im)
    c = cv2.VideoCapture(v); i = 0; fs = []
    while True:
        ok, fr = c.read()
        if not ok: break
        if i % a.stride == 0:
            f = feat(fr)
            if f is not None: fs.append(f)
        i += 1
    c.release()
    if not fs: return None
    e = np.mean(fs, 0); return e/np.linalg.norm(e)
OUT = {}
for d in a.pred_dirs:
    arm = os.path.basename(d.rstrip("/"))
    items = sorted(glob.glob(os.path.join(d, "*.mp4"))) or [p for p in sorted(glob.glob(os.path.join(d, "*.png")))
                   if not p.endswith(("_src.png","_ref.png","_mask.png","_in.png","_drv.png","_gt.png"))]
    per = {}; sims = []; nof = 0
    for p in items:
        n = os.path.basename(p).rsplit(".",1)[0]
        if n not in REF: continue
        e = vemb(p)
        if e is None: per[n] = {"sim": None}; nof += 1; continue
        s = float(np.dot(e, REF[n])); per[n] = {"sim": s}; sims.append(s)
    OUT[arm] = {"dir": d, "n": len(sims), "noface": nof, "id_ref": float(np.mean(sims)) if sims else None, "per": per}
    print(f"{arm:26s} n={len(sims):4d} noface={nof:3d} ID-sim(ref)={OUT[arm]['id_ref']:.4f}", flush=True)
json.dump(OUT, open(a.out, "w"), indent=1)
print("写出", a.out, flush=True)

# -*- coding: utf-8 -*-
"""eval_ffpp.py 的逐对导出版: 同样的 AdaFace 平均嵌入 + gallery 最近邻, 但把每对的 sim / 最近邻 id / 命中 / 是否仍是目标本人 写到 json (给 expr(swapped) 口径用).
用法: python eval_ffpp_dump.py --set SET --pred-dirs A B ... --out pairs.json [--stride 4]"""
import os, sys, glob, json, argparse, cv2, numpy as np
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
from pathlib import Path
import eval_adaface as EA
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--pred-dirs", nargs="+", required=True); ap.add_argument("--stride", type=int, default=4); ap.add_argument("--out", required=True); a = ap.parse_args()
app = EA.make_detector(0, 640); model = EA.load_adaface("ir_50", Path(os.environ["REFGAP_WEIGHTS"] + "/adaface_ir50_ms1mv2.ckpt"), "cuda:0")
feat = lambda bgr: EA.embed(model, app, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "cuda:0")
G = {}
for p in sorted(glob.glob(f"{a.set}/gallery/*.jpg")):
    f = feat(cv2.imread(p))
    if f is not None: G[os.path.basename(p)[:-4]] = f
gids = list(G); gmat = np.stack([G[g] for g in gids]); gmat = gmat/np.linalg.norm(gmat,axis=1,keepdims=True)
print(f"gallery {len(gids)} ids", flush=True)
def vemb(v):
    if v.endswith(".png"):
        f = feat(cv2.imread(v)); return None if f is None else f/np.linalg.norm(f)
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
    e = np.mean(fs,0); return e/np.linalg.norm(e)
R = {}
for d in a.pred_dirs:
    key = os.path.basename(d.rstrip('/')); R[key] = {}; sims, hits, n, tgt, noface = [], 0, 0, 0, 0
    items = sorted(glob.glob(os.path.join(d, "*.mp4"))) or [p for p in sorted(glob.glob(os.path.join(d, "*.png"))) if not p.endswith(("_src.png", "_ref.png", "_mask.png", "_in.png"))]
    for v in items:
        stem = os.path.splitext(os.path.basename(v))[0]; tgtid, srcid = stem.split("_")[0], stem.split("_")[1]
        if srcid not in G: continue
        e = vemb(v)
        if e is None: noface += 1; R[key][stem] = {"sim": None, "nearest": None, "hit": 0, "is_target": 0}; continue
        near = gids[int(np.argmax(gmat @ e))]; s = float(np.dot(e, G[srcid]/np.linalg.norm(G[srcid])))
        n += 1; sims.append(s); hits += int(near == srcid); tgt += int(near == tgtid)
        R[key][stem] = {"sim": s, "nearest": near, "hit": int(near == srcid), "is_target": int(near == tgtid)}
    print(f"{key:16s} n={n:3d} ID-sim(src)={np.mean(sims):.4f} ID-Retrieval={100*hits/max(n,1):.1f}% nearest=target {100*tgt/max(n,1):.1f}% noface={noface}", flush=True)
json.dump(R, open(a.out, "w"))

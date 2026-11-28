# -*- coding: utf-8 -*-
"""ID Retrieval (换脸标准指标): 每个结果 clip 的平均 AdaFace 嵌入, 在 gallery(所有 ref 图身份) 里检索最近邻, 命中(同 clip 的 ref)率.
用法: python id_retrieval.py --gallery-dir data/final/test/ref --pred-dirs A B C [--frame-stride 8] [--out out.json]
gallery 用 ref 目录里全部 jpg (1080 个身份图, 同 ID 多段会互相混淆 → 同时报 person_id 级命中: 名字去掉 clip 后缀)."""
import sys, os, glob, argparse, json, re, cv2, numpy as np
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
from pathlib import Path
import eval_adaface as EA
ap = argparse.ArgumentParser(); ap.add_argument("--gallery-dir", required=True); ap.add_argument("--pred-dirs", nargs="+", required=True)
ap.add_argument("--frame-stride", type=int, default=8); ap.add_argument("--out", default=None); ap.add_argument("--cache", default=None)
a = ap.parse_args()
app = EA.make_detector(0, 640); model = EA.load_adaface("ir_50", Path(os.environ["REFGAP_WEIGHTS"] + "/adaface_ir50_ms1mv2.ckpt"), "cuda:0")
feat = lambda bgr: EA.embed(model, app, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "cuda:0")
pid = lambda n: re.sub(r"_clip_\d+(_\d+)?(__dup\d+)?$", "", n)
cache = a.cache or os.path.join(a.gallery_dir, ".adaface_gallery.npz")
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); names, G = list(z["names"]), z["G"]
else:
    names, G = [], []
    for p in sorted(glob.glob(os.path.join(a.gallery_dir, "*.jpg"))):
        f = feat(cv2.imread(p))
        if f is not None: names.append(os.path.splitext(os.path.basename(p))[0]); G.append(f)
    G = np.stack(G); np.savez(cache, names=np.array(names), G=G)
G = G / np.linalg.norm(G, axis=1, keepdims=True); gp = [pid(n) for n in names]
res = {}
for d in a.pred_dirs:
    hit_c = hit_p = n = 0; sims = []
    for v in sorted(glob.glob(os.path.join(d, "*.mp4")) + glob.glob(os.path.join(d, "*.png"))):
        stem = os.path.splitext(os.path.basename(v))[0]
        if stem.endswith(("_drv", "_ref", "_gt", "_full")) or stem == "grid": continue
        fs = []
        if v.endswith(".png"): f = feat(cv2.imread(v)); fs = [f] if f is not None else []
        else:
            c = cv2.VideoCapture(v); i = 0
            while True:
                ok, fr = c.read()
                if not ok: break
                if i % a.frame_stride == 0:
                    f = feat(fr)
                    if f is not None: fs.append(f)
                i += 1
            c.release()
        if not fs: continue
        e = np.mean(fs, 0); e /= np.linalg.norm(e); s = G @ e; j = int(np.argmax(s)); n += 1
        hit_c += int(names[j] == stem or names[j] == stem.replace("__dup1", "").replace("__dup2", "")); hit_p += int(gp[j] == pid(stem)); sims.append(float(s[j]))
    res[os.path.basename(d.rstrip("/"))] = {"n": n, "retrieval_clip": hit_c / max(n, 1), "retrieval_pid": hit_p / max(n, 1), "top1_sim": float(np.mean(sims)) if sims else None}
    print(f"{os.path.basename(d.rstrip('/')):22s} n={n:3d} ID-Retrieval(clip)={100*hit_c/max(n,1):5.1f}%  (person)={100*hit_p/max(n,1):5.1f}%  top1sim={np.mean(sims) if sims else float('nan'):.3f}", flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)

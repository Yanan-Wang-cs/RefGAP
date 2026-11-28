# -*- coding: utf-8 -*-
"""DINO-I (reference appearance, 换人口径): 结果视频头区裁剪 (gt_masks 框) 的 DINOv2 CLS 特征 vs ref 图头区特征 的余弦, 逐帧均值.
用法: python dino_ref.py --pred-dirs A B --ref-dir data/final/test/ref --mask-dir data/final/test/gt_masks [--stride 8] [--out out.json]"""
import os, sys, glob, argparse, json, cv2, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--pred-dirs", nargs="+", required=True); ap.add_argument("--ref-dir", required=True); ap.add_argument("--mask-dir", required=True)
ap.add_argument("--stride", type=int, default=8); ap.add_argument("--out", default=None); a = ap.parse_args()
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").cuda().eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
@torch.no_grad()
def emb(bgr):
    x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224)); x = torch.from_numpy(x).permute(2, 0, 1)[None].float().cuda() / 255.0
    f = model((x - mean) / std); return torch.nn.functional.normalize(f, dim=-1)[0].cpu().numpy()
def crop_box(m):
    ys, xs = np.where(m > 127)
    if len(ys) == 0: return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); h, w = y1 - y0, x1 - x0
    return max(0, y0 - h // 8), y1 + h // 8, max(0, x0 - w // 8), x1 + w // 8
def frames(p, stride):
    c = cv2.VideoCapture(p); i = 0; out = []
    while True:
        ok, f = c.read()
        if not ok: break
        if i % stride == 0: out.append((i, f))
        i += 1
    c.release(); return out
ref_cache = {}
def ref_emb(n):
    if n in ref_cache: return ref_cache[n]
    p = os.path.join(a.ref_dir, n + ".jpg"); im = cv2.imread(p)
    if im is None: return None
    ref_cache[n] = emb(im); return ref_cache[n]   # ref 图本身就是头/脸特写, 不再裁
res = {}
for d in a.pred_dirs:
    vals = []
    for v in sorted(glob.glob(os.path.join(d, "*.mp4"))):
        n = os.path.splitext(os.path.basename(v))[0]; base_n = n.replace("__dup1", "").replace("__dup2", "")
        r = ref_emb(n) if os.path.exists(os.path.join(a.ref_dir, n + ".jpg")) else ref_emb(base_n)
        if r is None: continue
        mk = frames(os.path.join(a.mask_dir, base_n + ".mp4"), a.stride); fr = frames(v, a.stride); mk = dict(mk); sims = []
        for i, f in fr:
            m = mk.get(i)
            if m is None: continue
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY); m = cv2.resize(m, (f.shape[1], f.shape[0])); b = crop_box(m)
            if b is None: continue
            y0, y1, x0, x1 = b; sims.append(float(np.dot(emb(f[y0:y1, x0:x1]), r)))
        if sims: vals.append(np.mean(sims))
    res[os.path.basename(d.rstrip("/"))] = {"n": len(vals), "dino_ref": float(np.mean(vals)) if vals else None}
    print(f"{os.path.basename(d.rstrip('/')):22s} n={len(vals):3d} DINO-I(head vs ref)={np.mean(vals) if vals else float('nan'):.4f}", flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)

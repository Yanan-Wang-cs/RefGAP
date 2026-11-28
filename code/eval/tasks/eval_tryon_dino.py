# -*- coding: utf-8 -*-
"""换装 garment-DINO: 输出服装区 (cloth mask 外接框) 与参考服装图的 DINOv2 余弦 (表里的 garment-DINO to ref).
用法: python eval_tryon_dino.py --set <vivid_vace_paired|vitonhd_paired2> --pred-dirs A B ... [--stride 8] [--out json]
  视频集: src/*.mp4 cloth_mask/*.mp4 ref/*.jpg, pred 为 mp4; 图像集: src/*.jpg mask/*.png ref/*.jpg, pred 为 png. 另报 src 自身 (GT 服装) 的上限."""
import os, glob, argparse, json, cv2, numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--pred-dirs", nargs="+", required=True); ap.add_argument("--stride", type=int, default=8); ap.add_argument("--out", default=None); a = ap.parse_args()
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").cuda().eval(); mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
@torch.no_grad()
def demb(bgr):
    x = torch.from_numpy(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224))).permute(2, 0, 1)[None].float().cuda() / 255.0
    return torch.nn.functional.normalize(dino((x - mean) / std), dim=-1)[0].cpu().numpy()
def frames(p, stride):
    if p.lower().endswith((".png", ".jpg", ".jpeg")): return {0: cv2.imread(p)}
    c = cv2.VideoCapture(p); i = 0; out = {}
    while True:
        ok, f = c.read()
        if not ok: break
        if i % stride == 0: out[i] = f
        i += 1
    return out
def bbox(m):
    ys, xs = np.where(m > 127)
    if len(ys) < 50: return None
    return max(0, ys.min() - 4), min(m.shape[0], ys.max() + 5), max(0, xs.min() - 4), min(m.shape[1], xs.max() + 5)
S = a.set; video = os.path.isdir(f"{S}/cloth_mask"); names = [l.strip().rsplit(".", 1)[0] for l in open(f"{S}/list.txt") if l.strip()]
res = {}
for tag, d in [("src", f"{S}/src")] + [(os.path.basename(os.path.normpath(p)) if p.rstrip('/').split('/')[-1] not in ('gap', 'base') else "/".join(p.rstrip('/').split('/')[-2:]), p) for p in a.pred_dirs]:
    sims = []; kept = []
    for n in names:
        ref = cv2.imread(f"{S}/ref/{n}.jpg");
        if ref is None: continue
        r = demb(ref)
        pf = glob.glob(f"{d}/{n}.mp4") + glob.glob(f"{d}/{n}.png") + glob.glob(f"{d}/{n}.jpg")
        if not pf: continue
        P = frames(pf[0], a.stride); M = frames(f"{S}/cloth_mask/{n}.mp4", a.stride) if video else {0: cv2.imread(f"{S}/mask/{n}.png")}
        per = []
        for i, f in P.items():
            m = M.get(i) if video else M[0]
            if m is None or f is None: continue
            if m.ndim == 3: m = m[:, :, 0]
            if m.shape[:2] != f.shape[:2]: m = cv2.resize(m, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
            b = bbox(m)
            if b is None: continue
            y0, y1, x0, x1 = b; per.append(float(np.dot(demb(f[y0:y1, x0:x1]), r)))
        if per: sims.append(np.mean(per)); kept.append(n)
    res[tag] = {"garment_dino": float(np.mean(sims)) if sims else float("nan"), "n": len(sims), "names": kept, "dino": [float(x) for x in sims]}
    print(f"{tag:28s} garment_dino={res[tag]['garment_dino']:.4f} (n={len(sims)})", flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)

# -*- coding: utf-8 -*-
"""任务级评测 (person / bg swap, 无 GT, 参考式):
  person: ID(AdaFace) 输出人物 vs ref; ID 输出 vs 源人物 (应下降); DINO-I 人物框 vs ref; 背景保持 = mask 外 LPIPS/L1 vs src
  bg:     DINO/CLIP 背景区 vs ref 场景图; 人物保持 = mask 内 LPIPS/L1 vs src; ID 输出人物 vs 源人物 (应保持)
用法: python eval_taskswap.py --task person|bg --set <set_root> --pred-dirs A B ... [--stride 8] [--out json]"""
import os, sys, glob, argparse, json, cv2, numpy as np, torch
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/hc")
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--set", required=True); ap.add_argument("--pred-dirs", nargs="+", required=True)
ap.add_argument("--stride", type=int, default=8); ap.add_argument("--out", default=None); a = ap.parse_args()
PER = {}
from pathlib import Path
import eval_adaface as EA, lpips
app = EA.make_detector(0, 640); fmodel = EA.load_adaface("ir_50", Path(os.environ["REFGAP_WEIGHTS"] + "/adaface_ir50_ms1mv2.ckpt"), "cuda:0")
face = lambda bgr: EA.embed(fmodel, app, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "cuda:0")
dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").cuda().eval(); mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
lp = lpips.LPIPS(net="alex").cuda().eval()
@torch.no_grad()
def demb(bgr):
    x = torch.from_numpy(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224))).permute(2, 0, 1)[None].float().cuda() / 255.0
    return torch.nn.functional.normalize(dino((x - mean) / std), dim=-1)[0].cpu().numpy()
@torch.no_grad()
def lpips_masked(x, y, m):
    t = lambda im: (torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1)
    d = lp(t(x), t(y), retPerLayer=False) if False else lp.forward(t(x), t(y))  # scalar; 用 mask 版: 把非区域像素替换为相同内容
    xm = x.copy(); ym = y.copy(); xm[~m] = 0; ym[~m] = 0; return float(lp(t(xm), t(ym)))
def frames(p, stride):
    c = cv2.VideoCapture(p); i = 0; out = {}
    while True:
        ok, f = c.read()
        if not ok: break
        if i % stride == 0: out[i] = f
        i += 1
    c.release(); return out
def bbox(m):
    ys, xs = np.where(m)
    if len(ys) == 0: return None
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
S = a.set; res = {}
for d in a.pred_dirs:
    acc = {}; _names = []
    items = sorted(glob.glob(os.path.join(d, "*.mp4"))) or [p for p in sorted(glob.glob(os.path.join(d, "*.png"))) if not p.endswith(("_src.png", "_ref.png", "_mask.png", "_in.png"))]
    for v in items:
        n = os.path.splitext(os.path.basename(v))[0]
        if v.endswith(".png"):   # 图像版 (Qwen): 单帧, 旁边有 _src/_mask
            pf = {0: cv2.imread(v)}; sf = {0: cv2.imread(f"{d}/{n}_src.png")}; mf = {0: cv2.imread(f"{d}/{n}_mask.png")}
        else:
            pf = frames(v, a.stride); sf = frames(f"{S}/src/{n}.mp4", a.stride); mf = frames(f"{S}/person_mask/{n}.mp4", a.stride)
        ref = cv2.imread(f"{S}/ref/{n}.jpg"); r_face = face(ref) if a.task == "person" else None; r_dino = demb(ref)
        per = {"id_ref": [], "id_src": [], "dino": [], "keep_lpips": [], "keep_l1": []}
        for i, f in pf.items():
            if i not in sf or i not in mf: continue
            s = sf[i]; f = cv2.resize(f, (s.shape[1], s.shape[0])); m = cv2.cvtColor(mf[i], cv2.COLOR_BGR2GRAY) > 127; b = bbox(m)
            if a.task == "person":
                if b:
                    y0, y1, x0, x1 = b; fo = face(f[y0:y1, x0:x1]); fs = face(s[y0:y1, x0:x1])
                    if fo is not None and r_face is not None: per["id_ref"].append(float(np.dot(fo, r_face)))
                    if fo is not None and fs is not None: per["id_src"].append(float(np.dot(fo, fs)))
                    per["dino"].append(float(np.dot(demb(f[y0:y1, x0:x1]), r_dino)))
                keep = ~cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
            else:
                bgm = ~m
                if bgm.mean() > 0.05:
                    fo = f.copy(); fo[m] = 128; per["dino"].append(float(np.dot(demb(fo), r_dino)))
                if b:
                    y0, y1, x0, x1 = b; fo = face(f[y0:y1, x0:x1]); fs = face(s[y0:y1, x0:x1])
                    if fo is not None and fs is not None: per["id_src"].append(float(np.dot(fo, fs)))
                keep = cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            if keep.mean() > 0.01:
                per["keep_lpips"].append(lpips_masked(f, s, keep)); per["keep_l1"].append(float(np.abs(f.astype(np.float32) - s.astype(np.float32))[keep].mean()))
        for k, vs in per.items():
            if vs: acc.setdefault(k, []).append(float(np.mean(vs)))
        _names.append(n)
    PER[os.path.basename(d.rstrip("/"))] = {"names": _names, **{k: v for k, v in acc.items()}}
    summ = {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}; res[os.path.basename(d.rstrip("/"))] = summ
    print(f"{os.path.basename(d.rstrip('/')):22s} " + "  ".join(f"{k}={m:.4f}(n={n})" for k, (m, n) in summ.items()), flush=True)
if a.out: json.dump(res, open(a.out, "w"), indent=1)
if a.out and PER: json.dump(PER, open(a.out.replace(".json","_perclip.json"), "w"), indent=1)   # 逐条数值 (算方差/配对检验用)

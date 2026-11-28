# -*- coding: utf-8 -*-
"""任务级 (face / person / bg swap) 图像版, 多后端: image1 = src 帧, image2 = ref; query mask = vace_mask(face) / person_mask(person) / 其反(bg).
与 qwen_task_swap.py 同协议 (2026-09-03: face/bg 涂黑编辑区; FF++ crop 全集用 --no_blackout).
用法: EDIT_STEER=... python edit_task_swap.py --backend qwen|omnigen2|klein|klein4b --task face|person|bg --set <set_root> --out DIR [--list L] [--steps N]"""
import os, sys, argparse, cv2, torch, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--backend", required=True); ap.add_argument("--task", required=True); ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default=None); ap.add_argument("--steps", type=int, default=None); ap.add_argument("--cfg", type=float, default=None)
ap.add_argument("--native", action="store_true", help="Qwen: 按 pipeline 原生 1M 像素网格生成再缩回 (小尺寸请求会整体放大)");
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--frame", type=int, default=None); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--reverse", action="store_true"); ap.add_argument("--list", default=None); ap.add_argument("--no_blackout", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
PROMPT = {"person": "Replace the person in the first image with the person from the second image (same identity, face, hair and clothing as the second image), keeping the same pose and position. Keep the background of the first image unchanged.",
          "bg": "Replace the background of the first image with the scene from the second image. Keep the people in the first image exactly unchanged (same faces, clothing, pose and position).",
          "face": "Replace the face of the person in the first image with the face of the person in the second image. Keep the head pose, expression, hair, clothing, background and lighting of the first image unchanged."}[a.task]
if a.task == "bg" and os.environ.get("BG_PROMPT"): PROMPT = os.environ["BG_PROMPT"]   # 换背景提示词可由环境变量覆盖 (DAVIS 主体不都是人); PROMPT 已按任务选成字符串
if a.frame is None: a.frame = 16 if a.task == "face" else 40
MASKDIR = "vace_mask" if a.task == "face" else "person_mask"
def frame(p, i):
    c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); i = min(i, max(n - 1, 0))
    c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = c.read(); c.release(); return f
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/refgap/imgedit")
import imgedit_backends as IB
BE = IB.Backend(a.backend, model=a.model, steps=a.steps, cfg=a.cfg); PROMPT = IB.prompt_for(a.backend, PROMPT)
names = [l.strip().replace(".mp4", "") for l in open(a.list or f"{a.set}/list.txt") if l.strip()]
if a.limit: names = names[:a.limit]
if a.reverse: names = names[::-1]
for n in names:
    out = os.path.join(a.out, n + ".png")
    if os.path.exists(out): continue
    s = frame(f"{a.set}/src/{n}.mp4", a.frame); m = cv2.cvtColor(frame(f"{a.set}/{MASKDIR}/{n}.mp4", a.frame), cv2.COLOR_BGR2GRAY) > 127
    s_orig = s.copy()
    if not a.no_blackout:
        s[m] = 0 if a.task != "bg" else s[m]
        if a.task == "bg": s[~m] = 0
    src = Image.fromarray(cv2.cvtColor(s, cv2.COLOR_BGR2RGB)); ref = Image.open(f"{a.set}/ref/{n}.jpg").convert("RGB")
    W, H = src.size; W2, H2 = (W // 16) * 16, (H // 16) * 16
    qm = ~m if a.task == "bg" else m
    if a.native:          # pipeline 原生尺寸 (Qwen: 1M 像素, 32 倍数), 生成后缩回请求尺寸
        import math; r = W / H; Wn = int(round(math.sqrt(1024 * 1024 * r) / 32) * 32); Hn = int(round((math.sqrt(1024 * 1024 * r) / r) / 32) * 32)
        srcn = src.resize((Wn, Hn), Image.LANCZOS); qn = cv2.resize(qm.astype(np.float32), (Wn, Hn), interpolation=cv2.INTER_AREA)
        BE.set_masks(qn, (Hn, Wn), [srcn, ref], ref_mask_path=None, name=n)
        img = BE.run([srcn, ref], PROMPT, Hn, Wn, seed=a.seed).resize((W2, H2), Image.LANCZOS)
    else:
        BE.set_masks(qm.astype(np.float32), (H2, W2), [src, ref], ref_mask_path=None, name=n)
        img = BE.run([src, ref], PROMPT, H2, W2, seed=a.seed)
        if img.size != (W2, H2): img = img.resize((W2, H2), Image.LANCZOS)
    img.save(out); Image.fromarray(cv2.cvtColor(s_orig, cv2.COLOR_BGR2RGB)).save(os.path.join(a.out, n + "_src.png")); src.save(os.path.join(a.out, n + "_in.png")); ref.save(os.path.join(a.out, n + "_ref.png")); cv2.imwrite(os.path.join(a.out, n + "_mask.png"), (m * 255).astype(np.uint8))
    BE.flush_diag()
    print("saved", out, flush=True)

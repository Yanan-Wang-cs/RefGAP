# -*- coding: utf-8 -*-
"""FLUX.2 klein 图像域换头 (盲测骨干, 原生多参考图编辑): image=[驱动帧, ref] → <out>/<clip>.png (+ _drv/_ref/_gt). 与 qwen_edit_headswap.py 同协议.
用法: python flux2_klein_headswap.py --list names.txt --out DIR [--steps 4]   (FLUX2_STEER=... 开启 GAP hook)"""
import os, sys, argparse, cv2, torch, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default=os.environ["REFGAP_MODELS"] + "/FLUX.2-klein-4B")
ap.add_argument("--mask_dir", default=None, help="替换 inpaint_head_mask 目录 (无外部 mask 消融)"); ap.add_argument("--steps", type=int, default=4); ap.add_argument("--cfg", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--prompt", default="Replace the head of the person in the first image with the head of the person in the second image. Keep the pose, expression, clothing, background and lighting of the first image unchanged.")
ap.add_argument("--prompt_json", default=None, help="可选 {name: prompt} 逐条 prompt (rebuttal 真实多人: 写明目标人位置, 11-11); 缺省用 --prompt")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
PJ = __import__("json").load(open(a.prompt_json)) if a.prompt_json else {}
D = __import__("os").environ.get("HS_DATA", os.environ["REFGAP_HSB"])   # HS_DATA: 换数据集 (rebuttal 多人 r9/mp_others); 默认不变
def mid_frame(p):
    c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, f = c.read(); c.release()
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
from diffusers import Flux2KleinPipeline
pipe = Flux2KleinPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flux2_steer; STEER = flux2_steer.install(pipe)
names = [l.strip().replace(".mp4", "") for l in open(a.list) if l.strip()]
if os.environ.get("EDIT_REVERSE") == "1": names = names[::-1]   # 第二节点倒序补跑 (skip-existing, 中间相遇)
for n in names:
    out = os.path.join(a.out, n + ".png")
    if os.path.exists(out): continue
    drv = mid_frame(f"{D}/inpaint/{n}.mp4"); ref = Image.open(f"{D}/ref/{n}.jpg").convert("RGB"); gt = mid_frame(f"{D}/gt_frames/{n}.mp4")
    if STEER:
        MD = a.mask_dir or f"{D}/inpaint_head_mask"; c = cv2.VideoCapture(f"{MD}/{n}.mp4"); nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, nf // 2); ok, hm = c.read(); c.release()
        flux2_steer.set_masks(cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) / 255.0, (drv.height, drv.width), [(drv.height, drv.width), (ref.height, ref.width)], ref_mask_path=f"{D}/ref_head_mask/{n}.png", name=n)
    g = torch.Generator("cuda").manual_seed(a.seed)
    img = pipe(image=[drv, ref], prompt=PJ.get(n, a.prompt), height=drv.height, width=drv.width, num_inference_steps=a.steps, guidance_scale=a.cfg, generator=g).images[0]
    img.save(out); drv.save(os.path.join(a.out, n + "_drv.png")); ref.save(os.path.join(a.out, n + "_ref.png")); gt.save(os.path.join(a.out, n + "_gt.png"))
    if STEER: flux2_steer.flush_diag()
    print("saved", out, img.size, flush=True)

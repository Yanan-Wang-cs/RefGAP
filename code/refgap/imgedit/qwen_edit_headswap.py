# -*- coding: utf-8 -*-
"""Qwen-Image-Edit-2509 图像域换头基线: image1 = 驱动帧 (inpaint 中间帧), image2 = ref 图 → 输出 <out>/<clip>.png; 同时存 驱动/ref/gt 便于对比.
用法: python qwen_edit_headswap.py --list names.txt --out DIR [--steps 40] [--frame mid]"""
import os, argparse, cv2, torch, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default=os.environ["REFGAP_MODELS"] + "/Qwen-Image-Edit-2509")
ap.add_argument("--steps", type=int, default=40); ap.add_argument("--cfg", type=float, default=4.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--prompt", default="Replace the head of the person in the first image with the head of the person in the second image. Keep the pose, expression, clothing, background and lighting of the first image unchanged.")
ap.add_argument("--word", default=None, help="tmap: 提示词里定位编辑区的词 (如 head), 记录图像 query 对该词 token 的注意力图"); ap.add_argument("--mask_dir", default=None, help="替换 inpaint_head_mask 目录 (无外部 mask 消融: 用注意力估计的 mask)"); ap.add_argument("--offload", action="store_true"); ap.add_argument("--native", action="store_true", help="按 pipeline 原生尺寸 (1M 像素, 32 倍数; 512²→1024²) 生成再缩回, 条件网格与输出网格一致 (09-10 探针)")
ap.add_argument("--prompt_json", default=None, help="可选 {name: prompt} 逐条 prompt (rebuttal 真实多人: 写明目标人位置); 缺省用 --prompt")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
PJ = __import__("json").load(open(a.prompt_json)) if a.prompt_json else {}
D = __import__("os").environ.get("HS_DATA", os.environ["REFGAP_HSB"])   # HS_DATA: 换数据集 (rebuttal 多人 r9/mp_others); 默认不变
def mid_frame(p):
    c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, f = c.read(); c.release()
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
from diffusers import QwenImageEditPlusPipeline
pipe = QwenImageEditPlusPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16)
if a.offload: pipe.enable_model_cpu_offload()
else: pipe.to("cuda")
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_steer; STEER = qwen_steer.install(pipe)
from imgedit_backends import vlm_ref_ablate; vlm_ref_ablate(pipe)   # rebuttal: QWEN_VLM_REF=drop|gray (默认不改)
names = [l.strip().replace(".mp4", "") for l in open(a.list) if l.strip()]
if os.environ.get("EDIT_REVERSE") == "1": names = names[::-1]   # 第二节点倒序补跑 (skip-existing, 中间相遇)
WORD_IDX = None
def word_positions(drv, ref):
    """按 pipeline 的模板+processor 重新分词, 找出 --word 的 token 在 encoder 序列中的位置 (减去模板前缀 64)."""
    tpl = pipe.prompt_template_encode; drop = pipe.prompt_template_encode_start_idx
    mi = pipe.processor(text=[tpl.format(a.prompt)], images=[drv, ref], padding=True, return_tensors="pt"); ids = mi.input_ids[0].tolist(); tok = pipe.processor.tokenizer
    cands = [tok.encode(w, add_special_tokens=False) for w in (" " + a.word, a.word, " " + a.word.capitalize())]; pos = []
    for c in cands:
        for i in range(len(ids) - len(c) + 1):
            if ids[i:i + len(c)] == c: pos += list(range(i, i + len(c)))
    pos = sorted(set(p - drop for p in pos if p >= drop)); print(f"[tmap] word={a.word!r} positions={pos} (encoder len {len(ids) - drop})", flush=True); return pos
for n in names:
    out = os.path.join(a.out, n + ".png")
    if os.path.exists(out): continue
    drv = mid_frame(f"{D}/inpaint/{n}.mp4"); ref = Image.open(f"{D}/ref/{n}.jpg").convert("RGB"); gt = mid_frame(f"{D}/gt_frames/{n}.mp4")
    W0, H0 = drv.size; drv_in = drv
    if a.native:
        import math; r = W0 / H0; Wn = int(round(math.sqrt(1024 * 1024 * r) / 32) * 32); Hn = int(round((math.sqrt(1024 * 1024 * r) / r) / 32) * 32); drv_in = drv.resize((Wn, Hn), Image.LANCZOS)
    if STEER and a.word and WORD_IDX is None: WORD_IDX = word_positions(drv, ref); qwen_steer._S["word_idx"] = WORD_IDX
    if STEER:
        MD = a.mask_dir or f"{D}/inpaint_head_mask"; c = cv2.VideoCapture(f"{MD}/{n}.mp4"); nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, nf // 2); ok, hm = c.read(); c.release()
        qwen_steer.set_masks(cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) / 255.0, (drv_in.height, drv_in.width), ref_mask_path=f"{D}/ref_head_mask/{n}.png", name=n)
    g = torch.Generator("cuda").manual_seed(a.seed)
    img = pipe(image=[drv_in, ref], prompt=PJ.get(n, a.prompt), negative_prompt=" ", num_inference_steps=a.steps, true_cfg_scale=a.cfg, generator=g, height=drv_in.height, width=drv_in.width).images[0]
    if img.size != (W0, H0): img = img.resize((W0, H0), Image.LANCZOS)
    img.save(out); drv.save(os.path.join(a.out, n + "_drv.png")); ref.save(os.path.join(a.out, n + "_ref.png")); gt.save(os.path.join(a.out, n + "_gt.png"))
    if STEER: qwen_steer.flush_diag()
    print("saved", out, img.size, flush=True)

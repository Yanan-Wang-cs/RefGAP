# -*- coding: utf-8 -*-
"""OmniGen2 图像域换头 (盲测骨干): image1 = 驱动帧 (inpaint 中间帧), image2 = ref 图 → <out>/<clip>.png (+ _drv/_ref/_gt). 与 qwen_edit_headswap.py 同协议.
用法: python omnigen2_headswap.py --list names.txt --out DIR [--steps 50]   (OMNI_STEER=... 开启 GAP hook)"""
import os, sys, argparse, cv2, torch, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default=os.environ["REFGAP_MODELS"] + "/OmniGen2")
ap.add_argument("--word", default=None, help="tmap: 提示词里定位编辑区的词 (如 head)")
ap.add_argument("--mask_dir", default=None, help="替换 inpaint_head_mask 目录 (无外部 mask 消融)"); ap.add_argument("--steps", type=int, default=50); ap.add_argument("--tcfg", type=float, default=5.0); ap.add_argument("--icfg", type=float, default=2.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--prompt", default="Edit image 1: replace the person's head with the head of the person in image 2. Keep everything else in image 1 unchanged, including the background, clothing and pose.")   # p2: 4 clip 探针里场景保持最好 (非头 L1 32 vs 36)
ap.add_argument("--order", default="drvref", choices=["drvref", "refdrv"], help="输入图顺序: drvref=[驱动帧, ref] (ref 为最后一张=K_ref); refdrv=[ref, 驱动帧] (hook 暂不支持, 仅基线探针)")
ap.add_argument("--neg", default="(((deformed))), blurry, over saturation, bad anatomy, disfigured, poorly drawn face, mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), fused fingers, messy drawing, broken legs censor, censored, censor_bar")
ap.add_argument("--prompt_json", default=None, help="可选 {name: prompt} 逐条 prompt (rebuttal 真实多人: 写明目标人位置, 11-11); 缺省用 --prompt")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
PJ = __import__("json").load(open(a.prompt_json)) if a.prompt_json else {}
D = __import__("os").environ.get("HS_DATA", os.environ["REFGAP_HSB"])   # HS_DATA: 换数据集 (rebuttal 多人 r9/mp_others); 默认不变
def mid_frame(p):
    c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, f = c.read(); c.release()
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/third_party/OmniGen2"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel
pipe = OmniGen2Pipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16, trust_remote_code=True)
pipe.transformer = OmniGen2Transformer2DModel.from_pretrained(a.model, subfolder="transformer", torch_dtype=torch.bfloat16)
pipe = pipe.to("cuda")
import omnigen2_steer; STEER = omnigen2_steer.install(pipe)
if STEER and a.word:   # 文本定位 mask: 找 --word 的 token 在 encoder 序列中的位置 (chat 模板后分词, 无前缀丢弃)
    _tok = pipe.processor.tokenizer; _ids = _tok(pipe._apply_chat_template(a.prompt), return_tensors="pt").input_ids[0].tolist()
    _pos = []
    for _c in [_tok.encode(w, add_special_tokens=False) for w in (" " + a.word, a.word, " " + a.word.capitalize())]:
        for _i in range(len(_ids) - len(_c) + 1):
            if _ids[_i:_i + len(_c)] == _c: _pos += list(range(_i, _i + len(_c)))
    omnigen2_steer._S["word_idx"] = sorted(set(_pos)); print(f"[tmap] word={a.word!r} positions={omnigen2_steer._S['word_idx']} (encoder len {len(_ids)})", flush=True)
names = [l.strip().replace(".mp4", "") for l in open(a.list) if l.strip()]
if os.environ.get("EDIT_REVERSE") == "1": names = names[::-1]   # 第二节点倒序补跑 (skip-existing, 中间相遇)
for n in names:
    out = os.path.join(a.out, n + ".png")
    if os.path.exists(out): continue
    drv = mid_frame(f"{D}/inpaint/{n}.mp4"); ref = Image.open(f"{D}/ref/{n}.jpg").convert("RGB"); gt = mid_frame(f"{D}/gt_frames/{n}.mp4")
    if STEER:
        MD = a.mask_dir or f"{D}/inpaint_head_mask"; c = cv2.VideoCapture(f"{MD}/{n}.mp4"); nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.set(cv2.CAP_PROP_POS_FRAMES, nf // 2); ok, hm = c.read(); c.release()
        omnigen2_steer.set_masks(cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) / 255.0, (drv.height, drv.width), ref_mask_path=f"{D}/ref_head_mask/{n}.png", name=n)
    g = torch.Generator("cuda").manual_seed(a.seed)
    _imgs = [drv, ref] if a.order == "drvref" else [ref, drv]
    img = pipe(prompt=PJ.get(n, a.prompt), negative_prompt=a.neg, input_images=_imgs, height=drv.height, width=drv.width, num_inference_steps=a.steps,
               text_guidance_scale=a.tcfg, image_guidance_scale=a.icfg, generator=g, output_type="pil").images[0]
    img.save(out); drv.save(os.path.join(a.out, n + "_drv.png")); ref.save(os.path.join(a.out, n + "_ref.png")); gt.save(os.path.join(a.out, n + "_gt.png"))
    if STEER: omnigen2_steer.flush_diag()
    print("saved", out, img.size, flush=True)

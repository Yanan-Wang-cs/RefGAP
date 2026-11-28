# -*- coding: utf-8 -*-
"""统一图像编辑后端 (盲测骨干共用): qwen | omnigen2 | klein. 任务脚本只管准备 [src, ref] 与 query mask, 后端负责建管线 / 装 GAP hook / 出图.
EDIT_STEER="<cfg>" 为统一的 steer 配置串 (与 qwen_steer 同语义), 由本模块映射到各后端自己的环境变量 (QWEN_STEER / OMNI_STEER / FLUX2_STEER)."""
import os, sys, torch
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
MODELS = {"qwen": os.environ["REFGAP_MODELS"] + "/Qwen-Image-Edit-2509",
          "omnigen2": os.environ["REFGAP_MODELS"] + "/OmniGen2",
          "klein": os.environ["REFGAP_MODELS"] + "/FLUX.2-klein-4B",   # 用户决定用 4B (9B 门控下载慢, 已放弃)
          "klein4b": os.environ["REFGAP_MODELS"] + "/FLUX.2-klein-4B",
          "kleinb": os.environ["REFGAP_MODELS"] + "/FLUX.2-klein-base-4B",   # 未蒸馏 klein (50 步, guidance 4.0)
          "qwen21": os.environ["REFGAP_MODELS"] + "/Qwen-Image-2.1"}   # 统一文生图/编辑, 32 层单流 DiT, 前缀 KV 缓存; 需 envs/qwen21 (diffusers 主干)
ENV = {"qwen": "QWEN_STEER", "omnigen2": "OMNI_STEER", "klein": "FLUX2_STEER", "klein4b": "FLUX2_STEER", "kleinb": "FLUX2_STEER", "qwen21": "QWEN21_STEER"}
DEFAULT_STEPS = {"qwen": 40, "omnigen2": 50, "klein": 4, "klein4b": 4, "kleinb": 50, "qwen21": 40}
OMNI_NEG = "(((deformed))), blurry, over saturation, bad anatomy, disfigured, poorly drawn face, mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), fused fingers, messy drawing, broken legs censor, censored, censor_bar"

def vlm_ref_ablate(pipe):
    """rebuttal 语义通路消融 (QWEN_VLM_REF): drop = VLM 只看 image1 (源图); gray = 其余图换成同尺寸灰图. VAE 潜变量通路不变. 适用 Qwen-Image-Edit / Qwen-Image-2.1 (encode_prompt(image=[...]))"""
    vr = os.environ.get("QWEN_VLM_REF", "")
    if vr not in ("drop", "gray"): return
    from PIL import Image as _I; _enc = pipe.encode_prompt
    def _enc_vlm(*a, image=None, **kw):
        if isinstance(image, list) and len(image) >= 2:
            image = image[:1] if vr == "drop" else [image[0]] + [_I.new("RGB", im.size, (128, 128, 128)) for im in image[1:]]
        return _enc(*a, image=image, **kw)
    pipe.encode_prompt = _enc_vlm; print(f"[vlm] VLM ref path = {vr}", flush=True)

class Backend:
    def __init__(self, name, model=None, steps=None, cfg=None):
        self.name = name; self.model = model or MODELS[name]; self.steps = steps or DEFAULT_STEPS[name]; self.cfg = cfg
        os.environ[ENV[name]] = os.environ.get("EDIT_STEER", os.environ.get(ENV[name], ""))
        if name == "qwen":
            from diffusers import QwenImageEditPlusPipeline; import qwen_steer as st
            self.pipe = QwenImageEditPlusPipeline.from_pretrained(self.model, torch_dtype=torch.bfloat16).to("cuda")
            vlm_ref_ablate(self.pipe)
        elif name == "omnigen2":
            sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/third_party/OmniGen2")
            from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
            from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel
            import omnigen2_steer as st
            self.pipe = OmniGen2Pipeline.from_pretrained(self.model, torch_dtype=torch.bfloat16, trust_remote_code=True)
            self.pipe.transformer = OmniGen2Transformer2DModel.from_pretrained(self.model, subfolder="transformer", torch_dtype=torch.bfloat16)
            self.pipe = self.pipe.to("cuda")
        elif name in ("klein", "klein4b", "kleinb"):
            from diffusers import Flux2KleinPipeline; import flux2_steer as st
            self.pipe = Flux2KleinPipeline.from_pretrained(self.model, torch_dtype=torch.bfloat16).to("cuda")
        elif name == "qwen21":
            from diffusers import QwenImage21Pipeline; import qwen21_steer as st
            self.pipe = QwenImage21Pipeline.from_pretrained(self.model, torch_dtype=torch.bfloat16).to("cuda"); vlm_ref_ablate(self.pipe)
        else: raise ValueError(name)
        self.st = st; self.steer = st.install(self.pipe)
        print(f"[backend] {name} model={self.model} steps={self.steps} steer={self.steer}", flush=True)

    def set_masks(self, qmask, out_hw, cond_imgs, ref_mask_path=None, name=None):
        """qmask: (H,W) float 编辑区; out_hw: 输出尺寸 (16 的倍数); cond_imgs: [src, ref] PIL (ref 最后)."""
        if not self.steer: return
        if self.name in ("klein", "klein4b", "kleinb"):
            hws = [((im.height // 16) * 16, (im.width // 16) * 16) for im in cond_imgs]
            self.st.set_masks(qmask, out_hw, hws, ref_mask_path=ref_mask_path, name=name)
        else:
            self.st.set_masks(qmask, out_hw, ref_mask_path=ref_mask_path, name=name)
            if hasattr(self.st, "set_src_image"): self.st.set_src_image(cond_imgs[0])

    def run(self, images, prompt, H, W, seed=0):
        g = torch.Generator("cuda").manual_seed(seed); p = self.pipe
        if self.name == "qwen":
            return p(image=images, prompt=prompt, negative_prompt=" ", num_inference_steps=self.steps, true_cfg_scale=self.cfg or 4.0, generator=g, height=H, width=W).images[0]
        if self.name == "qwen21":   # 模型卡: 默认不做 CFG (true_cfg_scale=1)
            return p(image=images, prompt=prompt, num_inference_steps=self.steps, generator=g, height=H, width=W).images[0]
        if self.name == "omnigen2":
            return p(prompt=prompt, negative_prompt=OMNI_NEG, input_images=images, height=H, width=W, num_inference_steps=self.steps, text_guidance_scale=self.cfg or 5.0, image_guidance_scale=2.0, generator=g, output_type="pil").images[0]
        return p(image=images, prompt=prompt, height=H, width=W, num_inference_steps=self.steps, guidance_scale=self.cfg or (4.0 if self.name == "kleinb" else 1.0), generator=g).images[0]

    def flush_diag(self):
        if self.steer: self.st.flush_diag()

def prompt_for(backend, task_prompt):
    """OmniGen2 对 'first/second image' 的解析弱, 改用 'image 1 / image 2' 措辞 (val38 探针: 场景保持最好)."""
    if backend == "omnigen2":
        return task_prompt.replace("the first image", "image 1").replace("the second image", "image 2").replace("first image", "image 1").replace("second image", "image 2")
    return task_prompt

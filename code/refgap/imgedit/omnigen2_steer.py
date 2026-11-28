# -*- coding: utf-8 -*-
"""Reference-Attention Steering hook for OmniGen2 (omnigen2.OmniGen2Transformer2DModel, Lumina2 式联合自注意力).
联合序列 = [text (enc_len), ref_img_1(驱动帧) tokens, ..., ref_img_K(身份 ref) tokens, noisy tokens]; K_ref = 最后一张输入图的 token.
OMNI_STEER="b,layers,mode[,tau=..,tmode=query|head|layer|power|powerlayer,gamma=..,kmask=1,diag=DIR,autothr=..]" (与 qwen_steer / vace_steer 同语义)
调用方: install(pipe); 每张图前 set_masks(head_mask(H,W) float, out_hw, ref_mask_png, name); 出图后 flush_diag()."""
import os, json, math, torch, numpy as np
from flash_attn import flash_attn_func
from omnigen2.models.embeddings import apply_rotary_emb

_S = {"cfg": None, "kv": {}, "layout": None, "qmask": None, "khead": None, "diag": None, "name": None, "ref_mask_path": None}

def parse_cfg(txt):
    parts = [p.strip() for p in txt.split(",")]; pos = [p for p in parts if "=" not in p]; kv = dict(p.split("=", 1) for p in parts if "=" in p)
    b, layers, mode = (pos + ["all", "head"])[:3]; b = float(b)
    if layers in ("all", "auto", "half"): ls = set(range(200))   # half: install() 时按块数改成后半层
    elif "-" in layers: a_, b_ = layers.split("-"); ls = set(range(int(a_), int(b_) + 1))
    else: ls = set(int(x) for x in layers.split(";") if x)
    _S["kv"] = {"tau": float(kv["tau"]) if "tau" in kv else None, "taumin": float(kv.get("taumin", 0.0)), "bmax": float(kv.get("bmax", 8.0)),
                "tmap": int(kv.get("tmap", 0)),
                # 单遍自定位: 前 selfmask 步不加偏置, 只累积定位图 (selfsrc=text 用提示词 token 注意力, =attn 用 ρ),
                # 第 selfmask 步按 selfq 分位阈值化+膨胀成编辑区, 之后照常加偏置. 全程不读外部 mask.
                "selfmask": int(kv["selfmask"]) if "selfmask" in kv else None, "selfq": float(kv.get("selfq", 0.70)), "selfsrc": kv.get("selfsrc", "text"), "kmask": int(kv.get("kmask", 0)), "qmap": int(kv.get("qmap", 0)), "diag": kv.get("diag"), "tmode": kv.get("tmode", "query"), "auto": layers == "auto",
                "autothr": float(kv.get("autothr", 1.5)), "gamma": float(kv.get("gamma", 0.4)), "oscale": float(kv.get("oscale", 1.0)), "inscale": float(kv.get("inscale", 1.0)), "rneg": float(kv.get("rneg", 0.0)), "cfix": float(kv["cfix"]) if "cfix" in kv else None, "tskip": int(kv.get("tskip", 0)), "tend": int(kv["tend"]) if "tend" in kv else None,
                "tsig": float(kv["tsig"]) if "tsig" in kv else None,
                "tstart": float(kv["tstart"]) if "tstart" in kv else None}   # tstart: 只在 sigma<=tstart 的步加偏置 (跳过高噪早期步)   # tskip: 前 k 个去噪步不加偏置 (布局阶段)
    _S["kv"]["bdir"] = kv.get("bdir")
    _S["kv"].update({"saas": int(kv.get("saas", 0)), "saasxi": float(kv.get("saasxi", 1.0)), "saasprev": int(kv.get("saasprev", 0))})
    _S["kv"].update({"kd": float(kv.get("kd", 1.0)), "vd": float(kv.get("vd", 1.0)), "dip": float(kv.get("dip", 1.0))})   # rebuttal 11-14: GRAG/DCAG K/V 缩放, Diptych 权重 ×λ (默认 1.0 = 不改)   # SaaS (ICCV25) 搬到参考图, 同 flux2_steer/qwen_steer; 步窗用 tend
    _S["kv"]["kvedit"] = int(kv.get("kvedit", 0))   # kvedit=1: KV-Edit 保持侧 (rebuttal 11-09, 同 qwen_steer/flux2_steer): 背景噪声 token 固定为前向加噪的源图 (驱动帧 latent), 编辑前向背景 K/V 换源图前向的缓存, scheduler 每步复位背景 latent
    if kv.get("bdir"):
        _bd = torch.load(kv["bdir"], map_location="cpu"); _bd = _bd["dir"] if isinstance(_bd, dict) else _bd
        _S["bdir_t"] = _bd.float(); print(f"[omni_steer] bdir {kv['bdir']} shape {tuple(_bd.shape)} mean|dir| {float(_bd.float().abs().mean()):.3f}", flush=True)
    else: _S["bdir_t"] = None
    return (b, ls, mode.strip())

def _tau_bias(logit_rho, qm, kv):
    t = kv["tau"]; lo_, hi_ = kv["taumin"], kv["bmax"]; mode = kv.get("tmode", "query")
    if mode in ("power", "powerlayer"):
        g = kv.get("gamma", 0.4)
        if mode == "power": b = g * torch.nn.functional.softplus(-logit_rho)
        else:
            rho_m = torch.sigmoid(logit_rho[..., qm]).mean(); b = torch.full_like(logit_rho, float(g * torch.log(1.0 / rho_m.clamp(min=1e-6))))
        return b.clamp(min=lo_, max=hi_) * qm[None, None, :].float()
    if mode == "query":
        target = float(math.log(t / (1 - t))); return (target - logit_rho).clamp(min=lo_, max=hi_) * qm[None, None, :].float()
    lr = logit_rho[..., qm]; red = (1, 2) if mode == "layer" else (2,)
    shape = [logit_rho.shape[0], 1, 1] if mode == "layer" else [logit_rho.shape[0], logit_rho.shape[1], 1]
    lo = torch.full(shape, lo_, device=logit_rho.device); hi = torch.full(shape, hi_, device=logit_rho.device)
    for _ in range(20):
        mid = (lo + hi) / 2; m = torch.sigmoid(lr + mid).mean(dim=red, keepdim=True); lo = torch.where(m < t, mid, lo); hi = torch.where(m < t, hi, mid)
    return ((lo + hi) / 2) * torch.ones_like(logit_rho) * qm[None, None, :].float()

def _saas_la(m_in, m_ref, kv):
    """SaaS: ln(ξ·α), α = 编辑区 query 对输入图 (驱动帧) 的注意力质量 / 对参考图的质量; saasprev=1 = 官方口径 (此前各步各层累计, 第 0 步不加)。同 flux2_steer.py。"""
    if kv.get("saasprev"):
        st = _S.get("step_idx", 0)
        if _S.get("saas_cs") != st: _S["saas_cs"] = st; _S["saas_prev"] = (_S.get("saas_cin", 0.0), _S.get("saas_cref", 0.0))
        _S["saas_cin"] = _S.get("saas_cin", 0.0) + float(m_in); _S["saas_cref"] = _S.get("saas_cref", 0.0) + float(m_ref); pv = _S["saas_prev"]
        return math.log(pv[0] / pv[1]) + math.log(kv["saasxi"]) if pv[1] > 0 else 0.0
    return float(torch.log(m_in / m_ref.clamp(min=1e-12))) + math.log(kv["saasxi"])

def set_src_image(img):
    """KV-Edit 源图 (PIL, 输出尺寸); 仅在驱动帧 latent 与噪声尺寸不一致时用于重编码。"""
    _S["kv_img"] = img

def set_masks(head_mask, out_hw, ref_mask_path=None, name=None):
    """head_mask: 驱动帧头 mask (H,W) float/bool numpy → noisy token 网格 (out_h/16, out_w/16) (VAE 8 × patch 2)."""
    import cv2
    _S["name"] = name; Hp, Wp = out_hw[0] // 16, out_hw[1] // 16; _S["steps"] = []; _S["step_idx"] = 0; _S["saas_cs"] = None; _S["saas_cin"] = 0.0; _S["saas_cref"] = 0.0
    _S["kv_eps"] = None; _S["kv_src"] = None; _S["kv_mode"] = None; _S["kv_off"] = False
    g = cv2.resize(head_mask.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_AREA); g = (g > 0.05).astype(np.float32); g = cv2.dilate(g, np.ones((3, 3), np.float32))
    q = torch.from_numpy(g.reshape(-1) > 0.5)
    if _S["cfg"] is not None and _S["cfg"][2] == "all": q = torch.ones_like(q)
    _S["qmask"] = q; _S["ref_mask_path"] = ref_mask_path; _S["khead"] = None; _S["diag"] = {} if _S["kv"].get("diag") else None; _S["grid"] = (Hp, Wp); _S["qmap"] = {}
    if _S["kv"].get("selfmask") is not None:
        _S["qmask"] = torch.ones_like(_S["qmask"]); _S["selfacc"] = {}; _S["selfdone"] = False; _S["tmap"] = {}
    print(f"[omni_steer] cfg={_S['cfg']} kv={_S['kv']} query_tokens={int(q.sum())}/{q.numel()} grid=({Hp},{Wp})", flush=True)

def _ref_khead(rh, rw):
    if _S["khead"] is not None and _S["khead"].numel() == rh * rw: return _S["khead"]
    p = _S.get("ref_mask_path")
    if not (_S["kv"].get("kmask") and p and os.path.exists(p)): return None
    import cv2; from PIL import Image
    rm = np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255.0
    g = cv2.resize(rm, (rw, rh), interpolation=cv2.INTER_AREA); g = (g > 0.05).astype(np.float32); g = cv2.dilate(g, np.ones((3, 3), np.float32))
    _S["khead"] = torch.from_numpy(g.reshape(-1) > 0.5); print(f"[omni_steer] kmask: ref head tokens {int(_S['khead'].sum())}/{rh*rw}", flush=True)
    return _S["khead"]

def flush_diag():
    d = _S.get("diag"); dd = _S["kv"].get("diag") if _S["kv"] else None
    if not d or not dd or not _S["name"]: return
    os.makedirs(dd, exist_ok=True)
    lay = _S["layout"]
    json.dump({"name": _S["name"], "cfg": str(_S["cfg"]), "kv": _S["kv"], "layout": {k: v for k, v in (lay or {}).items()}, "n_query": int(_S["qmask"].sum()),
               "layers": {str(k): v for k, v in sorted(d.items())}}, open(os.path.join(dd, _S["name"] + ".json"), "w")); _S["diag"] = {}
    if _S.get("qmap"):
        np.savez(os.path.join(dd, _S["name"] + "_qmap.npz"), grid=np.array(_S["grid"]), **{f"L{k}": v[0] / max(v[1], 1) for k, v in _S["qmap"].items()}); _S["qmap"] = {}
    if _S.get("tmap"):
        np.savez(os.path.join(dd, _S["name"] + "_tmap.npz"), grid=np.array(_S["grid"]), **{f"L{k}": v[0] / max(v[1], 1) for k, v in _S["tmap"].items()}); _S["tmap"] = {}

class _Wrap:
    def __init__(self, orig, idx): self.orig, self.idx = orig, idx
    def __call__(self, attn, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None, base_sequence_length=None):
        cfg = _S["cfg"]; kv = _S["kv"]; lay = _S["layout"]
        in_layer = cfg is not None and self.idx in cfg[1]
        want_bias = in_layer and (cfg[0] != 0.0 or kv["tau"] is not None or kv.get("tmode") in ("power", "powerlayer") or kv.get("oscale", 1.0) != 1.0 or kv.get("inscale", 1.0) != 1.0 or kv.get("rneg", 0.0) > 0 or kv.get("cfix") is not None or bool(kv.get("saas")) or kv.get("kd", 1.0) != 1.0 or kv.get("vd", 1.0) != 1.0 or kv.get("dip", 1.0) != 1.0)
        if want_bias and kv.get("tskip", 0) > 0 and _S.get("step_idx", 0) < kv["tskip"]: want_bias = False   # 前 k 步不推
        if want_bias and kv.get("tend") is not None and _S.get("step_idx", 0) >= kv["tend"]: want_bias = False   # 后期步释放(按步序号)
        if want_bias and kv.get("tsig") is not None and _S.get("sigma") is not None and _S["sigma"] < kv["tsig"]: want_bias = False   # 后期步释放(按 sigma, 跨骨干同一把尺子)
        if want_bias and kv.get("tstart") is not None and _S.get("sigma") is not None and _S["sigma"] > kv["tstart"]: want_bias = False   # 高噪步不推
        if _S.get("probe_gate") is not None: want_bias = in_layer                                 # probe-gate 探针模式 (必须在 ok 判定前)
        want_diag = _S["diag"] is not None
        sm = kv.get("selfmask"); want_self = sm is not None and not _S.get("selfdone")
        if want_self: want_bias = False
        kvm = _S.get("kv_mode")
        ok = (cfg is not None and lay is not None and _S["qmask"] is not None and hidden_states.shape[0] == 1 and base_sequence_length is None
              and ((lay["nref"] >= 2 and (want_bias or want_diag or want_self)) or kvm is not None))
        if not ok:
            return self.orig(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb, base_sequence_length)
        B, S, _ = hidden_states.shape
        q = attn.to_q(hidden_states); k = attn.to_k(encoder_hidden_states); v = attn.to_v(encoder_hidden_states)
        hd = q.shape[-1] // attn.heads; kvh = k.shape[-1] // hd
        q = q.view(B, -1, attn.heads, hd); k = k.view(B, -1, kvh, hd); v = v.view(B, -1, kvh, hd)
        if attn.norm_q is not None: q = attn.norm_q(q)
        if attn.norm_k is not None: k = attn.norm_k(k)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, use_real=False); k = apply_rotary_emb(k, image_rotary_emb, use_real=False)
        dt = hidden_states.dtype
        L = lay["seq_len"]; Q = q[:, :L].to(torch.bfloat16); K = k[:, :L].to(torch.bfloat16); V = v[:, :L].to(torch.bfloat16)
        r0, r1, n0, N = lay["ref_start"], lay["ref_end"], lay["noisy_start"], lay["noisy_len"]
        if not _S.get("OMNI_LAYOUT_PRINTED"):
            _S["OMNI_LAYOUT_PRINTED"]=1; print(f"[omni_steer] layout: total_keys={L} txt={lay['txt_len']} noisy={N} ref={r1-r0} uniform={(r1-r0)/max(L,1):.4f}", flush=True)
        if _S["qmask"].numel() != N:
            return self.orig(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb, base_sequence_length)
        dev = Q.device
        if kvm is not None:   # KV-Edit: rec = 源图前向, 缓存背景噪声 token 的 K/V; rep = 编辑前向, 背景位置 K/V 换缓存 (每次 transformer 调用各自 rec→rep, CFG 三路互不串)
            pos = (torch.nonzero(~_S["qmask"]).flatten() + n0).to(dev)
            if kvm == "rec": _S["kv_cache"][self.idx] = (K[:, pos].clone(), V[:, pos].clone())
            else: ck, cv = _S["kv_cache"][self.idx]; K = K.clone(); V = V.clone(); K[:, pos] = ck; V[:, pos] = cv
            if kvm == "rec" or lay["nref"] < 2 or not (want_bias or want_diag or want_self):   # 源图前向 / 无条件路 / 只开 KV-Edit: 普通注意力
                o = flash_attn_func(Q, K, V, softmax_scale=attn.scale).to(dt)
                if S > L: o = torch.cat([o, o.new_zeros(B, S - L, o.shape[2], o.shape[3])], 1)
                o = attn.to_out[0](o.flatten(-2)); return attn.to_out[1](o) if len(attn.to_out) > 1 else o
        kh = _ref_khead(*lay["ref_hw"]) if kv.get("kmask") else None
        if kh is not None and kh.numel() == r1 - r0:
            kh = kh.to(dev); k_ref, v_ref = K[:, r0:r1][:, kh], V[:, r0:r1][:, kh]
            k_rest = torch.cat([K[:, :r0], K[:, r0:r1][:, ~kh], K[:, r1:]], 1); v_rest = torch.cat([V[:, :r0], V[:, r0:r1][:, ~kh], V[:, r1:]], 1)
        else:
            k_ref, v_ref = K[:, r0:r1], V[:, r0:r1]; k_rest = torch.cat([K[:, :r0], K[:, r1:]], 1); v_rest = torch.cat([V[:, :r0], V[:, r1:]], 1)
        if kv.get("inscale", 1.0) != 1.0: k_ref = k_ref * kv["inscale"]; v_ref = v_ref * kv["inscale"]
        if kv.get("kd", 1.0) != 1.0 or kv.get("vd", 1.0) != 1.0:   # GRAG/DCAG 式外部基线 (rebuttal 11-14, 同 flux2_steer): 参考 token 的 K/V 绕其均值缩放偏差 x' = mean + d*(x-mean), 作用于全部 query
            _m = k_ref.float().mean(1, keepdim=True); k_ref = (_m + kv["kd"] * (k_ref.float() - _m)).to(k_ref.dtype)
            _m = v_ref.float().mean(1, keepdim=True); v_ref = (_m + kv["vd"] * (v_ref.float() - _m)).to(v_ref.dtype)
        o1, lse1, _ = flash_attn_func(Q, k_rest, v_rest, softmax_scale=attn.scale, return_attn_probs=True)
        o2, lse2, _ = flash_attn_func(Q, k_ref, v_ref, softmax_scale=attn.scale, return_attn_probs=True)
        lse1 = lse1.float(); lse2 = lse2.float()
        qm = torch.zeros(L, dtype=torch.bool, device=dev); qm[n0:n0 + N] = _S["qmask"].to(dev)
        logit_rho = lse2 - lse1
        if want_diag:
            rho = torch.sigmoid(logit_rho[0]); rest_m = torch.zeros(L, dtype=torch.bool, device=dev); rest_m[n0:n0 + N] = True; rest_m &= ~qm
            ent = _S["diag"].setdefault(self.idx, {"edit": [], "rest": [], "edit_heads": [], "bias": []})
            ent["edit"].append(float(rho[:, qm].mean())); ent["rest"].append(float(rho[:, rest_m].mean()) if rest_m.any() else float("nan")); ent["edit_heads"].append([round(float(x), 4) for x in rho[:, qm].mean(1)])
        if want_self:
            if kv.get("selfsrc") == "attn":
                _v = torch.sigmoid(logit_rho[0])[:, n0:n0 + N].mean(0).float().cpu().numpy()
            else:
                _wi = torch.as_tensor([int(i) for i in (_S.get("word_idx") or []) if i < lay["txt_len"]], device=dev)
                if _wi.numel() == 0: _v = None
                else:
                    _lt = torch.logaddexp(lse1, lse2)[0]; _kw = K[0, _wi]
                    _rp = Q.shape[2] // _kw.shape[1]
                    if _rp > 1: _kw = _kw.repeat_interleave(_rp, dim=1)
                    _sw = torch.einsum("nhd,whd->hnw", Q[0, n0:n0 + N].float(), _kw.float()) * attn.scale
                    _v = torch.exp(_sw - _lt[:, n0:n0 + N, None]).sum(-1).mean(0).float().cpu().numpy()
            if _v is not None:
                _a = _S.setdefault("selfacc", {}).setdefault(self.idx, [np.zeros_like(_v), 0]); _a[0] += _v; _a[1] += 1
            if _S.get("step_idx", 0) >= sm and _S.get("selfacc"):
                import cv2
                _g = np.mean([a[0] / max(a[1], 1) for a in _S["selfacc"].values()], 0).reshape(_S["grid"])
                _mk = cv2.dilate((_g >= np.quantile(_g, kv["selfq"])).astype(np.uint8), np.ones((3, 3), np.uint8))
                _S["qmask"] = torch.from_numpy(_mk.reshape(-1) > 0); _S["selfdone"] = True
                qm = torch.zeros(L, dtype=torch.bool, device=dev); qm[n0:n0 + N] = _S["qmask"].to(dev)
                print(f"[omni_steer] selfmask({kv.get('selfsrc')}) built at step {_S.get('step_idx')} from {len(_S['selfacc'])} layers, edit frac {_mk.mean():.3f}", flush=True)
        if kv.get("tmap") and _S.get("word_idx"):   # 图像 query 对提示词里定位词 (如 head) 的注意力质量图: 模型"知道改哪里"的信号
            wi = torch.as_tensor([int(i) for i in _S["word_idx"] if i < lay["txt_len"]], device=dev)
            if wi.numel():
                lse_tot = torch.logaddexp(lse1, lse2)[0]                      # [H, L]
                kw = K[0, wi]                                                  # [W, kvh, hd]
                rep = Q.shape[2] // kw.shape[1]
                if rep > 1: kw = kw.repeat_interleave(rep, dim=1)
                sw = torch.einsum("nhd,whd->hnw", Q[0, n0:n0 + N].float(), kw.float()) * attn.scale
                tv = torch.exp(sw - lse_tot[:, n0:n0 + N, None]).sum(-1).mean(0).float().cpu().numpy()
                _acc = _S.setdefault("tmap", {}).setdefault(self.idx, [np.zeros_like(tv), 0]); _acc[0] += tv; _acc[1] += 1
        if kv.get("qmap"):   # 逐 query ρ 图 (对 head 平均) 累加 → flush 存 npz (无外部 mask 消融)
            _v = rho[:, n0:n0 + N].mean(0).float().cpu().numpy(); _acc = _S.setdefault("qmap", {}).setdefault(self.idx, [np.zeros_like(_v), 0]); _acc[0] += _v; _acc[1] += 1
        if want_bias and kv.get("auto"):
            rho_ = torch.sigmoid(logit_rho[0]); rm_ = torch.zeros(L, dtype=torch.bool, device=dev); rm_[n0:n0 + N] = True; rm_ &= ~qm
            ratio = float(rho_[:, qm].mean() / (rho_[:, rm_].mean() + 1e-6)) if rm_.any() else 0.0; want_bias = ratio > kv["autothr"]
            if want_diag: _S["diag"][self.idx].setdefault("auto_on", []).append(int(want_bias))
        if _S.get("probe_gate") is not None: want_bias = in_layer                                 # probe-gate 探针模式
        if want_bias:
            if kv.get("saas") and _S.get("probe_gate") is None:   # SaaS: 输入图 = 第一张输入图 (驱动帧) 的 token [txt_len, txt_len + ref_lens[0])
                d0 = lay["txt_len"]; d1 = d0 + lay["ref_lens"][0]
                _, lse_in, _ = flash_attn_func(Q, K[:, d0:d1], V[:, d0:d1], softmax_scale=attn.scale, return_attn_probs=True)
                tot = torch.logaddexp(lse1, lse2); m_in = torch.exp(lse_in.float() - tot)[..., qm].sum(); m_ref = torch.exp(lse2 - tot)[..., qm].sum()
                bias = qm[None, None, :].float() * _saas_la(m_in, m_ref, kv)
            elif _S.get("probe_gate") is not None: bias = _S["probe_gate"][self.idx].to(logit_rho.dtype)[None, :, None] * qm[None, None, :].to(logit_rho.dtype)
            else: bias = _tau_bias(logit_rho, qm, kv) if (kv["tau"] is not None or kv.get("tmode") in ("power", "powerlayer")) else qm[None, None, :].float() * cfg[0]
            if _S.get("bdir_t") is not None and _S.get("probe_gate") is None:                       # 规则 b: 逐头方向 × 该层 GAP 幅度
                bias = bias * _S["bdir_t"][self.idx].to(bias.device, bias.dtype)[None, :, None]
            if kv.get("cfix") is not None and _S.get("probe_gate") is None:                   # 两侧都固定 (rebuttal): 非编辑区 query 常数 −cfix
                rest_q = torch.zeros(L, dtype=torch.bool, device=dev); rest_q[n0:n0 + N] = True; rest_q &= ~qm
                bias = bias - rest_q[None, None, :].float() * kv["cfix"]
            elif kv.get("rneg", 0.0) > 0 and _S.get("probe_gate") is None:                      # 对偶 GAP: 非编辑区 query 按自身赤字反向偏置
                rest_q = torch.zeros(L, dtype=torch.bool, device=dev); rest_q[n0:n0 + N] = True; rest_q &= ~qm
                if rest_q.any():
                    rho_r = torch.sigmoid(logit_rho[..., rest_q]).mean()
                    bias = bias - rest_q[None, None, :].float() * float(kv["rneg"] * torch.log(1.0 / rho_r.clamp(min=1e-6)))
            if want_diag: _S["diag"][self.idx]["bias"].append(float(bias[0][:, qm].mean()))
            lse2b = lse2 + bias
        else: lse2b = lse2
        lse = torch.logaddexp(lse1, lse2b); w1 = torch.exp(lse1 - lse).permute(0, 2, 1)[..., None]; w2 = torch.exp(lse2b - lse).permute(0, 2, 1)[..., None]
        if kv.get("dip", 1.0) != 1.0: w2 = w2.clone(); w2[:, n0:n0 + N] *= kv["dip"]   # Diptych 官方规则 (rebuttal 11-14, 同 flux2_steer): 输出图 query 对参考的 softmax 后权重 ×λ, 不重归一化
        o = (w1 * o1.float() + kv.get("oscale", 1.0) * w2 * o2.float()).to(dt)
        if S > L: o = torch.cat([o, o.new_zeros(B, S - L, o.shape[2], o.shape[3])], 1)
        o = o.flatten(-2)
        o = attn.to_out[0](o); o = attn.to_out[1](o) if len(attn.to_out) > 1 else o
        return o

def _kv_bg(H, W, dev):
    """头 mask 外 (token 网格 H/2×W/2) → latent 像素网格 (1,1,H,W) bool。"""
    return (~_S["qmask"]).view(H // 2, W // 2).repeat_interleave(2, 0).repeat_interleave(2, 1)[None, None].to(dev)

def _kv_forward(orig_fwd, a, kw):
    """KV-Edit (同 qwen_steer._kv_forward): 一次 transformer 调用 = 源图前向 (缓存背景 K/V) + 编辑前向 (背景 K/V 用缓存)。
    OmniGen2 latent 为空间张量 (1,C,H,W); 时间 t∈[0,1) 是干净度 (t=0 纯噪声), x_t = t·x_src + (1−t)·ε; 源图 = 第一张输入图 (驱动帧) 的 VAE latent。"""
    hs = a[0] if a else kw.get("hidden_states")
    if not torch.is_tensor(hs) or hs.ndim != 4 or hs.shape[0] != 1 or _S.get("kv_off"): return orig_fwd(*a, **kw)
    H, W = hs.shape[-2:]
    if _S.get("kv_src") is None:
        ref = kw.get("ref_image_hidden_states"); src = ref[0][0] if ref and ref[0] else None
        if src is not None and tuple(src.shape[-2:]) != (H, W) and _S.get("kv_img") is not None and _S.get("pipe") is not None and _S["qmask"].numel() == (H // 2) * (W // 2):
            # 11-16: 管线把输入图按 max_input_image_side_length=1024 缩小 (物体替换 1248×832 输出 → 驱动帧 latent 84×128 ≠ 噪声 104×156); 只为 KV-Edit 的源 latent 把同一张源图按输出尺寸重新 VAE 编码, 条件输入不变
            pp = _S["pipe"]; x = pp.image_processor.preprocess(_S["kv_img"].resize((W * 8, H * 8)), height=H * 8, width=W * 8, max_pixels=H * W * 64, max_side_length=max(H, W) * 8)
            with torch.no_grad(): src = pp.encode_vae(x.to(device=hs.device)).squeeze(0)
            print(f"[omni_steer] kvedit: 源图按输出尺寸重编码 latent {tuple(src.shape)}", flush=True)
        if src is None or tuple(src.shape[-2:]) != (H, W) or _S["qmask"].numel() != (H // 2) * (W // 2):
            _S["kv_off"] = True; print(f"[omni_steer] kvedit OFF: 驱动帧 latent {None if src is None else tuple(src.shape)} vs 噪声 {tuple(hs.shape)} / qmask {_S['qmask'].numel()}", flush=True)
            return orig_fwd(*a, **kw)
        _S["kv_eps"] = hs.detach().float().clone(); _S["kv_src"] = src[None].detach().float().clone()   # 首次调用 (t=0): 当前 latent 即初始噪声 ε
        print(f"[omni_steer] kvedit: eps/src captured at t={_S['kv_t']:.4f}, bg tokens {int((~_S['qmask']).sum())}/{_S['qmask'].numel()}", flush=True)
    t = _S["kv_t"]; z = (t * _S["kv_src"] + (1 - t) * _S["kv_eps"]).to(hs.dtype); bg = _kv_bg(H, W, hs.device)
    def call(h):
        if a: return orig_fwd(h, *a[1:], **kw)
        k2 = dict(kw); k2["hidden_states"] = h; return orig_fwd(**k2)
    _S["kv_mode"] = "rec"; _S["kv_cache"] = {}
    try: call(z)
    finally: _S["kv_mode"] = None
    _S["kv_mode"] = "rep"
    try: return call(torch.where(bg, z, hs))
    finally: _S["kv_mode"] = None

def install(pipe):
    txt = os.environ.get("OMNI_STEER", "").strip()
    if not txt: return False
    _S["cfg"] = parse_cfg(txt); tr = pipe.transformer; _S["pipe"] = pipe
    if txt.split(",")[1].strip() == "half":
        nb = len(tr.layers); _S["cfg"] = (_S["cfg"][0], set(range(nb // 2, nb)), _S["cfg"][2])
    orig_flat = tr.flat_and_pad_to_seq
    def flat(hidden_states, ref_image_hidden_states):
        out = orig_flat(hidden_states, ref_image_hidden_states)
        _, _, _, _, l_ref, l_img, ref_sizes, img_sizes = out
        p = tr.config.patch_size
        refl = l_ref[0]; nref = len(refl) if (ref_sizes[0] is not None) else 0
        lay = {"nref": nref, "ref_lens": list(refl), "noisy_len": int(l_img[0]), "img_hw": (img_sizes[0][0] // p, img_sizes[0][1] // p),
               "ref_hw": (ref_sizes[0][-1][0] // p, ref_sizes[0][-1][1] // p) if nref else None}
        _S["layout"] = lay
        return out
    tr.flat_and_pad_to_seq = flat
    rope = tr.rope_embedder; orig_rope_fwd = rope.forward
    def rope_fwd(*a, **kw):
        out = orig_rope_fwd(*a, **kw)
        enc_lens, seq_lens = out[4], out[5]
        lay = _S["layout"]
        if lay is not None:
            T = int(enc_lens[0]); R = sum(lay["ref_lens"]); Rl = lay["ref_lens"][-1] if lay["nref"] else 0
            lay.update({"txt_len": T, "ref_start": T + R - Rl, "ref_end": T + R, "noisy_start": T + R, "seq_len": int(seq_lens[0])})
        return out
    rope.forward = rope_fwd
    orig_tfwd = tr.forward
    def tfwd(*a, **kw):
        ts = kw.get("timestep");
        if ts is None:
            for x in a:
                if hasattr(x, "ndim") and x.ndim <= 1 and x.numel() >= 1 and x.dtype.is_floating_point: ts = x; break
        if ts is not None:
            t = round(float(ts.flatten()[0]), 6); st = _S.setdefault("steps", [])
            if t not in st: st.append(t)
            _S["step_idx"] = st.index(t)
            _S["sigma"] = t / 1000.0 if t > 1.5 else t          # 有的调度器给 0-1000, 归一到 (0,1]
            if os.environ.get("STEER_TDEBUG"): print(f"[%s] sigma={_S['sigma']:.4f} step={_S['step_idx']}" % "omni_steer", flush=True)
            if os.environ.get("STEER_TDEBUG") and len(st) <= 3: print(f"[steer] step_idx={_S['step_idx']} t={t}", flush=True)
        if _S["kv"].get("kvedit") and _S.get("qmask") is not None and ts is not None:
            _S["kv_t"] = float(ts.flatten()[0]); return _kv_forward(orig_tfwd, a, kw)
        return orig_tfwd(*a, **kw)
    import functools, inspect; functools.update_wrapper(tfwd, orig_tfwd); tfwd.__signature__ = inspect.signature(orig_tfwd)   # 保留签名: pipeline 用 inspect.signature 决定传哪些可选参数
    tr.forward = tfwd
    if _S["kv"].get("kvedit"):   # scheduler 每步后把背景 latent 复位到前向加噪的源图 (末步 t=1 即源图 latent), 同 qwen_steer
        sch = pipe.scheduler; orig_step = sch.step
        def step(*a, **kw):
            out = orig_step(*a, **kw)
            if _S.get("kv_src") is not None and not _S.get("kv_off"):
                tn = float(sch._timesteps[sch.step_index]); lat = out[0] if isinstance(out, tuple) else out.prev_sample
                z = (tn * _S["kv_src"] + (1 - tn) * _S["kv_eps"]).to(lat.dtype); lat.copy_(torch.where(_kv_bg(lat.shape[-2], lat.shape[-1], lat.device), z, lat))
            return out
        sch.step = step
    for idx, layer in enumerate(tr.layers): layer.attn.processor = _Wrap(layer.attn.processor, idx)
    print(f"[omni_steer] installed on {len(tr.layers)} layers, cfg={_S['cfg']} kv={_S['kv']}", flush=True); return True

# -*- coding: utf-8 -*-
"""Reference-Attention Steering hook for Qwen-Image-Edit (diffusers QwenImageTransformer2DModel). 序列 = [txt, noisy, cond_img1(驱动), ..., cond_imgK(ref)].
QWEN_STEER="b,layers,mode[,tau=..,tmode=query|head|layer|power|powerlayer,gamma=..,kmask=1,diag=DIR,autothr=..]"  (与 vace_steer 同语义; layers=auto 用 ρ 比值门控)
调用方: install(pipe); 每张图前 set_masks(head_mask_png_or_array, out_hw, ref_mask_png); 出图后 flush_diag(name)."""
import os, json, math, torch, numpy as np
from flash_attn import flash_attn_func
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen

_S = {"cfg": None, "kv": {}, "layer": None, "img_shapes": None, "qmask": None, "khead": None, "diag": None, "name": None}

def parse_cfg(txt):
    parts = [p.strip() for p in txt.split(",")]; pos = [p for p in parts if "=" not in p]; kv = dict(p.split("=", 1) for p in parts if "=" in p)
    b, layers, mode = (pos + ["all", "head"])[:3]; b = float(b)
    if layers in ("all", "auto"): ls = set(range(200))
    elif "-" in layers: a_, b_ = layers.split("-"); ls = set(range(int(a_), int(b_) + 1))
    else: ls = set(int(x) for x in layers.split(";") if x)
    _S["kv"] = {"tau": float(kv["tau"]) if "tau" in kv else None, "taumin": float(kv.get("taumin", 0.0)), "bmax": float(kv.get("bmax", 8.0)),
                "kmask": int(kv.get("kmask", 0)), "qmap": int(kv.get("qmap", 0)), "tmap": int(kv.get("tmap", 0)), "diag": kv.get("diag"), "tmode": kv.get("tmode", "query"), "auto": layers == "auto",
                "autothr": float(kv.get("autothr", 1.5)), "gamma": float(kv.get("gamma", 0.4)), "oscale": float(kv.get("oscale", 1.0)), "kd": float(kv.get("kd", 1.0)), "vd": float(kv.get("vd", 1.0)), "dip": float(kv.get("dip", 1.0)), "inscale": float(kv.get("inscale", 1.0)), "rneg": float(kv.get("rneg", 0.0)), "btab": kv.get("btab"), "tabscale": float(kv.get("tabscale", 1.0)), "tabpair": int(kv.get("tabpair", 0)), "cfix": float(kv["cfix"]) if "cfix" in kv else None, "tskip": int(kv.get("tskip", 0)), "tend": int(kv["tend"]) if "tend" in kv else None, "saas": int(kv.get("saas", 0)), "saasxi": float(kv.get("saasxi", 1.0)), "saasprev": int(kv.get("saasprev", 0)), "txtdiag": int(kv.get("txtdiag", 0)),   # saas=1: SaaS 搬到参考图 (rebuttal 基线), 编辑区参考 logit + ln(输入图质量/参考质量), 步窗用 tend

                "tsig": float(kv["tsig"]) if "tsig" in kv else None,
                "tstart": float(kv["tstart"]) if "tstart" in kv else None, "kvedit": int(kv.get("kvedit", 0))}   # kvedit=1: KV-Edit 保持侧 (rebuttal 11-09, 同 flux2_steer: 背景噪声 token 固定为前向加噪的源图, 编辑前向背景 K/V 换源图前向的缓存, scheduler 每步复位背景 latent)   # tstart: 只在 sigma<=tstart 的步加偏置 (跳过高噪早期步)   # tskip: 前 k 个去噪步不加偏置 (布局阶段)
    _S["kv"]["bdir"] = kv.get("bdir")
    if kv.get("bdir"):
        _bd = torch.load(kv["bdir"], map_location="cpu"); _bd = _bd["dir"] if isinstance(_bd, dict) else _bd
        _S["bdir_t"] = _bd.float(); print(f"[qwen_steer] bdir {kv['bdir']} shape {tuple(_bd.shape)} mean|dir| {float(_bd.float().abs().mean()):.3f}", flush=True)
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

def _load_btab(name):
    """btab=<json>: {"tables": {tid: {layer: {"e": [...], "c": [...]}}}, "assign": {clip: tid}, "default": tid}; 按"层×第 k 次加偏置调用"查表 (离线固定表/统计量错配对照)."""
    p = _S["kv"].get("btab"); _S["ncall"] = {}; _S["btab_cur"] = None
    if not p: return
    if _S.get("btab_path") != p: _S["btab_all"] = json.load(open(p)); _S["btab_path"] = p
    B = _S["btab_all"]; tid = B.get("assign", {}).get(name, B.get("default")); _S["btab_cur"] = B["tables"][tid]
    print(f"[steer] btab {os.path.basename(p)} clip={name} -> table {tid}", flush=True)

def _tab_bias(idx, qm, rest_q, like):
    k = _S["ncall"].get(idx, 0); _S["ncall"][idx] = k + 1; ent = _S["btab_cur"].get(str(idx))
    sc = _S["kv"].get("tabscale", 1.0)                     # 步数不同的管线: 按步的相对位置查表 (tabpair=1: CFG 成对调用, 保持条件/无条件奇偶)
    if sc != 1.0: k = int((k // 2) * sc) * 2 + k % 2 if _S["kv"].get("tabpair") else int(k * sc)
    if ent is None: return torch.zeros_like(like)
    e = ent["e"][min(k, len(ent["e"]) - 1)]; c = ent["c"][min(k, len(ent["c"]) - 1)]
    return (qm[None, None, :].float() * e - rest_q[None, None, :].float() * c) * torch.ones_like(like)

def set_masks(head_mask, out_hw, ref_mask_path=None, name=None):
    """head_mask: 驱动帧头 mask (H,W) uint8/bool (numpy) → noisy token 网格 (out_h/16, out_w/16); ref_mask_path: ref 头区 png → ref token 网格 (由 img_shapes 最后一项给出, 在首次前向时解析)."""
    import cv2
    _S["name"] = name; Hp, Wp = out_hw[0] // 16, out_hw[1] // 16; _S["steps"] = []; _S["step_idx"] = 0; _S["saas_cs"] = None; _S["saas_cin"] = 0.0; _S["saas_cref"] = 0.0; _S["kv_eps"] = None; _S["kv_src"] = None; _S["kv_mode"] = None
    g = cv2.resize(head_mask.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_AREA); g = (g > 0.05).astype(np.float32); g = cv2.dilate(g, np.ones((3, 3), np.float32))
    q = torch.from_numpy(g.reshape(-1) > 0.5)
    if _S["cfg"] is not None and _S["cfg"][2] == "all": q = torch.ones_like(q)
    _S["qmask"] = q; _S["ref_mask_path"] = ref_mask_path; _S["khead"] = None; _S["diag"] = {} if _S["kv"].get("diag") else None; _S["grid"] = (Hp, Wp); _S["qmap"] = {}; _S["tmap"] = {}
    _load_btab(name)
    print(f"[qwen_steer] cfg={_S['cfg']} kv={_S['kv']} query_tokens={int(q.sum())}/{q.numel()} grid=({Hp},{Wp})", flush=True)

def _ref_khead(rh, rw):
    if _S["khead"] is not None and _S["khead"].numel() == rh * rw: return _S["khead"]
    p = _S.get("ref_mask_path")
    if not (_S["kv"].get("kmask") and p and os.path.exists(p)): return None
    import cv2; from PIL import Image
    rm = np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255.0
    g = cv2.resize(rm, (rw, rh), interpolation=cv2.INTER_AREA); g = (g > 0.05).astype(np.float32); g = cv2.dilate(g, np.ones((3, 3), np.float32))
    _S["khead"] = torch.from_numpy(g.reshape(-1) > 0.5); print(f"[qwen_steer] kmask: ref head tokens {int(_S['khead'].sum())}/{rh*rw}", flush=True)
    return _S["khead"]

def flush_diag():
    d = _S.get("diag"); dd = _S["kv"].get("diag") if _S["kv"] else None
    if not d or not dd or not _S["name"]: return
    os.makedirs(dd, exist_ok=True)
    json.dump({"name": _S["name"], "cfg": str(_S["cfg"]), "kv": _S["kv"], "img_shapes": _S["img_shapes"], "n_query": int(_S["qmask"].sum()),
               "layers": {str(k): v for k, v in sorted(d.items())}}, open(os.path.join(dd, _S["name"] + ".json"), "w")); _S["diag"] = {}
    if _S.get("qmap"):
        np.savez(os.path.join(dd, _S["name"] + "_qmap.npz"), grid=np.array(_S["grid"]), **{f"L{k}": v[0] / max(v[1], 1) for k, v in _S["qmap"].items()}); _S["qmap"] = {}
    if _S.get("tmap"):
        np.savez(os.path.join(dd, _S["name"] + "_tmap.npz"), grid=np.array(_S["grid"]), **{f"L{k}": v[0] / max(v[1], 1) for k, v in _S["tmap"].items()}); _S["tmap"] = {}

class _Wrap:
    def __init__(self, orig, idx): self.orig, self.idx = orig, idx
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, attention_mask=None, image_rotary_emb=None):
        cfg = _S["cfg"]; kv = _S["kv"]; shapes = _S["img_shapes"]
        in_layer = cfg is not None and self.idx in cfg[1]
        want_bias = in_layer and (cfg[0] != 0.0 or kv["tau"] is not None or kv.get("tmode") in ("power", "powerlayer") or kv.get("oscale", 1.0) != 1.0 or kv.get("inscale", 1.0) != 1.0 or kv.get("rneg", 0.0) > 0 or bool(kv.get("btab")) or kv.get("cfix") is not None or kv.get("kd", 1.0) != 1.0 or kv.get("vd", 1.0) != 1.0 or kv.get("dip", 1.0) != 1.0 or bool(kv.get("saas")))
        if want_bias and kv.get("tskip", 0) > 0 and _S.get("step_idx", 0) < kv["tskip"]: want_bias = False   # 前 k 步不推
        if want_bias and kv.get("tend") is not None and _S.get("step_idx", 0) >= kv["tend"]: want_bias = False   # 后期步释放(按步序号)
        if want_bias and kv.get("tsig") is not None and _S.get("sigma") is not None and _S["sigma"] < kv["tsig"]: want_bias = False   # 后期步释放(按 sigma, 跨骨干同一把尺子)
        if want_bias and kv.get("tstart") is not None and _S.get("sigma") is not None and _S["sigma"] > kv["tstart"]: want_bias = False   # 高噪步不推
        if _S.get("probe_gate") is not None: want_bias = in_layer                                  # probe-gate 探针模式
        want_diag = _S["diag"] is not None
        kvm = _S.get("kv_mode")
        if cfg is None or shapes is None or _S["qmask"] is None or attention_mask is not None or hidden_states.shape[0] != 1 or not (want_bias or want_diag or kvm):
            return self.orig(attn, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, attention_mask, image_rotary_emb)
        seq_txt = encoder_hidden_states.shape[1]
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))); k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))); v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        tq = attn.norm_added_q(attn.add_q_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))); tk = attn.norm_added_k(attn.add_k_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))); tv = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (attn.heads, -1))
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            q = apply_rotary_emb_qwen(q, img_freqs, use_real=False); k = apply_rotary_emb_qwen(k, img_freqs, use_real=False)
            tq = apply_rotary_emb_qwen(tq, txt_freqs, use_real=False); tk = apply_rotary_emb_qwen(tk, txt_freqs, use_real=False)
        Q = torch.cat([tq, q], 1).to(torch.bfloat16); K = torch.cat([tk, k], 1).to(torch.bfloat16); V = torch.cat([tv, v], 1).to(torch.bfloat16)   # [B,L,H,D]
        L = Q.shape[1]; sh = shapes[0]; n0 = sh[0][0] * sh[0][1] * sh[0][2]; nref = sh[-1][0] * sh[-1][1] * sh[-1][2]; dev = Q.device
        if _S["qmask"].numel() != n0:
            return self.orig(attn, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, attention_mask, image_rotary_emb)
        if kvm is not None:   # KV-Edit: rec = 源图前向, 缓存背景噪声 token 的 K/V; rep = 编辑前向, 背景位置 K/V 换缓存
            pos = (torch.nonzero(~_S["qmask"]).flatten() + seq_txt).to(dev)
            if kvm == "rec": _S["kv_cache"][self.idx] = (K[:, pos].clone(), V[:, pos].clone())
            else: ck, cv = _S["kv_cache"][self.idx]; K = K.clone(); V = V.clone(); K[:, pos] = ck; V[:, pos] = cv
            if kvm == "rec" or not (want_bias or want_diag):   # 源图前向 / 只开 KV-Edit: 普通注意力
                o = flash_attn_func(Q, K, V).to(hidden_states.dtype).flatten(2, 3); txt_o, img_o = o[:, :seq_txt], o[:, seq_txt:]
                img_o = attn.to_out[0](img_o.contiguous()); img_o = attn.to_out[1](img_o) if len(attn.to_out) > 1 else img_o
                return img_o, attn.to_add_out(txt_o.contiguous())
        R0 = L - nref
        kh = _ref_khead(sh[-1][1], sh[-1][2]) if kv.get("kmask") else None
        if kh is not None:
            kh = kh.to(dev); k_ref, v_ref = K[:, R0:][:, kh], V[:, R0:][:, kh]; k_rest = torch.cat([K[:, :R0], K[:, R0:][:, ~kh]], 1); v_rest = torch.cat([V[:, :R0], V[:, R0:][:, ~kh]], 1)
        else:
            k_ref, v_ref, k_rest, v_rest = K[:, R0:], V[:, R0:], K[:, :R0], V[:, :R0]
        if kv.get("inscale", 1.0) != 1.0: k_ref = k_ref * kv["inscale"]; v_ref = v_ref * kv["inscale"]
        if kv.get("kd", 1.0) != 1.0 or kv.get("vd", 1.0) != 1.0:   # GRAG/DCAG 式外部基线 (rebuttal): 参考 token 的 K/V 绕其均值 (bias 向量) 缩放偏差 x' = mean + d*(x-mean), 作用于全部 query
            _m = k_ref.float().mean(1, keepdim=True); k_ref = (_m + kv["kd"] * (k_ref.float() - _m)).to(k_ref.dtype)
            _m = v_ref.float().mean(1, keepdim=True); v_ref = (_m + kv["vd"] * (v_ref.float() - _m)).to(v_ref.dtype)
        o1, lse1, _ = flash_attn_func(Q, k_rest, v_rest, return_attn_probs=True); o2, lse2, _ = flash_attn_func(Q, k_ref, v_ref, return_attn_probs=True)
        lse1 = lse1.float(); lse2 = lse2.float()
        qm = torch.zeros(L, dtype=torch.bool, device=dev); qm[seq_txt:seq_txt + n0] = _S["qmask"].to(dev)
        logit_rho = lse2 - lse1
        if want_diag:
            rho = torch.sigmoid(logit_rho[0]); rest_m = torch.zeros(L, dtype=torch.bool, device=dev); rest_m[seq_txt:seq_txt + n0] = True; rest_m &= ~qm
            ent = _S["diag"].setdefault(self.idx, {"edit": [], "rest": [], "edit_heads": [], "bias": []})
            ent["edit"].append(float(rho[:, qm].mean())); ent["rest"].append(float(rho[:, rest_m].mean()) if rest_m.any() else float("nan")); ent["edit_heads"].append([round(float(x), 4) for x in rho[:, qm].mean(1)])
            if kv.get("qmap"):   # 逐 query ρ 图 (对 head 平均) 累加, flush 时存 npz → 无外部 mask 消融用
                v = rho[:, seq_txt:seq_txt + n0].mean(0).float().cpu().numpy(); acc = _S.setdefault("qmap", {}).setdefault(self.idx, [np.zeros_like(v), 0]); acc[0] += v; acc[1] += 1
            if kv.get("tmap") and _S.get("word_idx"):   # 图像 query 对指定文本 token (如 "head") 的注意力质量图: 模型"知道改哪里"的信号
                wi = torch.as_tensor(_S["word_idx"], device=dev); D_ = Q.shape[-1]
                sw = torch.einsum("lhd,whd->lhw", Q[0, seq_txt:seq_txt + n0].float(), tk[0, wi].float()) / math.sqrt(D_)      # [n0,H,nw]
                lse_q = torch.logaddexp(lse1, lse2)[0][:, seq_txt:seq_txt + n0].T                                             # [n0,H]
                tv = torch.exp(sw - lse_q[..., None]).sum(-1).mean(1).float().cpu().numpy(); acc = _S.setdefault("tmap", {}).setdefault(self.idx, [np.zeros_like(tv), 0]); acc[0] += tv; acc[1] += 1
        if want_bias and kv.get("auto"):
            rho_ = torch.sigmoid(logit_rho[0]); rm_ = torch.zeros(L, dtype=torch.bool, device=dev); rm_[seq_txt:seq_txt + n0] = True; rm_ &= ~qm
            ratio = float(rho_[:, qm].mean() / (rho_[:, rm_].mean() + 1e-6)) if rm_.any() else 0.0; want_bias = ratio > kv["autothr"]
            if want_diag: _S["diag"][self.idx].setdefault("auto_on", []).append(int(want_bias))
        if want_bias and kv.get("saas") and len(sh) >= 3:
            a0 = seq_txt + n0; n1 = sh[1][0] * sh[1][1] * sh[1][2]
            _, lse_in, _ = flash_attn_func(Q, K[:, a0:a0 + n1], V[:, a0:a0 + n1], return_attn_probs=True)
            tot = torch.logaddexp(lse1, lse2); m_in = torch.exp(lse_in.float() - tot)[..., qm].sum(); m_ref = torch.exp(lse2 - tot)[..., qm].sum()
            if kv.get("saasprev"):   # 官方实现口径: α 取此前各步、各层累计 (质量和之比), 当前步只累计; 第 0 步无统计不加偏置
                if _S.get("saas_cs") != _S.get("step_idx", 0): _S["saas_cs"] = _S.get("step_idx", 0); _S["saas_prev"] = (_S.get("saas_cin", 0.0), _S.get("saas_cref", 0.0))
                _S["saas_cin"] = _S.get("saas_cin", 0.0) + float(m_in); _S["saas_cref"] = _S.get("saas_cref", 0.0) + float(m_ref); pv = _S["saas_prev"]
                la = math.log(pv[0] / pv[1]) + math.log(kv["saasxi"]) if pv[1] > 0 else 0.0
            else: la = float(torch.log(m_in / m_ref.clamp(min=1e-12))) + math.log(kv["saasxi"])   # SaaS: 权重 ×ξ·α (ξ 原文=1)
            bias = qm[None, None, :].float() * la
            if want_diag: _S["diag"][self.idx]["bias"].append(la)
            lse2b = lse2 + bias
        elif want_bias:
            rest_q = torch.zeros(L, dtype=torch.bool, device=dev); rest_q[seq_txt:seq_txt + n0] = True; rest_q &= ~qm
            if _S.get("probe_gate") is not None: bias = _S["probe_gate"][self.idx].to(logit_rho.dtype)[None, :, None] * qm[None, None, :].to(logit_rho.dtype)   # probe-gate 探针模式
            elif _S.get("btab_cur") is not None: bias = _tab_bias(self.idx, qm, rest_q, logit_rho)          # 离线表: 两侧都查表
            else: bias = _tau_bias(logit_rho, qm, kv) if (kv["tau"] is not None or kv.get("tmode") in ("power", "powerlayer")) else qm[None, None, :].float() * cfg[0]
            if _S.get("bdir_t") is not None and _S.get("probe_gate") is None:                        # 规则 b: 逐头方向 × 该层 GAP 幅度
                bias = bias * _S["bdir_t"][self.idx].to(bias.device, bias.dtype)[None, :, None]
            if kv.get("cfix") is not None and _S.get("btab_cur") is None: bias = bias - rest_q[None, None, :].float() * kv["cfix"]   # 两侧都固定: context 侧常数
            elif kv.get("rneg", 0.0) > 0 and _S.get("btab_cur") is None:                      # 对偶 GAP: 非编辑区 noisy query 按自身赤字反向偏置
                rest_q = torch.zeros(L, dtype=torch.bool, device=dev); rest_q[seq_txt:seq_txt + n0] = True; rest_q &= ~qm
                if rest_q.any():
                    rho_r = torch.sigmoid(logit_rho[..., rest_q]).mean()
                    bias = bias - rest_q[None, None, :].float() * float(kv["rneg"] * torch.log(1.0 / rho_r.clamp(min=1e-6)))
            if want_diag: _S["diag"][self.idx]["bias"].append(float(bias[0][:, qm].mean()))
            lse2b = lse2 + bias
        else: lse2b = lse2
        lse = torch.logaddexp(lse1, lse2b); w1 = torch.exp(lse1 - lse).permute(0, 2, 1)[..., None]; w2 = torch.exp(lse2b - lse).permute(0, 2, 1)[..., None]
        if want_diag and kv.get("txtdiag"):   # rebuttal: 编辑区 query 对文本 token (含 Qwen2.5-VL 语义) 的注意力份额, 加偏置前/后; 以及加偏置后的参考份额
            _, lse_t, _ = flash_attn_func(Q, K[:, :seq_txt], V[:, :seq_txt], return_attn_probs=True); lse_t = lse_t.float(); e_ = _S["diag"][self.idx]
            e_.setdefault("txt_pre", []).append(float(torch.exp(lse_t - torch.logaddexp(lse1, lse2))[0][:, qm].mean())); e_.setdefault("txt_post", []).append(float(torch.exp(lse_t - lse)[0][:, qm].mean()))
            e_.setdefault("ref_post", []).append(float(torch.exp(lse2b - lse)[0][:, qm].mean()))
        if kv.get("dip", 1.0) != 1.0: w2 = w2.clone(); w2[:, seq_txt:seq_txt + n0] *= kv["dip"]   # Diptych 官方规则 (rebuttal): 输出图 query 对参考的 softmax 后权重 ×λ, 不重归一化
        o = (w1 * o1.float() + kv.get("oscale", 1.0) * w2 * o2.float()).to(hidden_states.dtype).flatten(2, 3)
        txt_o, img_o = o[:, :seq_txt], o[:, seq_txt:]
        img_o = attn.to_out[0](img_o.contiguous()); img_o = attn.to_out[1](img_o) if len(attn.to_out) > 1 else img_o
        return img_o, attn.to_add_out(txt_o.contiguous())

def _kv_forward(orig_fwd, a, kw):
    """KV-Edit (同 flux2_steer._kv_forward): 一次 transformer 调用 = 源图前向 (缓存背景 K/V) + 编辑前向 (背景 K/V 用缓存)。hidden_states = [噪声 N, 驱动帧 M1, ref]。"""
    hs = kw["hidden_states"]; sh = _S["img_shapes"][0]; N = sh[0][0] * sh[0][1] * sh[0][2]; M1 = sh[1][0] * sh[1][1] * sh[1][2] if len(sh) >= 3 else -1; sig = _S["sigma"]
    if M1 != N or hs.shape[1] < 2 * N or _S["qmask"].numel() != N:
        if not _S.get("_kvwarn"): _S["_kvwarn"] = 1; print(f"[qwen_steer] kvedit OFF: 驱动帧网格 M1={M1} != N={N}", flush=True)
        return orig_fwd(*a, **kw)
    if _S.get("kv_eps") is None:   # 首次调用 (σ≈1): 当前噪声 latent 即初始噪声 ε0
        _S["kv_eps"] = hs[:, :N].detach().clone(); _S["kv_src"] = hs[:, N:2 * N].detach().clone()
        print(f"[qwen_steer] kvedit: eps/src captured at sigma={sig:.4f}, bg tokens {int((~_S['qmask']).sum())}/{N}", flush=True)
    z = ((1 - sig) * _S["kv_src"].float() + sig * _S["kv_eps"].float()).to(hs.dtype); bg = ~_S["qmask"].to(hs.device)
    kw_r = dict(kw); h_r = hs.clone(); h_r[:, :N] = z; kw_r["hidden_states"] = h_r
    _S["kv_mode"] = "rec"; _S["kv_cache"] = {}
    try: orig_fwd(*a, **kw_r)
    finally: _S["kv_mode"] = None
    kw_e = dict(kw); h_e = hs.clone(); h_e[:, :N][:, bg] = z[:, bg]; kw_e["hidden_states"] = h_e
    _S["kv_mode"] = "rep"
    try: return orig_fwd(*a, **kw_e)
    finally: _S["kv_mode"] = None

def install(pipe):
    txt = os.environ.get("QWEN_STEER", "").strip()
    if not txt: return False
    _S["cfg"] = parse_cfg(txt); tr = pipe.transformer
    for idx, blk in enumerate(tr.transformer_blocks): blk.attn.processor = _Wrap(blk.attn.processor, idx)
    orig_fwd = tr.forward
    def fwd(*a, **kw):
        if "img_shapes" in kw: _S["img_shapes"] = kw["img_shapes"]
        ts = kw.get("timestep");
        if ts is None:
            for x in a:
                if hasattr(x, "ndim") and x.ndim <= 1 and x.numel() >= 1 and x.dtype.is_floating_point: ts = x; break
        if ts is not None:
            t = round(float(ts.flatten()[0]), 6); st = _S.setdefault("steps", [])
            if t not in st: st.append(t)
            _S["step_idx"] = st.index(t)
            _S["sigma"] = t / 1000.0 if t > 1.5 else t          # 有的调度器给 0-1000, 归一到 (0,1]
            if os.environ.get("STEER_TDEBUG"): print(f"[%s] sigma={_S['sigma']:.4f} step={_S['step_idx']}" % "qwen_steer", flush=True)
            if os.environ.get("STEER_TDEBUG") and len(st) <= 3: print(f"[steer] step_idx={_S['step_idx']} t={t}", flush=True)
        if _S["kv"].get("kvedit") and _S.get("qmask") is not None and ts is not None and _S.get("img_shapes") is not None and "hidden_states" in kw and kw["hidden_states"].shape[0] == 1:
            return _kv_forward(orig_fwd, a, kw)
        return orig_fwd(*a, **kw)
    import functools, inspect; functools.update_wrapper(fwd, orig_fwd); fwd.__signature__ = inspect.signature(orig_fwd)
    tr.forward = fwd
    if _S["kv"].get("kvedit"):   # scheduler 每步后把背景 latent 复位到前向加噪的源图 (末步 σ=0 即源图 latent), 同 flux2_steer
        sch = pipe.scheduler; orig_step = sch.step
        def step(*a, **kw):
            out = orig_step(*a, **kw)
            if _S.get("kv_src") is not None:
                sn = float(sch.sigmas[sch.step_index]); bg = ~_S["qmask"].to(_S["kv_src"].device)
                lat = out[0] if isinstance(out, tuple) else out.prev_sample
                z = ((1 - sn) * _S["kv_src"].float() + sn * _S["kv_eps"].float()).to(lat.dtype); lat[:, bg] = z[:, bg]
            return out
        sch.step = step
    print(f"[qwen_steer] installed on {len(tr.transformer_blocks)} blocks, cfg={_S['cfg']} kv={_S['kv']}", flush=True); return True

# -*- coding: utf-8 -*-
"""Reference-Attention Steering hook for FLUX.2 klein (diffusers Flux2Transformer2DModel: 双流块 + 单流并行块).
序列: 双流 = [txt (T), img]; 单流 = cat([txt, img]); img = [noisy (N), cond_1 (M1, 驱动帧), cond_2 (M2, ref)]; K_ref = cond_2 的 token.
FLUX2_STEER="b,layers,mode[,tau=..,tmode=powerlayer,gamma=..,kmask=1,diag=DIR]" (与 qwen_steer 同语义; 层号 = 双流层在前, 单流层在后)
调用方: install(pipe); 每张图前 set_masks(head_mask(H,W), out_hw, cond_hws=[(h1,w1),(h2,w2)], ref_mask_png, name); 出图后 flush_diag()."""
import os, json, math, torch, numpy as np
from flash_attn import flash_attn_func
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections

_S = {"cfg": None, "kv": {}, "txt_len": None, "N": None, "M": None, "qmask": None, "khead": None, "diag": None, "name": None, "ref_mask_path": None, "ref_hw": None}

def parse_cfg(txt):
    parts = [p.strip() for p in txt.split(",")]; pos = [p for p in parts if "=" not in p]; kv = dict(p.split("=", 1) for p in parts if "=" in p)
    b, layers, mode = (pos + ["all", "head"])[:3]; b = float(b)
    if layers in ("all", "auto", "half"): ls = set(range(200))   # half: install() 时按块数改成后半层
    elif "-" in layers: a_, b_ = layers.split("-"); ls = set(range(int(a_), int(b_) + 1))
    else: ls = set(int(x) for x in layers.split(";") if x)
    _S["kv"] = {"tau": float(kv["tau"]) if "tau" in kv else None, "taumin": float(kv.get("taumin", 0.0)), "bmax": float(kv.get("bmax", 8.0)),
                "kmask": int(kv.get("kmask", 0)), "qmap": int(kv.get("qmap", 0)), "diag": kv.get("diag"), "tmode": kv.get("tmode", "query"), "auto": layers == "auto",
                "autothr": float(kv.get("autothr", 1.5)), "gamma": float(kv.get("gamma", 0.4)), "oscale": float(kv.get("oscale", 1.0)), "kd": float(kv.get("kd", 1.0)), "vd": float(kv.get("vd", 1.0)), "dip": float(kv.get("dip", 1.0)), "inscale": float(kv.get("inscale", 1.0)), "rneg": float(kv.get("rneg", 0.0)), "btab": kv.get("btab"), "tabscale": float(kv.get("tabscale", 1.0)), "tabpair": int(kv.get("tabpair", 0)), "cfix": float(kv["cfix"]) if "cfix" in kv else None,
                "tstart": float(kv["tstart"]) if "tstart" in kv else None,
                "tend": float(kv["tend"]) if "tend" in kv else None,
                # saas=1 (rebuttal 外部基线, SaaS ICCV25 搬到参考图 token): 编辑区 query 的参考 logit + ln α, α = 输入图(cond_1)质量 / 参考质量 (编辑区内求和之比, 当前层当前步);
                # 只在前 saasfrac 的步 (需给 nsteps), 无 keep 侧; 层集由位置参数给 (SaaS 只用深层)
                "saas": int(kv.get("saas", 0)), "saasxi": float(kv.get("saasxi", 1.0)), "saasprev": int(kv.get("saasprev", 0)), "saasfrac": float(kv.get("saasfrac", 0.4)), "nsteps": int(kv.get("nsteps", 0)),
                "bdir": kv.get("bdir"),   # bdir=<.pt>: 探针逐头方向 dir[l,h], 与 tmode=powerlayer 联用 (probe-gate 规则 b)
                # 单遍自定位: sigma>selfmask 的早期步不加偏置, 只累积逐 query ρ 图 (selflayers 层, 默认后半层);
                # 到 sigma<=selfmask 时按 selfq 分位阈值化+膨胀得到编辑区, 之后照常加偏置. 全程不读外部 mask.
                "selfmask": float(kv["selfmask"]) if "selfmask" in kv else None, "selfq": float(kv.get("selfq", 0.70)),
                # selfrefine=1: 不冻结 mask, 每进入新一步就用累计到当前的 ρ 图重估 (第 1 步纯噪声估得粗, 之后越来越准)
                "selfrefine": int(kv.get("selfrefine", 0)),
                "selflayers": kv.get("selflayers"),
                # kvedit=1 (rebuttal T5 外部基线, KV-Edit 免反演版的 in-context 改写): 编辑区外 (背景) 噪声 token 固定为前向加噪的源图 z=(1-σ)x_src+σε0,
                # 每次 transformer 调用先跑一遍 "源图" 前向缓存各层背景 K/V, 再跑编辑前向把背景位置的 K/V 换成缓存 (前景 query 只读源图背景);
                # scheduler 每步后把背景 latent 复位到 z(σ_next), 末步 = x_src. x_src = 条件图 1 (驱动帧) 的 token, 需与输出同网格. 默认 0 (不生效)
                "kvedit": int(kv.get("kvedit", 0))}   # tstart: 只在 sigma<=tstart 的步加偏置 (先由文本/驱动定好布局与姿态, 再推参考)
    if _S["kv"].get("bdir"):
        _bd = torch.load(_S["kv"]["bdir"], map_location="cpu"); _bd = _bd["dir"] if isinstance(_bd, dict) else _bd
        _S["bdir_t"] = _bd.float(); print(f"[flux2_steer] bdir {_S['kv']['bdir']} shape {tuple(_bd.shape)} mean|dir| {float(_bd.float().abs().mean()):.3f}", flush=True)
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

def set_masks(head_mask, out_hw, cond_hws, ref_mask_path=None, name=None):
    """head_mask (H,W) → noisy token 网格 (out_h/16, out_w/16); cond_hws: 各条件图像素尺寸 (已是 16 的倍数, ≤1MP 不缩放), 最后一张为 ref."""
    import cv2
    _S["name"] = name; Hp, Wp = out_hw[0] // 16, out_hw[1] // 16
    g = cv2.resize(head_mask.astype(np.float32), (Wp, Hp), interpolation=cv2.INTER_AREA); g = (g > 0.05).astype(np.float32); g = cv2.dilate(g, np.ones((3, 3), np.float32))
    q = torch.from_numpy(g.reshape(-1) > 0.5)
    if _S["cfg"] is not None and _S["cfg"][2] == "all": q = torch.ones_like(q)
    if _S["kv"].get("selfmask") is not None:
        q = torch.ones_like(q); _S["selfacc"] = {}; _S["selfdone"] = False   # 自定位模式: 外部 mask 一律忽略
    _S["qmask"] = q; _S["N"] = Hp * Wp; _S["M"] = [(h // 16) * (w // 16) for (h, w) in cond_hws]; _S["ref_hw"] = (cond_hws[-1][0] // 16, cond_hws[-1][1] // 16); _S["grid"] = (Hp, Wp); _S["qmap"] = {}
    _S["ref_mask_path"] = ref_mask_path; _S["khead"] = None; _S["saas_step"] = -1; _S["saas_lastt"] = None; _S["saas_cs"] = None; _S["saas_cin"] = 0.0; _S["saas_cref"] = 0.0; _S["diag"] = {} if _S["kv"].get("diag") else None
    _load_btab(name)
    _S["kv_eps"] = None; _S["kv_src"] = None; _S["kv_cache"] = {}; _S["kv_mode"] = None
    print(f"[flux2_steer] cfg={_S['cfg']} kv={_S['kv']} query_tokens={int(q.sum())}/{q.numel()} N={_S['N']} M={_S['M']}", flush=True)

def _ref_khead():
    rh, rw = _S["ref_hw"]
    if _S["khead"] is not None and _S["khead"].numel() == rh * rw: return _S["khead"]
    p = _S.get("ref_mask_path")
    if not (_S["kv"].get("kmask") and p and os.path.exists(p)): return None
    import cv2; from PIL import Image
    rm = np.asarray(Image.open(p).convert("L")).astype(np.float32) / 255.0
    g = cv2.resize(rm, (rw, rh), interpolation=cv2.INTER_AREA); g = (g > 0.05).astype(np.float32); g = cv2.dilate(g, np.ones((3, 3), np.float32))
    _S["khead"] = torch.from_numpy(g.reshape(-1) > 0.5); print(f"[flux2_steer] kmask: ref head tokens {int(_S['khead'].sum())}/{rh*rw}", flush=True)
    return _S["khead"]

def flush_diag():
    d = _S.get("diag"); dd = _S["kv"].get("diag") if _S["kv"] else None
    if not d or not dd or not _S["name"]: return
    os.makedirs(dd, exist_ok=True)
    json.dump({"name": _S["name"], "cfg": str(_S["cfg"]), "kv": _S["kv"], "N": _S["N"], "M": _S["M"], "n_query": int(_S["qmask"].sum()),
               "layers": {str(k): v for k, v in sorted(d.items())}}, open(os.path.join(dd, _S["name"] + ".json"), "w")); _S["diag"] = {}
    if _S.get("qmap"):
        np.savez(os.path.join(dd, _S["name"] + "_qmap.npz"), grid=np.array(_S["grid"]), **{f"L{k}": v[0] / max(v[1], 1) for k, v in _S["qmap"].items()}); _S["qmap"] = {}

def _steer(idx, Q, K, V, T, dt, dev):
    """Q/K/V [1,L,H,D] (已加 RoPE); 返回 (o [1,L,H,D] 或 None 表示不处理)."""
    cfg = _S["cfg"]; kv = _S["kv"]; L = Q.shape[1]; N = _S["N"]; M = _S["M"]
    in_layer = idx in cfg[1]
    want_bias = in_layer and (cfg[0] != 0.0 or kv["tau"] is not None or kv.get("tmode") in ("power", "powerlayer") or kv.get("oscale", 1.0) != 1.0 or kv.get("inscale", 1.0) != 1.0 or kv.get("rneg", 0.0) > 0 or bool(kv.get("btab")) or kv.get("cfix") is not None or kv.get("kd", 1.0) != 1.0 or kv.get("vd", 1.0) != 1.0 or kv.get("dip", 1.0) != 1.0 or bool(kv.get("saas")))
    if _S.get("probe_gate") is not None: want_bias = in_layer                                  # probe-gate 探针模式: bias = gate[idx,h]*edit[q] (梯度回传到 gate)
    if want_bias and kv.get("tstart") is not None and _S.get("t", 0.0) > kv["tstart"]: want_bias = False   # 高噪声步不推 (姿态保持)
    if want_bias and kv.get("tend") is not None and _S.get("t", 1.0) < kv["tend"]: want_bias = False   # 低噪声(后期)步释放: 身份已定, 再推只会糊掉细节
    sm = kv.get("selfmask")
    if sm is not None and kv.get("selfrefine") and _S.get("selfdone") and _S.get("t") != _S.get("self_t"):
        _S["selfdone"] = False                                               # 新一步: 解冻, 用更多信息重估一次
    if sm is not None and not _S.get("selfdone") and not (kv.get("selfrefine") and _S.get("selfacc")): want_bias = False          # 自定位阶段: 先看, 不推 (不能在这里早退, 否则收不到 ρ)
    want_diag = _S["diag"] is not None
    want_self = sm is not None and not _S.get("selfdone")
    if L != T + N + sum(M) and len(M) >= 2:      # 条件图被 pipeline 缩放时 (h//16)*(w//16) 会错, 用 L 反推末块真实长度
        _ml = L - T - N - sum(M[:-1])
        if _ml > 0: M = list(M[:-1]) + [_ml]
    if not (want_bias or want_diag or want_self) or L != T + N + sum(M) or len(M) < 2:
        if os.environ.get("FLUX2_STEER_DEBUG") and not _S.get("_dbg"): _S["_dbg"] = 1; print(f"[flux2_steer] BYPASS L={L} T={T} N={N} M={M} want_bias={want_bias} want_diag={want_diag}", flush=True)
        return None
    r0 = T + N + sum(M[:-1]); r1 = r0 + M[-1]
    kref = torch.zeros(L, dtype=torch.bool, device=dev); kref[r0:r1] = True
    kh = _ref_khead() if kv.get("kmask") else None
    if kh is not None and kh.numel() == M[-1]:
        kk = torch.zeros(L, dtype=torch.bool, device=dev); kk[r0:r1] = kh.to(dev); kref &= kk
    k_ref, v_ref = K[:, kref], V[:, kref]; k_rest, v_rest = K[:, ~kref], V[:, ~kref]
    if kv.get("inscale", 1.0) != 1.0: k_ref = k_ref * kv["inscale"]; v_ref = v_ref * kv["inscale"]
    if kv.get("kd", 1.0) != 1.0 or kv.get("vd", 1.0) != 1.0:   # GRAG/DCAG 式外部基线 (rebuttal): 参考 token 的 K/V 绕其均值 (bias 向量) 缩放偏差 x' = mean + d*(x-mean), 作用于全部 query
        _m = k_ref.float().mean(1, keepdim=True); k_ref = (_m + kv["kd"] * (k_ref.float() - _m)).to(k_ref.dtype)
        _m = v_ref.float().mean(1, keepdim=True); v_ref = (_m + kv["vd"] * (v_ref.float() - _m)).to(v_ref.dtype)
    o1, lse1, _ = flash_attn_func(Q, k_rest, v_rest, return_attn_probs=True); o2, lse2, _ = flash_attn_func(Q, k_ref, v_ref, return_attn_probs=True)
    lse1 = lse1.float(); lse2 = lse2.float()
    qm = torch.zeros(L, dtype=torch.bool, device=dev); qm[T:T + N] = _S["qmask"].to(dev)
    logit_rho = lse2 - lse1
    if sm is not None and not _S.get("selfdone"):
        lo, hi = (int(x) for x in kv["selflayers"].split("-")) if kv.get("selflayers") else (_S.get("nblk", 24) // 2, 10 ** 6)
        if lo <= idx <= hi:
            _v = torch.sigmoid(logit_rho[0])[:, T:T + N].mean(0).float().cpu().numpy()
            _a = _S.setdefault("selfacc", {}).setdefault(idx, [np.zeros_like(_v), 0]); _a[0] += _v; _a[1] += 1
        if ((sm <= 0 and idx >= hi) or _S.get("t", 1.0) <= sm) and _S.get("selfacc"):   # sm<=0: 同一步内, 估计层走完就建 (前半层定位, 后半层加强, 零步损失)
            g = np.mean([a[0] / max(a[1], 1) for a in _S["selfacc"].values()], 0).reshape(_S["grid"])
            import cv2
            mk = cv2.dilate((g >= np.quantile(g, kv["selfq"])).astype(np.uint8), np.ones((3, 3), np.uint8))
            _S["qmask"] = torch.from_numpy(mk.reshape(-1) > 0); _S["selfdone"] = True; _S["self_t"] = _S.get("t")
            print(f"[flux2_steer] selfmask built at sigma={_S.get('t'):.3f} from {len(_S['selfacc'])} layers, edit frac {mk.mean():.3f}", flush=True)
            qm = torch.zeros(L, dtype=torch.bool, device=dev); qm[T:T + N] = _S["qmask"].to(dev)
    if want_diag:
        rho = torch.sigmoid(logit_rho[0]); rest_m = torch.zeros(L, dtype=torch.bool, device=dev); rest_m[T:T + N] = True; rest_m &= ~qm
        ent = _S["diag"].setdefault(idx, {"edit": [], "rest": [], "edit_heads": [], "bias": []})
        ent["edit"].append(float(rho[:, qm].mean())); ent["rest"].append(float(rho[:, rest_m].mean()) if rest_m.any() else float("nan")); ent["edit_heads"].append([round(float(x), 4) for x in rho[:, qm].mean(1)])
        if kv.get("qmap"):   # 逐 query ρ 图 (对 head 平均) 累加 → flush 存 npz (无外部 mask 消融)
            _v = rho[:, T:T + N].mean(0).float().cpu().numpy(); _acc = _S.setdefault("qmap", {}).setdefault(idx, [np.zeros_like(_v), 0]); _acc[0] += _v; _acc[1] += 1
    if want_bias and kv.get("auto"):
        rho_ = torch.sigmoid(logit_rho[0]); rm_ = torch.zeros(L, dtype=torch.bool, device=dev); rm_[T:T + N] = True; rm_ &= ~qm
        ratio = float(rho_[:, qm].mean() / (rho_[:, rm_].mean() + 1e-6)) if rm_.any() else 0.0; want_bias = ratio > kv["autothr"]
        if want_diag: _S["diag"][idx].setdefault("auto_on", []).append(int(want_bias))
    if want_bias and kv.get("saas"):
        if _S.get("t") != _S.get("saas_lastt"): _S["saas_step"] = _S.get("saas_step", -1) + 1; _S["saas_lastt"] = _S.get("t")
        if _S["saas_step"] >= int(round(kv["saasfrac"] * kv["nsteps"])) + int(bool(kv.get("saasprev"))): want_bias = False   # saasprev: 官方偏置步为 1..W
    if want_bias and kv.get("saas"):
        a0 = T + N; _, lse_in, _ = flash_attn_func(Q, K[:, a0:a0 + M[0]], V[:, a0:a0 + M[0]], return_attn_probs=True)
        tot = torch.logaddexp(lse1, lse2); m_in = torch.exp(lse_in.float() - tot)[..., qm].sum(); m_ref = torch.exp(lse2 - tot)[..., qm].sum()
        if kv.get("saasprev"):   # 官方实现口径: α 取此前各步、各层累计 (质量和之比), 当前步只累计; 第 0 步无统计不加偏置
            if _S.get("saas_cs") != _S["saas_step"]: _S["saas_cs"] = _S["saas_step"]; _S["saas_prev"] = (_S.get("saas_cin", 0.0), _S.get("saas_cref", 0.0))
            _S["saas_cin"] = _S.get("saas_cin", 0.0) + float(m_in); _S["saas_cref"] = _S.get("saas_cref", 0.0) + float(m_ref); pv = _S["saas_prev"]
            la = math.log(pv[0] / pv[1]) + math.log(kv["saasxi"]) if pv[1] > 0 else 0.0
        else: la = float(torch.log(m_in / m_ref.clamp(min=1e-12))) + math.log(kv["saasxi"])   # SaaS: 权重 ×ξ·α (ξ 原文=1)
        bias = qm[None, None, :].float() * la
        if want_diag: _S["diag"][idx]["bias"].append(la)
        lse2b = lse2 + bias
    elif want_bias:
        rest_q = torch.zeros(L, dtype=torch.bool, device=dev); rest_q[T:T + N] = True; rest_q &= ~qm
        if _S.get("probe_gate") is not None: bias = _S["probe_gate"][idx].to(logit_rho.dtype)[None, :, None] * qm[None, None, :].to(logit_rho.dtype)
        elif _S.get("btab_cur") is not None: bias = _tab_bias(idx, qm, rest_q, logit_rho)          # 离线表: 两侧都查表
        else: bias = _tau_bias(logit_rho, qm, kv) if (kv["tau"] is not None or kv.get("tmode") in ("power", "powerlayer")) else qm[None, None, :].float() * cfg[0]
        if _S.get("bdir_t") is not None and _S.get("probe_gate") is None:                        # 规则 b: 逐头方向 × 该层 GAP 幅度 (bias [B,H,L])
            bias = bias * _S["bdir_t"][idx].to(bias.device, bias.dtype)[None, :, None]
        if kv.get("cfix") is not None and _S.get("btab_cur") is None: bias = bias - rest_q[None, None, :].float() * kv["cfix"]   # 两侧都固定: context 侧常数
        elif kv.get("rneg", 0.0) > 0 and _S.get("btab_cur") is None:                      # 对偶 GAP: 非编辑区 query 按自身赤字反向偏置, 把参考质量从背景搬回编辑区
            rest_q = torch.zeros(L, dtype=torch.bool, device=dev); rest_q[T:T + N] = True; rest_q &= ~qm
            if rest_q.any():
                rho_r = torch.sigmoid(logit_rho[..., rest_q]).mean()
                bias = bias - rest_q[None, None, :].float() * float(kv["rneg"] * torch.log(1.0 / rho_r.clamp(min=1e-6)))
        if want_diag: _S["diag"][idx]["bias"].append(float(bias[0][:, qm].mean()))
        lse2b = lse2 + bias
    else: lse2b = lse2
    lse = torch.logaddexp(lse1, lse2b); w1 = torch.exp(lse1 - lse).permute(0, 2, 1)[..., None]; w2 = torch.exp(lse2b - lse).permute(0, 2, 1)[..., None]
    if kv.get("dip", 1.0) != 1.0: w2 = w2.clone(); w2[:, T:T + N] *= kv["dip"]   # Diptych 官方规则 (rebuttal): 输出图 query 对参考的 softmax 后权重 ×λ, 不重归一化
    if os.environ.get("FLUX2_STEER_DEBUG") and not _S.get("_dbg2"): _S["_dbg2"] = 1; print(f"[flux2_steer] ACTIVE layer={idx} L={L} T={T} N={N} M={M}", flush=True)
    return (w1 * o1.float() + kv.get("oscale", 1.0) * w2 * o2.float()).to(dt)

def _kv_bgpos(T, dev):
    """背景 (编辑区外) 噪声 token 在整条序列中的位置."""
    return (torch.nonzero(~_S["qmask"]).flatten() + T).to(dev)

def _kv_apply(idx, key, value, T):
    """kvedit: rec = 源图前向, 缓存背景 K/V; rep = 编辑前向, 背景位置 K/V 换成缓存. 返回 (key, value)."""
    m = _S.get("kv_mode")
    if m is None: return key, value
    pos = _kv_bgpos(T, key.device)
    if m == "rec": _S["kv_cache"][idx] = (key[:, pos].clone(), value[:, pos].clone()); return key, value
    ck, cv = _S["kv_cache"][idx]; key = key.clone(); value = value.clone(); key[:, pos] = ck.to(key.dtype); value[:, pos] = cv.to(value.dtype)
    return key, value

class _WrapDouble:
    def __init__(self, orig, idx): self.orig, self.idx = orig, idx
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        T = _S["txt_len"]
        if _S["cfg"] is None or T is None or _S["qmask"] is None or attention_mask is not None or hidden_states.shape[0] != 1 or encoder_hidden_states is None:
            return self.orig(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        query, key, value, eq, ek, ev = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1))); key = attn.norm_k(key.unflatten(-1, (attn.heads, -1))); value = value.unflatten(-1, (attn.heads, -1))
        eq = attn.norm_added_q(eq.unflatten(-1, (attn.heads, -1))); ek = attn.norm_added_k(ek.unflatten(-1, (attn.heads, -1))); ev = ev.unflatten(-1, (attn.heads, -1))
        query = torch.cat([eq, query], 1); key = torch.cat([ek, key], 1); value = torch.cat([ev, value], 1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1); key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        dt = hidden_states.dtype
        if _S.get("kv_mode") is not None:   # kvedit: 源图前向 (rec) 走无偏置注意力; 编辑前向 (rep) 背景 K/V 换缓存后照常 steer
            key, value = _kv_apply(self.idx, key, value, T)
            o = _steer(self.idx, query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16), T, dt, query.device) if _S["kv_mode"] == "rep" else None
            if o is None: o = flash_attn_func(query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16)).to(dt)
        else:
            o = _steer(self.idx, query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16), T, dt, query.device)
        if o is None: return self.orig(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        o = o.flatten(2, 3); eo, io = o[:, :T], o[:, T:]
        eo = attn.to_add_out(eo); io = attn.to_out[0](io); io = attn.to_out[1](io)
        return io, eo

class _WrapSingle:
    def __init__(self, orig, idx): self.orig, self.idx = orig, idx
    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        T = _S["txt_len"]
        if _S["cfg"] is None or T is None or _S["qmask"] is None or attention_mask is not None or hidden_states.shape[0] != 1:
            return self.orig(attn, hidden_states, attention_mask, image_rotary_emb)
        hs = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp = torch.split(hs, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        query, key, value = qkv.chunk(3, dim=-1)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1))); key = attn.norm_k(key.unflatten(-1, (attn.heads, -1))); value = value.unflatten(-1, (attn.heads, -1))
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1); key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        dt = hidden_states.dtype
        if _S.get("kv_mode") is not None:
            key, value = _kv_apply(self.idx, key, value, T)
            o = _steer(self.idx, query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16), T, dt, query.device) if _S["kv_mode"] == "rep" else None
            if o is None: o = flash_attn_func(query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16)).to(dt)
        else:
            o = _steer(self.idx, query.to(torch.bfloat16), key.to(torch.bfloat16), value.to(torch.bfloat16), T, dt, query.device)
        if o is None: return self.orig(attn, hidden_states, attention_mask, image_rotary_emb)
        o = o.flatten(2, 3); mlp = attn.mlp_act_fn(mlp)
        return attn.to_out(torch.cat([o, mlp], dim=-1))

def _kv_forward(orig_fwd, a, kw):
    """kvedit: 一次 transformer 调用 = 源图前向 (缓存背景 K/V) + 编辑前向 (背景 K/V 用缓存). hidden_states = [噪声 N, 条件1 M0 (驱动帧=源图), 条件2 (ref)]."""
    hs = kw["hidden_states"]; N = _S["N"]; M = _S["M"]; sig = _S["t"]
    if M[0] != N or hs.shape[1] < 2 * N:
        if not _S.get("_kvwarn"): _S["_kvwarn"] = 1; print(f"[flux2_steer] kvedit OFF: 源图网格 M0={M[0]} != N={N}", flush=True)
        return orig_fwd(*a, **kw)
    if _S.get("kv_eps") is None:   # 首次调用 (σ≈1): 当前噪声 latent 即初始噪声 ε0
        _S["kv_eps"] = hs[:, :N].detach().clone(); _S["kv_src"] = hs[:, N:2 * N].detach().clone()
        print(f"[flux2_steer] kvedit: eps/src captured at sigma={sig:.4f}, bg tokens {int((~_S['qmask']).sum())}/{N}", flush=True)
    z = ((1 - sig) * _S["kv_src"].float() + sig * _S["kv_eps"].float()).to(hs.dtype)
    bg = ~_S["qmask"].to(hs.device)
    kw_r = dict(kw); h_r = hs.clone(); h_r[:, :N] = z; kw_r["hidden_states"] = h_r
    _S["kv_mode"] = "rec"; _S["kv_cache"] = {}
    try: orig_fwd(*a, **kw_r)
    finally: _S["kv_mode"] = None
    kw_e = dict(kw); h_e = hs.clone(); h_e[:, :N][:, bg] = z[:, bg]; kw_e["hidden_states"] = h_e
    _S["kv_mode"] = "rep"
    try: return orig_fwd(*a, **kw_e)
    finally: _S["kv_mode"] = None

def install(pipe):
    txt = os.environ.get("FLUX2_STEER", "").strip()
    if not txt: return False
    _S["cfg"] = parse_cfg(txt); tr = pipe.transformer
    nd = len(tr.transformer_blocks)
    _S["nblk"] = nd + len(tr.single_transformer_blocks)
    if txt.split(",")[1].strip() == "half":
        nb = nd + len(tr.single_transformer_blocks); _S["cfg"] = (_S["cfg"][0], set(range(nb // 2, nb)), _S["cfg"][2])
    for idx, blk in enumerate(tr.transformer_blocks): blk.attn.processor = _WrapDouble(blk.attn.processor, idx)
    for j, blk in enumerate(tr.single_transformer_blocks): blk.attn.processor = _WrapSingle(blk.attn.processor, nd + j)
    orig_fwd = tr.forward
    def fwd(*a, **kw):
        ehs = kw.get("encoder_hidden_states", a[1] if len(a) > 1 else None)
        _S["txt_len"] = int(ehs.shape[1]) if ehs is not None else None
        ts = kw.get("timestep")
        if ts is None:                      # pipeline 可能按位置传 timestep, 与 omnigen2_steer 同样兜底
            for x in a:
                if hasattr(x, "ndim") and x.ndim <= 1 and x.numel() >= 1 and getattr(x, "dtype", None) is not None \
                   and x.dtype.is_floating_point: ts = x; break
        if ts is not None:
            _S["t"] = float(ts.flatten()[0])   # sigma in (0,1]
            if os.environ.get("STEER_TDEBUG"): print(f"[flux2_steer] sigma={_S['t']:.4f}", flush=True)
        if _S["kv"].get("kvedit") and _S.get("qmask") is not None and ts is not None and "hidden_states" in kw and kw["hidden_states"].shape[0] == 1:
            return _kv_forward(orig_fwd, a, kw)
        return orig_fwd(*a, **kw)
    import functools, inspect; functools.update_wrapper(fwd, orig_fwd); fwd.__signature__ = inspect.signature(orig_fwd)
    tr.forward = fwd
    if _S["kv"].get("kvedit"):   # scheduler 每步后把背景 latent 复位到前向加噪的源图 (末步 σ=0 即源图 latent)
        sch = pipe.scheduler; orig_step = sch.step
        def step(*a, **kw):
            out = orig_step(*a, **kw)
            if _S.get("kv_src") is not None:
                sn = float(sch.sigmas[sch.step_index]); bg = ~_S["qmask"].to(_S["kv_src"].device)
                lat = out[0] if isinstance(out, tuple) else out.prev_sample
                z = ((1 - sn) * _S["kv_src"].float() + sn * _S["kv_eps"].float()).to(lat.dtype)
                lat[:, bg] = z[:, bg]
            return out
        sch.step = step
    print(f"[flux2_steer] installed: {nd} double + {len(tr.single_transformer_blocks)} single blocks, cfg={_S['cfg']} kv={_S['kv']}", flush=True); return True

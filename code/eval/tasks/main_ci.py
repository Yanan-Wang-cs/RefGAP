# -*- coding: utf-8 -*-
"""主表 (tab:main) 91 格的配对多向聚类 bootstrap 区间 (审稿意见: 主指标缺不确定性).
每格: 读两臂逐条值 -> 核对两臂均值与表格一致 -> 配对差 d_i (两臂都有的片段)
     -> 按任务的相关单元做多向聚类 bootstrap (各因子独立有放回重抽, 片段权重 = 其各单元被抽中次数之积, 统计量 = 加权配对均值)
     -> 95% 百分位区间; 同时给逐条 (忽略相关) bootstrap 作对照.
相关单元: 换头 = 主体身份 (id_dedup); 换脸 = FF++ 身份 (target 与 source 同一身份池, 一次重抽, 权重 m(t)m(s));
         换装 = 输入片段 × 参考服装 (两因子独立); 换背景 = 人物 × 场景参考 (两因子独立).
输出: maintab_ci/main_ci.json + 终端表. 用法: python main_ci.py [--B 10000]"""
import csv, json, glob, re, os, sys, collections, hashlib, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=10000); a = ap.parse_args()
R = os.environ["REFGAP_OUT"]; N = os.environ["REFGAP_OUT"]
BM = os.environ["REFGAP_DATA"] + "/benchmarks"; EV = os.environ["REFGAP_ROOT"] + "/eval"
TEX = N + "/paper/version1/sec/4_experiments.tex"; OUT = R + "/maintab_ci"
NAMES = ["JoyAI-Video-Edit", "Qwen-Image-Edit", "FLUX.2-klein", "FLUX.2-klein-base", "Wan-VACE", "LoomVideo", "OmniGen2"]
COLS = ["hs_repl", "hs_id", "hs_kpt", "hs_lpips", "fs_repl", "fs_id", "fs_retr", "fs_kpt", "fs_lpips", "to_dino", "to_lpips", "bg_dino", "bg_lpips"]

# ---------------- 表格解析 (与 audit_agg 同法; VACE 无 hs_repl)
def main_rows():
    s = open(TEX).read(); b = s.index("\\label{tab:main}"); s = s[s.rfind("\\begin{table*}", 0, b):b]; rows = {}
    for line in s.split("\n"):
        m = re.match(r"^([A-Za-z][^&]*?)\s*&", line)
        if not m or "makecell" not in line: continue
        cells = re.findall(r"\\makecell\{([^\\]+?)\$\\to\$([^\\$]+?(?:\\%)?)\\\\", line)
        v = [(float(x.replace("%", "")), float(y.replace("\\%", "").replace("%", ""))) for x, y in cells]
        if m.group(1).strip() == "Wan-VACE": v = [None] + v
        rows[m.group(1).strip()] = dict(zip(COLS, v))
    return rows
MR = main_rows()

# ---------------- 读取工具
def pc(path, key):
    o = {}
    for r in csv.DictReader(open(path)):
        v = r.get(key)
        if v not in ("", None, "nan", "None"): o[r["clip"]] = float(v)
    return o
def jdir(d, key):
    o = {}
    for f in glob.glob(d + "/*.json"):
        j = json.load(open(f)); v = j.get(key)
        if v not in (None, "None"): o[j["video"]] = float(v)
    return o
def first(*ps):
    for p in ps:
        if os.path.exists(p): return p
    raise FileNotFoundError(ps)

# ---------------- 相关单元
idm = json.load(open(EV + "/out/id_dedup/id_map.json")); TD = re.compile(r"\d+$")
def person_id(n):
    if n.startswith("Clip+"): p = n.split("+"); return "Clip+" + p[1] + "+" + (p[2] if len(p) > 2 else "P?")
    t = n.split("_"); h = "_".join(t[:2]) if len(t) >= 2 else n
    return (TD.sub("", h) or h) if h.startswith(("WDA_", "WRA_")) else h
def hs_units(n): p = person_id(n); return {"subj": [idm.get(p, p)]}
def fs_units(n): t, s = n.split("_"); return {"id": [t, s]}          # 同一身份池
PAIRS = json.load(open(BM + "/vivid_unpaired/pairs.json"))
def to_units(n): return {"clip": [n], "garment": [PAIRS.get(n, n)]}
def bg_person(n):
    if n.startswith("Clip+"): p = n.split("+"); return "+".join(p[1:3]) if len(p) >= 3 else n
    m = re.match(r"^(ID_\d+)_", n) or re.match(r"^([A-Z]+_[A-Za-z0-9]+)_", n)
    return m.group(1) if m else n.split("_")[0]
_sc = {}
def bg_scene(n):
    if n not in _sc:
        p = f"{BM}/bg_ds_static/ref/{n}.jpg"; _sc[n] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return _sc[n]
def bg_units(n): return {"person": [bg_person(n)], "scene": [bg_scene(n)]}

# ---------------- 各列数据源 -> (base dict, gap dict, units fn, scale)
IMG_HS = {"FLUX.2-klein": "klein_v3", "FLUX.2-klein-base": "kleinb_v3", "OmniGen2": "omnigen2_v3", "Qwen-Image-Edit": "qwen_v3_native"}
VID_HS = {"JoyAI-Video-Edit": (f"{R}/headswap/eval/joyai/base/vs_gt", f"{N}/eval/joyai_v3_c16/headswap/vs_gt"),
          "Wan-VACE": (f"{R}/headswap/eval/vace/base/vs_gt", f"{N}/eval/vace_v3/headswap/vs_gt"),
          "LoomVideo": (f"{R}/headswap/eval/loom_aligned/base", f"{R}/headswap/eval/loom_aligned/gap")}
def hs_csv(bk, arm, key):
    if bk in IMG_HS: return pc(f"{R}/headswap/eval/{IMG_HS[bk]}/{arm}_full/per_clip.csv", key)
    return pc(VID_HS[bk][0 if arm == "base" else 1] + "/per_clip.csv", key)
HSC = {}
for f in glob.glob(f"{R}/headswap/retrieval/hs_changed_*.json"):
    for d, v in json.load(open(f)).items():
        k = "/".join(d.rstrip("/").split("/")[-2:]); pcv = v.get("per_clip") or {}
        HSC[k] = {c: float(x["changed"]) for c, x in pcv.items() if x}
HS_REPL = {"FLUX.2-klein": "klein_v3", "FLUX.2-klein-base": "kleinb_v3", "OmniGen2": "omnigen2_v3", "Qwen-Image-Edit": "qwen_v3_native", "JoyAI-Video-Edit": "joyai_v3", "LoomVideo": "loom_v3"}
FACE = {"JoyAI-Video-Edit": "joyai_v3", "Qwen-Image-Edit": "qwen_native", "FLUX.2-klein": "klein_v3", "FLUX.2-klein-base": "kleinb_v3", "Wan-VACE": "vace_v3", "LoomVideo": "loom_v3", "OmniGen2": "omnigen2_v3"}
QK = {"JoyAI-Video-Edit": "joyai", "Qwen-Image-Edit": "qwen", "FLUX.2-klein": "klein", "FLUX.2-klein-base": "klein-base", "Wan-VACE": "vace", "LoomVideo": "loom", "OmniGen2": "omnigen2"}
FFQ = json.load(open(f"{R}/faceswap_crop/ffpp_quality.json"))
def fs_kpt(bk, arm):
    d = FACE[bk]; bare = d.replace("_v3", "")
    p = first(f"{R}/faceswap_crop/{bare}/scores/{arm}/mediapipe", f"{N}/faceswap_crop/{d}/scores/{arm}/mediapipe", f"{R}/faceswap_crop/{d}/scores/{arm}/mediapipe") \
        if arm == "base" else first(f"{N}/faceswap_crop/{d}/scores/{arm}/mediapipe", f"{R}/faceswap_crop/{d}/scores/{arm}/mediapipe")
    return jdir(p, "kpt_err_mean"), p
TO_VID = {"JoyAI-Video-Edit", "Wan-VACE", "LoomVideo"}
TO_DIR = {"JoyAI-Video-Edit": "joyai_v3", "Qwen-Image-Edit": "qwen_v3_native", "FLUX.2-klein": "klein_v3", "FLUX.2-klein-base": "kleinb_v3", "Wan-VACE": "vace_v3", "LoomVideo": "loom_v3", "OmniGen2": "omnigen2_v3"}
TK = {"JoyAI-Video-Edit": "joyai", "Wan-VACE": "vace", "LoomVideo": "loom"}
def to_dino(bk, arm):
    if bk == "JoyAI-Video-Edit":   # 主表 = 三臂公共 88 条视频口径
        V = f"{R}/tryon_xfer/joyai/video_eval"; c88 = {l.strip().replace(".mp4", "") for l in open(V + "/common88.txt") if l.strip()}
        e = json.load(open(V + "/eval_dino.json"))["video_eval/" + arm]; return {n: v for n, v in zip(e["names"], e["dino"]) if n in c88}
    elif bk in TO_VID: J = json.load(open(f"{N}/tryon_unpaired/{TO_DIR[bk]}/eval_dino_perclip.json"))
    elif bk == "Qwen-Image-Edit": J = json.load(open(f"{R}/tryon_mid/qwen_v3_native/eval_dino_mid.json"))
    else: J = json.load(open(f"{R}/tryon_mid/eval_dino_mid.json")); J = {k: v for k, v in J.items() if k.startswith(TO_DIR[bk] + "/")}
    k = [x for x in J if x.rstrip("/").endswith("/" + arm) or x == arm]
    k = [x for x in k if "c88" in x] or k
    e = J[k[0]]; return dict(zip(e["names"], e["dino"]))
def to_lpips(bk, arm):
    f = f"{OUT}/tryon_keep/{TK.get(bk, TO_DIR[bk])}.json"
    J = json.load(open(f)); k = [x for x in J if x.rstrip("/").endswith("/" + arm)][0]; return J[k]
# FLUX 两臂: base 用 09-22 修正提示词后重生成的 base_fix (旧 base 前 30 条提示词与 gap_fix 不一致)
BG = {"FLUX.2-klein": (f"{N}/bgswap5/klein_v3_srcin/eval_basefix_perclip.json", "gap_fix", "base_fix"), "FLUX.2-klein-base": (f"{N}/bgswap5/kleinb_v3_srcin/eval_basefix_perclip.json", "gap_fix", "base_fix"),
      "OmniGen2": (f"{N}/bgswap5/omnigen2_v3_srcin/eval150_perclip.json", "gap"), "Qwen-Image-Edit": (f"{N}/bgswap5/qwen_native/eval150_perclip.json", "gap"),
      "Wan-VACE": (f"{N}/bgswap4/vace_v3/eval150_perclip.json", "gap"), "LoomVideo": (f"{N}/bgswap4/loom_v3/eval150_perclip.json", "gap"), "JoyAI-Video-Edit": (f"{N}/bgswap4/joyai_v3/eval150_perclip.json", "gap")}
COMMON = set(json.load(open(f"{N}/bgswap4/joyai_v3/eval150_perclip.json"))["base"]["names"])
def bg(bk, arm, key):
    f, ga, *bb = BG[bk]; e = json.load(open(f))[(bb[0] if bb else "base") if arm == "base" else ga]
    return {n: v for n, v in zip(e["names"], e[key]) if n in COMMON}

def load(bk, col):
    """返回 (base, gap, units, 单位倍数, 均值口径): 口径 'arm' = 各臂自身均值 (表格口径), 'pair' = 配对"""
    if col == "hs_repl":
        if bk not in HS_REPL: return None
        d = HS_REPL[bk]; return HSC[d + "/base"], HSC[d + "/gap"], hs_units, 100
    if col in ("hs_id", "hs_kpt", "hs_lpips"):
        k = {"hs_id": "adaface_sim", "hs_kpt": "kpt_err", "hs_lpips": "lpips"}[col]
        return hs_csv(bk, "base", k), hs_csv(bk, "gap", k), hs_units, 1
    if col in ("fs_repl", "fs_retr"):
        P = json.load(open(f"{R}/faceswap_crop/{FACE[bk]}/eval_id_pairs.json")); o = []
        for arm in ("base", "gap"):
            if col == "fs_repl": o.append({k: 1.0 - v["is_target"] for k, v in P[arm].items() if v.get("sim") is not None})
            else: o.append({k: float(v["hit"]) if v.get("sim") is not None else 0.0 for k, v in P[arm].items()})
        return o[0], o[1], fs_units, 100
    if col == "fs_id":
        o = [{k: v["sim"] for k, v in json.load(open(f"{R}/faceswap_crop/idref/out/{QK[bk]}_{arm}.json"))[arm]["per"].items() if v.get("sim") is not None} for arm in ("base", "gap")]
        return o[0], o[1], fs_units, 1
    if col == "fs_kpt": return fs_kpt(bk, "base")[0], fs_kpt(bk, "gap")[0], fs_units, 1
    if col == "fs_lpips":
        q = FFQ[QK[bk]]; return {k: v[0] for k, v in q["base"]["per_clip"].items()}, {k: v[0] for k, v in q["gap"]["per_clip"].items()}, fs_units, 1
    if col == "to_dino": return to_dino(bk, "base"), to_dino(bk, "gap"), to_units, 1
    if col == "to_lpips":   # 限定到主表换装 DINO 的同一片段集 (VACE 输出目录里另有非主表片段)
        S = set(to_dino(bk, "base")) & set(to_dino(bk, "gap"))
        return ({k: v for k, v in to_lpips(bk, arm).items() if k in S} for arm in ("base", "gap")).__iter__().__next__(), \
               {k: v for k, v in to_lpips(bk, "gap").items() if k in S}, to_units, 1
    if col == "bg_dino": return bg(bk, "base", "dino"), bg(bk, "gap", "dino"), bg_units, 1
    if col == "bg_lpips": return bg(bk, "base", "keep_lpips"), bg(bk, "gap", "keep_lpips"), bg_units, 1

# ---------------- 多向聚类 bootstrap
def boot(keys, d, units, B, seed):
    rng = np.random.default_rng(seed); n = len(keys)
    fac = collections.defaultdict(list)                       # 因子 -> 每片段的单元索引列表
    for k in keys:
        for f, us in units(k).items(): fac[f].append(us)
    W = np.ones((B, n))
    info = {}
    for f, lst in fac.items():
        pool = sorted({u for us in lst for u in us}); ix = {u: i for i, u in enumerate(pool)}; info[f] = len(pool)
        C = rng.multinomial(len(pool), np.full(len(pool), 1.0 / len(pool)), size=B).astype(np.float64)
        for j, us in enumerate(lst):
            for u in us: W[:, j] *= C[:, ix[u]]
    s = W.sum(1); ok = s > 0
    stat = (W[ok] @ d) / s[ok]
    naive = d[rng.integers(0, n, size=(B, n))].mean(1)
    return np.percentile(stat, [2.5, 97.5]), np.percentile(naive, [2.5, 97.5]), info, int((~ok).sum())

res = {}; bad = []
print(f"{'backbone':18s} {'col':9s} {'n':>5s} {'table b→g':>14s} {'recomp b→g':>16s} {'Δpair':>8s} {'95% CI (clustered)':>20s} {'naive CI':>18s} units")
for bk in NAMES:
    for ci, col in enumerate(COLS):
        try: L = load(bk, col)
        except (FileNotFoundError, IndexError, KeyError) as ex: print(f"{bk:18s} {col:9s} MISSING {type(ex).__name__}: {ex}"[:200]); bad.append(f"{bk} {col}: missing"); continue
        if L is None: continue
        b, g, units, sc = L; keys = sorted(set(b) & set(g))
        d = np.array([g[k] - b[k] for k in keys]) * sc
        mb, mg = np.mean(list(b.values())) * sc, np.mean(list(g.values())) * sc
        t = MR[bk][col]
        # 表格核对: 换脸 ID 表格口径 = 配对集合; 其余 = 各臂均值
        if col == "fs_id": mb, mg = np.mean([b[k] for k in keys]) * sc, np.mean([g[k] for k in keys]) * sc
        tol = 0.5 if sc == 100 else 0.005
        okb = abs(round(mb, 0 if sc == 100 else 2) - t[0]) <= tol + 1e-9 and abs(round(mg, 0 if sc == 100 else 2) - t[1]) <= tol + 1e-9
        if not okb: bad.append(f"{bk} {col}: table {t} recomputed {mb:.4f}/{mg:.4f}")
        (lo, hi), (nlo, nhi), info, nz = boot(keys, d, units, a.B, seed=ci)
        res[f"{bk}|{col}"] = dict(n=len(keys), base=mb, gap=mg, delta=float(d.mean()), lo=float(lo), hi=float(hi), naive_lo=float(nlo), naive_hi=float(nhi), units=info, zero_w=nz, table=t)
        f = "{:+.1f}" if sc == 100 else "{:+.4f}"
        print(f"{bk:18s} {col:9s} {len(keys):5d} {str(t):>14s} {mb:7.3f}→{mg:7.3f} {f.format(d.mean()):>8s} [{f.format(lo)},{f.format(hi)}] [{f.format(nlo)},{f.format(nhi)}] {info}{' '+('OK' if okb else 'TABLE-MISMATCH')}")
os.makedirs(OUT, exist_ok=True); json.dump(res, open(OUT + "/main_ci.json", "w"), indent=1)
print("\nTABLE MISMATCHES:", len(bad)); [print(" -", x) for x in bad]

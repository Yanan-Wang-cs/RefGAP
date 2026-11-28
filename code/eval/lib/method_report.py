#!/usr/bin/env python3
"""Merge one method's four evaluation passes into a single report.

Reads what eval_method.sh produced:
    <out>/vs_gt/     the standard suite against the ground truth
    <out>/vs_input/  head/face similarity against the *input* head -> leakage
    <out>/region/    background / boundary / head split
    <out>/render_rate.json

and reports every metric twice: per clip, and per identity (average inside each
subject first, then across subjects). The per-identity column is the headline --
clips of one subject are not independent samples, and the corpus is unbalanced,
so the honest n for an interval is the number of subjects. The between-subject
standard deviation is reported next to it: it is what says how stable a method is
on people it has not seen.

Output: <out>/report.md and <out>/report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

# (label, direction, stage-dir, sub-dir, json key)
METRICS = [
    ("head_sim (to target)",  "up",   "vs_gt",    "headsim", "head_sim_mean"),
    ("face_sim AdaFace",      "up",   "vs_gt",    "face",    "adaface_sim_mean"),
    ("face_sim ArcFace",      "up",   "vs_gt",    "face",    "arcface_sim_mean"),
    ("expr_sim",              "up",   "vs_gt",    "mediapipe", "expr_sim_mean"),
    ("kpt_err",               "down", "vs_gt",    "mediapipe", "kpt_err_mean"),
    ("blink L1",              "down", "vs_gt",    "mediapipe", "blink_l1_mean"),
    ("mouth-open L1",         "down", "vs_gt",    "mediapipe", "mouth_l1_mean"),
    # PE 主报: **raw**。head-norm 会把每条 clip 各自的平均角度减掉, 而那个常数偏置占 raw 的
    # 74-76%(实测 ours 1.83/2.49, VACE 26.6/35.0)。head-norm 的理由是"换脸改变头部几何,
    # MediaPipe 的标准头拟合会读出常数角度偏差", 那个理由适用于**和输入视频比**; 这里是
    # 和 gt 比 —— gt 就是目标人物本身, 完美的方法常数偏置应当为 0, 所以那部分是真实误差。
    ("euler MSE raw",         "down", "vs_gt",    "mediapipe", "euler_mse_raw"),
    ("euler MSE head-norm",   "down", "vs_gt",    "mediapipe", "euler_mse_headnorm"),
    ("LPIPS",                 "down", "vs_gt",    "image",   "lpips_mean"),
    ("SSIM",                  "up",   "vs_gt",    "image",   "ssim_mean"),
    ("PSNR",                  "up",   "vs_gt",    "image",   "psnr_mean"),
    ("tLPIPS",                "down", "vs_gt",    "image",   "tlpips_mean"),
    ("IL head_sim (to input)", "down", "vs_input", "headsim", "head_sim_mean"),
    ("IL face_sim (to input)", "down", "vs_input", "face",    "adaface_sim_mean"),
]
REGION = [
    ("bg PSNR",       "up",   "background_psnr_mean"),
    ("bg LPIPS",      "down", "background_lpips_mean"),
    ("bg SSIM",       "up",   "background_ssim_mean"),
    ("boundary LPIPS", "down", "boundary_lpips_mean"),
    ("head LPIPS",    "down", "head_lpips_mean"),
    # 腾空区 = 源头减输出头, 旧发残影就出现在这里。它**不属于背景**(不能复制源),
    # 也不属于输出头 —— 单列才看得见"该删的头发删干净没有"。
    ("vacated LPIPS", "down", "vacated_lpips_mean"),
    ("vacated PSNR",  "up",   "vacated_psnr_mean"),
    ("head PSNR",     "up",   "head_psnr_mean"),
]


def collect(out: Path, stage: str, sub: str, key: str):
    d = out / stage / sub if stage else out / sub
    vals = {}
    if not d.is_dir():
        return vals
    for p in d.glob("*.json"):
        try:
            v = json.load(open(p)).get(key)
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals[p.stem] = float(v)
    return vals


def per_identity(vals, id_map):
    by = defaultdict(list)
    for name, v in vals.items():
        by[id_map.get(common.person_id(name), common.person_id(name))].append(v)
    m = np.array([np.mean(v) for v in by.values()])
    return (float(m.mean()), float(m.std(ddof=1)) if len(m) > 1 else 0.0, len(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-total", type=int, required=True)
    ap.add_argument("--id-map", default=None)
    args = ap.parse_args()
    out = Path(args.out_dir)

    id_map = {}
    if args.id_map and Path(args.id_map).exists():
        id_map = json.load(open(args.id_map))

    rr = {}
    if (out / "render_rate.json").exists():
        rr = json.load(open(out / "render_rate.json"))

    rows, report = [], {"method": args.method, "render": rr, "metrics": {}}
    for label, direction, stage, sub, key in METRICS:
        vals = collect(out, stage, sub, key)
        if not vals:
            continue
        mu_id, sd_id, n_id = per_identity(vals, id_map)
        arrow = "↑" if direction == "up" else "↓"
        rows.append((label, arrow, np.mean(list(vals.values())), mu_id, sd_id,
                     len(vals), n_id))
        report["metrics"][label] = dict(per_clip=float(np.mean(list(vals.values()))),
                                        per_id=mu_id, per_id_sd=sd_id,
                                        n_clips=len(vals), n_ids=n_id)
    for label, direction, key in REGION:
        vals = collect(out, "", "region", key)
        if not vals:
            continue
        mu_id, sd_id, n_id = per_identity(vals, id_map)
        arrow = "↑" if direction == "up" else "↓"
        rows.append((label, arrow, np.mean(list(vals.values())), mu_id, sd_id,
                     len(vals), n_id))
        report["metrics"][label] = dict(per_clip=float(np.mean(list(vals.values()))),
                                        per_id=mu_id, per_id_sd=sd_id,
                                        n_clips=len(vals), n_ids=n_id)

    # leakage margin, computed per clip on the intersection then aggregated
    tgt = collect(out, "vs_gt", "headsim", "head_sim_mean")
    src = collect(out, "vs_input", "headsim", "head_sim_mean")
    both = sorted(set(tgt) & set(src))
    if both:
        marg = {k: tgt[k] - src[k] for k in both}
        mu_id, sd_id, n_id = per_identity(marg, id_map)
        rows.append(("leakage margin", "↑", float(np.mean(list(marg.values()))),
                     mu_id, sd_id, len(marg), n_id))
        report["metrics"]["leakage margin"] = dict(
            per_clip=float(np.mean(list(marg.values()))), per_id=mu_id,
            per_id_sd=sd_id, n_clips=len(marg), n_ids=n_id)

    L = [f"# {args.method}", ""]
    if rr:
        # 计数而非百分比: 缺的都是方法自己失败的 clip, 读者要知道的是"几条没出来",
        # 百分比会把 1040 分母藏起来, 也让不同方法的失败规模不好直接相加比较。
        L += [f"**Render success: {rr['n_rendered']}/{rr['n_requested']}** — "
              f"missing {rr['n_missing']}, corrupt {rr['n_corrupt']}", ""]
    L += ["| metric | dir | per clip | per identity ± sd | n clips | n ids |",
          "|---|---|---|---|---|---|"]
    for label, arrow, pc, mu, sd, nc, ni in rows:
        prec = 2 if "PSNR" in label or "euler" in label else 4
        L.append(f"| {label} | {arrow} | {pc:.{prec}f} | **{mu:.{prec}f}** ± {sd:.{prec}f} "
                 f"| {nc} | {ni} |")
    L += ["", "Per-identity is the headline: clips of one subject are not independent, so the "
          "honest n is the number of subjects. IL rows are similarity to the *input* head "
          "(lower is better); the leakage margin is head_sim(to target) − head_sim(to input)."]
    (out / "report.md").write_text("\n".join(L))
    json.dump(report, open(out / "report.json", "w"), indent=2)
    print("\n".join(L))


if __name__ == "__main__":
    main()

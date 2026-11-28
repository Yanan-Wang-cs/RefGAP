#!/usr/bin/env python3
"""Aggregate the per-clip json of one comparison run into a table.

Reads, under <out-dir>/:
    face/<name>.json       adaface_sim_mean, arcface_sim_mean
    headsim/<name>.json    head_sim_mean
    mediapipe/<name>.json  expr_sim_mean, kpt_err_mean, blink_l1_mean,
                           mouth_l1_mean, euler_mse_headnorm, euler_mse_raw
    image/<name>.json      lpips_mean, ssim_mean, psnr_mean, tlpips_mean
    image/_fid.json        FID per subset bucket (all / Clip / ID / WDA / other)

Writes:
    <out-dir>/per_clip.csv    one row per clip, every metric
    <out-dir>/summary.json    overall + per-bucket means/medians + FID
    <out-dir>/summary.md      the same as a readable table

Clip-level metrics weight every CLIP equally (mean of per-clip means), matching
the old aggregate.py / aggregate_methods.py convention; FID is a set statistic
and comes straight from _fid.json.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

# (column, json key, source stage, direction)  -- order = report order
METRICS = [
    ("adaface_sim", "adaface_sim_mean", "face", "up"),
    ("arcface_sim", "arcface_sim_mean", "face", "up"),
    ("head_sim", "head_sim_mean", "headsim", "up"),
    ("expr_sim", "expr_sim_mean", "mediapipe", "up"),
    ("kpt_err", "kpt_err_mean", "mediapipe", "down"),
    ("blink_l1", "blink_l1_mean", "mediapipe", "down"),
    ("mouth_l1", "mouth_l1_mean", "mediapipe", "down"),
    ("euler_mse_headnorm", "euler_mse_headnorm", "mediapipe", "down"),
    ("euler_mse_raw", "euler_mse_raw", "mediapipe", "down"),
    ("lpips", "lpips_mean", "image", "down"),
    ("ssim", "ssim_mean", "image", "up"),
    ("psnr", "psnr_mean", "image", "up"),
    ("tlpips", "tlpips_mean", "image", "down"),
]

LABEL = {
    "adaface_sim": "face_sim AdaFace",
    "arcface_sim": "face_sim ArcFace",
    "head_sim": "head_sim (whole head ViT)",
    "expr_sim": "expr_sim (blendshape cos)",
    "kpt_err": "kpt_err (478 lmk / IOD)",
    "blink_l1": "blink L1",
    "mouth_l1": "mouth-open L1",
    "euler_mse_headnorm": "euler MSE head-norm (deg2)",
    "euler_mse_raw": "euler MSE raw (deg2)",
    "lpips": "LPIPS",
    "ssim": "SSIM",
    "psnr": "PSNR (dB)",
    "tlpips": "tLPIPS",
}
ARROW = {"up": "↑", "down": "↓"}


def collect(out_dir: Path):
    """{clip: {column: value}} over every stage's per-clip json."""
    rows: dict[str, dict] = {}
    for col, key, stage, _ in METRICS:
        d = out_dir / stage
        if not d.is_dir():
            continue
        for jp in sorted(d.glob("*.json")):
            if jp.stem.startswith("_"):
                continue
            try:
                obj = common.load_json(jp)
            except Exception as e:
                print(f"[warn] unreadable {jp}: {e}")
                continue
            r = rows.setdefault(obj.get("video", jp.stem), {})
            r.setdefault("n_frames", obj.get("n_frames"))
            r[col] = obj.get(key)
    return rows


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0, "mean": None, "median": None}
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a))}


def summarize(rows, clips):
    s = {"n_clips": len(clips)}
    for col, _, _, _ in METRICS:
        s[col] = stats([rows[c].get(col) for c in clips])
    return s


def fmt(v, col):
    if v is None:
        return "n/a"
    if col in ("psnr", "euler_mse_headnorm", "euler_mse_raw") or col.startswith("fid"):
        return f"{v:.3f}"
    return f"{v:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default=None, help="run name shown in the report")
    args = ap.parse_args()

    root = Path(args.out_dir)
    label = args.label or root.name
    rows = collect(root)
    if not rows:
        raise SystemExit(f"[error] no per-clip json under {root}")
    clips = sorted(rows)

    # ---- per-clip csv ----
    cols = ["clip", "bucket", "n_frames"] + [c for c, _, _, _ in METRICS]
    with open(root / "per_clip.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for c in clips:
            r = rows[c]
            w.writerow([c, common.fid_bucket(c), r.get("n_frames")] +
                       [r.get(k) for k, _, _, _ in METRICS])
    print(f"[info] wrote {root/'per_clip.csv'} ({len(clips)} clips)")

    # ---- summary ----
    fid = {}
    fp = root / "image" / "_fid.json"
    if fp.exists():
        fid = common.load_json(fp)

    buckets = {}
    for b in common.all_buckets():
        sel = clips if b == "all" else [c for c in clips
                                        if common.fid_bucket(c) == b]
        if not sel:
            continue
        buckets[b] = summarize(rows, sel)
        buckets[b]["fid"] = (fid.get(b) or {}).get("fid")
        buckets[b]["fid_frames"] = (fid.get(b) or {}).get("n_real_frames")

    summary = {"label": label, "out_dir": str(root), "buckets": buckets}
    common.save_json(root / "summary.json", summary)

    # ---- markdown ----
    L = []
    L.append(f"# metrics_compare — {label}\n")
    L.append(f"- clips scored: **{len(clips)}**")
    L.append(f"- per-clip values: `per_clip.csv`; machine-readable: `summary.json`\n")
    L.append("## Overall (all clips)\n")
    L.append("| metric | dir | mean | median | n_clips |")
    L.append("|---|---|---|---|---|")
    ov = buckets["all"]
    for col, _, _, d in METRICS:
        st = ov[col]
        L.append(f"| {LABEL[col]} | {ARROW[d]} | {fmt(st['mean'], col)} | "
                 f"{fmt(st['median'], col)} | {st['n']} |")
    L.append("")
    L.append("## FID by subset (clip-name prefix)\n")
    L.append("| subset | FID ↓ | clips | frames |")
    L.append("|---|---|---|---|")
    for b in common.all_buckets():
        if b not in buckets:
            continue
        d = buckets[b]
        note = ""
        if d.get("fid_frames") and d["fid_frames"] < 2048:
            note = " ⚠ <2048 frames"
        L.append(f"| {b} | {fmt(d.get('fid'), 'fid')}{note} | "
                 f"{d['n_clips']} | {d.get('fid_frames') or '-'} |")
    L.append("")
    L.append("FID is comparable across methods *within* a subset, never across "
             "subsets (small-sample bias grows as the frame count falls).\n")

    other = [b for b in buckets if b != "all"]
    if len(other) > 1:
        L.append("## Clip metrics by subset (mean)\n")
        head = "| metric | " + " | ".join(other) + " |"
        L.append(head)
        L.append("|---" * (len(other) + 1) + "|")
        for col, _, _, d in METRICS:
            cells = [fmt(buckets[b][col]["mean"], col) for b in other]
            L.append(f"| {LABEL[col]} {ARROW[d]} | " + " | ".join(cells) + " |")
        L.append("")

    (root / "summary.md").write_text("\n".join(L))
    print(f"[info] wrote {root/'summary.md'}")
    print("\n".join(L))


if __name__ == "__main__":
    main()

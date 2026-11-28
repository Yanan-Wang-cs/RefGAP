#!/usr/bin/env python3
"""Merge the per-shard Inception statistics written by eval_image.py into one
per-bucket FID.

Summing the sufficient statistics (feature sum, feature covariance sum, count)
across shards is exact -- it gives the same answer a single unsharded run would,
which is why the shards store statistics rather than per-shard FID values (FIDs
are not averageable).

The final step (a 2048x2048 non-symmetric eigendecomposition per bucket) is slow
on CPU -- minutes, and it will happily eat every core of a login node. Pass
--device 0 to do it on a GPU instead; that is what metrics_compare.sh does.

Usage: python merge_fid.py --out-dir <dir containing image/_fid_parts/> [--device 0]
Writes <out-dir>/image/_fid.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
from eval_image import finalize_fid  # noqa: E402

TENSOR_KEYS = ("real_sum", "real_cov_sum", "fake_sum", "fake_cov_sum")


def merge_one(out_dir: Path, device: str = "cpu"):
    part_dir = out_dir / "image" / "_fid_parts"
    parts = sorted(part_dir.glob("shard*.pt"))
    if not parts:
        print(f"[warn] no shard parts under {part_dir}")
        return
    acc = {}
    for p in parts:
        states = torch.load(p, map_location="cpu")
        for b, st in states.items():
            a = acc.setdefault(b, None)
            if a is None:
                acc[b] = {k: (st[k].double() if k in TENSOR_KEYS else st[k])
                          for k in st}
                acc[b]["real_n"] = torch.as_tensor(st["real_n"]).clone()
                acc[b]["fake_n"] = torch.as_tensor(st["fake_n"]).clone()
            else:
                for k in TENSOR_KEYS:
                    a[k] = a[k] + st[k].double()
                a["real_n"] = a["real_n"] + torch.as_tensor(st["real_n"])
                a["fake_n"] = a["fake_n"] + torch.as_tensor(st["fake_n"])
                a["n_clips"] = a["n_clips"] + st["n_clips"]

    out = {}
    for b in common.all_buckets():
        if b not in acc:
            continue
        st = acc[b]
        if device != "cpu":
            st = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in st.items()}
        out[b] = {"fid": finalize_fid(st), "n_clips": st["n_clips"],
                  "n_real_frames": int(st["real_n"]),
                  "n_fake_frames": int(st["fake_n"]),
                  "n_shards": len(parts)}
    common.save_json(out_dir / "image" / "_fid.json", out)
    for b, d in out.items():
        v = d["fid"]
        print(f"[fid] {b:<6} {'n/a' if v is None else f'{v:8.3f}'}  "
              f"clips={d['n_clips']:<5} frames={d['n_real_frames']}")
    print(f"[done] -> {out_dir}/image/_fid.json ({len(parts)} shards)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", nargs="+", required=True)
    ap.add_argument("--device", default="cpu",
                    help="'cpu' or a cuda id; the eigendecomposition is far "
                         "faster on GPU")
    args = ap.parse_args()
    dev = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    for d in args.out_dir:
        merge_one(Path(d), dev)

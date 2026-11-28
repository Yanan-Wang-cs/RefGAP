#!/usr/bin/env python3
"""Shared helpers for the gt_frames-vs-inpaint comparison tools.

Both `eval_adaface.py` (face similarity) and `eval_emoca.py` (expression
similarity + landmark error) import from here so the video pairing, frame
reading, sharding and JSON output layout stay identical.

Directory contract (under .../human_check):
    <split>/gt_frames/<name>.mp4   ground-truth clip
    <split>/inpaint/<name>.mp4     inpainted clip (same file name)
    compare/<split>/adaface/<name>.json   <- written by eval_adaface.py
    compare/<split>/emoca/<name>.json      <- written by eval_emoca.py
    compare/<split>/per_video.csv          <- written by aggregate.py
    compare/summary.json                   <- written by aggregate.py
"""
from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")

# The human_check root is the parent of this file's directory (eval/..).
HUMAN_CHECK_ROOT = Path(__file__).resolve().parent.parent
COMPARE_ROOT = HUMAN_CHECK_ROOT / "compare"


def list_pairs(split: str):
    """Return sorted [(name, gt_path, inpaint_path), ...] for a split.

    Only clips that exist in BOTH gt_frames/ and inpaint/ are returned;
    a warning is printed for any clip missing its counterpart.
    """
    split_dir = HUMAN_CHECK_ROOT / split
    gt_dir = split_dir / "gt_frames"
    ip_dir = split_dir / "inpaint"
    if not gt_dir.is_dir() or not ip_dir.is_dir():
        raise FileNotFoundError(f"missing gt_frames/ or inpaint/ under {split_dir}")

    pairs = []
    for gt in sorted(gt_dir.iterdir()):
        if gt.suffix.lower() not in VIDEO_EXTS:
            continue
        ip = ip_dir / gt.name
        if not ip.exists():
            print(f"[warn] no inpaint counterpart for {gt.name}, skipping")
            continue
        pairs.append((gt.stem, gt, ip))
    return pairs


def list_pairs_dirs(gt_dir, inpaint_dir):
    """Like list_pairs but for arbitrary dirs; iterates the (smaller) inpaint dir.

    Returns sorted [(name, gt_path, inpaint_path), ...] for every inpaint clip
    that has a same-named gt clip. Used to screen a full dataset split that
    lives outside the human_check tree (e.g. train/new_inpaint vs train/gt_frames).
    """
    gt_dir, inpaint_dir = Path(gt_dir), Path(inpaint_dir)
    if not gt_dir.is_dir() or not inpaint_dir.is_dir():
        raise FileNotFoundError(f"missing {gt_dir} or {inpaint_dir}")
    pairs = []
    for ip in sorted(inpaint_dir.iterdir()):
        if ip.suffix.lower() not in VIDEO_EXTS:
            continue
        gt = gt_dir / ip.name
        if not gt.exists():
            print(f"[warn] no gt_frames counterpart for {ip.name}, skipping")
            continue
        pairs.append((ip.stem, gt, ip))
    return pairs


def shard(items, num_shards: int, shard_index: int):
    """Round-robin slice so each worker/GPU gets a disjoint subset."""
    if num_shards <= 1:
        return items
    return items[shard_index::num_shards]


def read_frames(video: Path):
    """Read an entire clip into a list of RGB uint8 HxWx3 arrays."""
    frames = []
    reader = imageio.get_reader(str(video))
    try:
        for frame in reader:
            frames.append(np.ascontiguousarray(frame))
    finally:
        reader.close()
    return frames


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (0 if either is degenerate)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def out_path(split: str, kind: str, name: str) -> Path:
    """compare/<split>/<kind>/<name>.json (parent dirs created)."""
    p = COMPARE_ROOT / split / kind / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out_path_root(root, kind: str, name: str) -> Path:
    """<root>/<kind>/<name>.json (parent dirs created); for custom out dirs."""
    p = Path(root) / kind / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def nanmean(values) -> float:
    """Mean over the non-None entries; None when the list is empty."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))

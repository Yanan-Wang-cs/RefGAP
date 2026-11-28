#!/usr/bin/env python3
"""Shared helpers for the unified directswap evaluation suite.

Merges the two previous helper sets (`data/human_check/eval/common.py` and the
ad-hoc bits scattered through `train/compare_method/eval/`) into one module that
every evaluator here imports, so pairing / frame reading / sharding / JSON
layout stay identical across metrics.

Directory contract (all evaluators):
    --gt-dir      <dir>/<name>.mp4   reference clips (ground truth)
    --pred-dir    <dir>/<name>.mp4   clips being scored (same file name)
    --out-dir     <dir>/<stage>/<name>.json

Both --gt-dir/--pred-dir may also be a single video file; then exactly one pair
is scored and the pair name is the predicted file's stem.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")

HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parent                       # .../directswap/eval
WEIGHTS = Path(os.environ.get("REFGAP_WEIGHTS", str(EVAL_ROOT / "weights")))

# --------------------------------------------------------------------------- #
# FID subsets: the clip names carry their source corpus as a prefix.
#   Clip+<youtube-id>...             in-the-wild youtube clips
#   ID_<n>_...                       studio captures
#   WDA_ / WRA_ / RD_Radio_ ...      VFHQ (all three are the same corpus, so they
#                                    are pooled into one bucket named WDA)
# Anything unrecognised lands in "other" so nothing silently vanishes.
# --------------------------------------------------------------------------- #
FID_BUCKETS = ("Clip", "ID", "WDA")
FID_OTHER = "other"
_VFHQ_PREFIXES = ("WDA", "WRA", "RD")


def fid_bucket(name: str) -> str:
    if name.startswith(_VFHQ_PREFIXES):
        return "WDA"
    if name.startswith("Clip"):
        return "Clip"
    if name.startswith("ID"):
        return "ID"
    return FID_OTHER


def all_buckets():
    return ("all",) + FID_BUCKETS + (FID_OTHER,)


# --------------------------------------------------------------------------- #
# Person identity, for building ID-disjoint train / val / test splits.
#
#   Clip+<youtube-id>+P<k>+C<k>+F<range>_clip_N   ->  Clip+<youtube-id>+P<k>
#       the youtube id alone is NOT the person: one video can hold several
#       people, and P0 / P1 are exactly that distinction.
#   WDA_BobbyScott_000_clip_1 / RD_Radio13_000_clip_1 / ID_9_blinks_L_14
#       ->  first two underscore tokens (WDA_BobbyScott, RD_Radio13, ID_9)
#   For WDA_/WRA_ a trailing digit on the NAME is dropped: WDA_AmyKlobuchar0 and
#       WDA_AmyKlobuchar1 are two sessions of one senator (neither appears
#       without the digit), and treating them as two identities would leak that
#       person across splits. RD_Radio<N> is the opposite case -- the number IS
#       the speaker -- so RD_ and ID_ keep theirs.
# --------------------------------------------------------------------------- #
_TRAILING_DIGITS = re.compile(r"\d+$")


def person_id(name: str) -> str:
    if name.startswith("Clip+"):
        p = name.split("+")
        return "Clip+" + p[1] + "+" + (p[2] if len(p) > 2 else "P?")
    t = name.split("_")
    head = "_".join(t[:2]) if len(t) >= 2 else name
    if head.startswith(("WDA_", "WRA_")):
        return _TRAILING_DIGITS.sub("", head) or head
    return head


def read_list(path):
    """Clip names from a txt (one per line); any file extension is stripped."""
    out = []
    for line in open(path):
        s = line.strip()
        if not s:
            continue
        suf = Path(s).suffix.lower()
        out.append(s[: -len(suf)] if suf in VIDEO_EXTS + (".jpg", ".png", ".jpeg") else s)
    return out


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def list_pairs_dirs(gt_dir, pred_dir, name_list=None):
    """Return sorted [(name, gt_path, pred_path), ...].

    Iterates the (usually smaller) pred side and keeps clips that have a
    same-named gt counterpart. If `name_list` is given (path to a txt with one
    clip name per line, extension ignored) the result is restricted to it.
    Single-file mode: if both paths are files, the one pair is returned.
    """
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)

    if gt_dir.is_file() and pred_dir.is_file():
        return [(pred_dir.stem, gt_dir, pred_dir)]
    if gt_dir.is_file() or pred_dir.is_file():
        raise SystemExit("[error] gt and pred must both be files or both be dirs: "
                         f"{gt_dir} / {pred_dir}")
    if not gt_dir.is_dir() or not pred_dir.is_dir():
        raise FileNotFoundError(f"missing {gt_dir} or {pred_dir}")

    pairs = []
    for pred in sorted(pred_dir.iterdir()):
        if pred.suffix.lower() not in VIDEO_EXTS:
            continue
        gt = gt_dir / pred.name
        if not gt.exists():
            print(f"[warn] no gt counterpart for {pred.name}, skipping")
            continue
        pairs.append((pred.stem, gt, pred))

    if name_list:
        def stem(s):   # only strip a real video extension; clip names may hold dots
            return s[: -len(Path(s).suffix)] if Path(s).suffix.lower() in VIDEO_EXTS else s
        keep = {stem(l.strip()) for l in open(name_list) if l.strip()}
        n0 = len(pairs)
        pairs = [p for p in pairs if p[0] in keep]
        print(f"[info] --list {name_list}: {len(pairs)}/{n0} pair(s) kept")
    return pairs


def shard(items, num_shards: int, shard_index: int):
    """Round-robin slice so each worker/GPU gets a disjoint subset."""
    if num_shards <= 1:
        return items
    return items[shard_index::num_shards]


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def read_frames(video, max_frames: int = 0, stride: int = 1):
    """Read a clip into a list of RGB uint8 HxWx3 arrays.

    max_frames 0 = all. `stride` keeps every Nth frame (both streams of a pair
    must use the same stride, or they stop being frame-aligned).
    """
    frames = []
    reader = imageio.get_reader(str(video))
    try:
        for i, frame in enumerate(reader):
            if max_frames and i >= max_frames:
                break
            if stride > 1 and i % stride:
                continue
            frames.append(np.ascontiguousarray(frame))
    finally:
        reader.close()
    return frames


# --------------------------------------------------------------------------- #
# Frame alignment between a prediction and its ground truth
# --------------------------------------------------------------------------- #
#
# A method that emits fewer frames than the ground truth is NOT simply showing
# the first n of them. Our generator loads video through VaceVideoProcessor,
# whose `_get_frameid_bbox_adjust_last` resamples the *whole clip duration* into
# `of` frames before the first `frame_num` are taken:
#
#     of_latent = min((N - 1) // 4 + 1, seq_len // area_z)      # 512^2: 21504/1024 = 21
#     of        = (of_latent - 1) * 4 + 1                       # 121 frames -> 81
#     t_k       = k * duration / (of - 1),  duration = (N - 0.5) / fps
#     frame_ids = floor(t_k * fps) = floor(k * (N - 0.5) / (of - 1))
#
# So for a 121-frame ground truth the 17 generated frames correspond to source
# frames 0, 1, 3, 4, 6, 7, ... - a stride of ~1.5, verified empirically against
# ours_dit_14k by nearest-neighbour search (slope 1.50 on every clip tested).
# Comparing them index-to-index costs ~2.0 dB PSNR (20/20 clips improved when
# corrected), which is a systematic penalty, not noise.
#
# Clips at or under the cap are unaffected: N=77 gives of=77 and the mapping is
# the identity.
GT_MAP_DEFAULT = os.environ.get("GT_FRAME_MAP", "index")


def loader_frame_ids(n_gt: int, n_pred: int, seq_len: int = 21504,
                     area_z: int = 1024):
    """Ground-truth indices that a `n_pred`-frame generation actually covers."""
    of_lat = min((n_gt - 1) // 4 + 1, max(1, seq_len // area_z))
    of = (of_lat - 1) * 4 + 1
    if of <= 1:
        return list(range(min(n_pred, n_gt)))
    step = (n_gt - 0.5) / (of - 1)
    return [min(n_gt - 1, int(k * step)) for k in range(min(n_pred, of))]


def align_pair(gt_frames, pred_frames, mode: str = None):
    """Return (gt, pred) frame lists that actually correspond to each other.

    mode 'index' (default) keeps the historical behaviour - truncate both to the
    shorter one. mode 'loader' maps a short prediction back onto the ground-truth
    frames the generator sampled; use it for anything produced by our own test
    path at a reduced --frame_num. Equal-length pairs are untouched either way.
    """
    mode = mode or GT_MAP_DEFAULT
    ng, np_ = len(gt_frames), len(pred_frames)
    if mode != "loader" or np_ >= ng:
        n = min(ng, np_)
        return gt_frames[:n], pred_frames[:n]
    ids = loader_frame_ids(ng, np_)
    return [gt_frames[i] for i in ids], pred_frames[:len(ids)]


def out_path_root(root, stage: str, name: str) -> Path:
    """<root>/<stage>/<name>.json (parent dirs created)."""
    p = Path(root) / stage / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Math
# --------------------------------------------------------------------------- #
def l2norm(a: np.ndarray) -> np.ndarray:
    """Unit-length copy of a vector (unchanged if degenerate), float32."""
    a = np.asarray(a, np.float32)
    n = float(np.linalg.norm(a))
    return a if n == 0.0 else a / n


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors (0 if either is degenerate)."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def nanmean(values):
    """Mean over the non-None entries; None when nothing is left."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))

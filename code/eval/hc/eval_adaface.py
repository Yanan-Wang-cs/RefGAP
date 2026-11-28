#!/usr/bin/env python3
"""Per-frame face similarity between gt_frames and inpaint clips, via AdaFace.

For every (gt, inpaint) clip pair in a split:
  1. read both clips frame-by-frame (they are frame-aligned, same length),
  2. detect + 5-point align the largest face in each frame to a 112x112 crop
     (insightface / ArcFace alignment),
  3. embed both crops with an AdaFace backbone,
  4. record the cosine similarity of the two embeddings for that frame.

Output: compare/<split>/adaface/<name>.json
    {
      "video": name, "n_frames": N, "n_valid": M,
      "face_sim_mean": <mean over frames where a face was found in BOTH>,
      "frames": [{"idx": i, "face_sim": s_or_null, "reason": ...}, ...]
    }

Sharding (one worker per GPU): --num-shards / --shard-index / --device, same
convention as tools/face_track/face_track.py.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

import common

HERE = Path(__file__).resolve().parent
# AdaFace's `net.py` (model architectures) is vendored by setup_adaface.sh.
ADAFACE_REPO = Path(os.environ.get("ADAFACE_REPO", str(HERE.parent.parent / "third_party" / "AdaFace")))


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_adaface(arch: str, ckpt: Path, device: str):
    """Build an AdaFace backbone and load a .ckpt (PyTorch-Lightning) into it.

    Mirrors AdaFace's official inference.py load_pretrained_model().
    """
    if not ADAFACE_REPO.exists():
        sys.exit(f"[error] AdaFace repo not found at {ADAFACE_REPO}; run setup_adaface.sh")
    sys.path.insert(0, str(ADAFACE_REPO))
    import net  # from the cloned AdaFace repo

    model = net.build_model(arch)
    state = torch.load(str(ckpt), map_location="cpu")
    sd = state["state_dict"] if "state_dict" in state else state
    # keys look like "model.body.0...."; keep only the backbone, strip "model.".
    backbone = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    if not backbone:  # some checkpoints are already bare backbones
        backbone = sd
    model.load_state_dict(backbone)
    model.eval().to(device)
    return model


def make_detector(det_gpu: int, det_size: int):
    """insightface FaceAnalysis for detection + 5 keypoints (BGR in, BGR crop)."""
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=det_gpu, det_size=(det_size, det_size))
    return app


# --------------------------------------------------------------------------- #
# Per-frame embedding
# --------------------------------------------------------------------------- #
def largest_face_kps(app, rgb: np.ndarray):
    """Return the 5x2 keypoints of the biggest detected face, or None."""
    bgr = rgb[:, :, ::-1]  # insightface expects BGR
    faces = app.get(bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return face.kps


def embed(model, app, rgb: np.ndarray, device: str):
    """Detect+align+embed the main face in an RGB frame. Returns (vec | None)."""
    from insightface.utils import face_align

    kps = largest_face_kps(app, rgb)
    if kps is None:
        return None
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    aligned = face_align.norm_crop(bgr, kps, image_size=112)  # 112x112 BGR
    # AdaFace input: BGR, scaled to [-1, 1], CHW.
    t = ((aligned.astype(np.float32) / 255.0) - 0.5) / 0.5
    t = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat, _ = model(t)
    return feat.squeeze(0).cpu().numpy()


def read_frames_limit(video, max_frames=0):
    """Read frames as RGB uint8; stop after max_frames (0 == read all)."""
    if not max_frames or max_frames <= 0:
        return common.read_frames(video)
    import imageio.v2 as imageio
    frames = []
    reader = imageio.get_reader(str(video))
    try:
        for i, frame in enumerate(reader):
            if i >= max_frames:
                break
            frames.append(np.ascontiguousarray(frame))
    finally:
        reader.close()
    return frames


def process_pair(model, app, name, gt, ip, device, max_frames=0):
    gt_frames = read_frames_limit(gt, max_frames)
    ip_frames = read_frames_limit(ip, max_frames)
    n = min(len(gt_frames), len(ip_frames))
    frames_out = []
    sims = []
    for i in range(n):
        eg = embed(model, app, gt_frames[i], device)
        ei = embed(model, app, ip_frames[i], device)
        if eg is None or ei is None:
            reason = "no_face_gt" if eg is None else "no_face_inpaint"
            frames_out.append({"idx": i, "face_sim": None, "reason": reason})
            continue
        s = common.cosine(eg, ei)
        sims.append(s)
        frames_out.append({"idx": i, "face_sim": s})
    return {
        "video": name,
        "n_frames": n,
        "n_valid": len(sims),
        "face_sim_mean": common.nanmean(sims),
        "frames": frames_out,
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    # Custom-dir mode: point at any gt/inpaint dirs and an output root, instead
    # of the human_check/<split> convention (used by the train screening run).
    ap.add_argument("--gt-dir", default=None)
    ap.add_argument("--inpaint-dir", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="output root for custom-dir mode (writes <out-dir>/adaface/*.json)")
    ap.add_argument("--arch", default="ir_50",
                    help="AdaFace backbone matching the checkpoint (ir_50 / ir_101)")
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("REFGAP_WEIGHTS", str(HERE / "weights")), "adaface_ir50_ms1mv2.ckpt"))
    ap.add_argument("--device", default="0", help="cuda id (e.g. '0') or 'cpu'")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute even if the output json already exists")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="only score the first N frames per clip (0 = all frames)")
    args = ap.parse_args()

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    det_gpu = -1 if args.device == "cpu" else int(args.device)

    print(f"[info] arch={args.arch} ckpt={args.ckpt} device={device}")
    model = load_adaface(args.arch, Path(args.ckpt), device)
    app = make_detector(det_gpu, args.det_size)

    # jobs: list of (label, pairs, dst_dir_fn(name)) covering both modes.
    if args.gt_dir and args.inpaint_dir and args.out_dir:
        jobs = [(args.inpaint_dir, common.list_pairs_dirs(args.gt_dir, args.inpaint_dir),
                 lambda name: common.out_path_root(args.out_dir, "adaface", name))]
    else:
        jobs = [(s, common.list_pairs(s),
                 lambda name, s=s: common.out_path(s, "adaface", name)) for s in args.splits]

    for label, all_pairs, dst_fn in jobs:
        pairs = common.shard(all_pairs, args.num_shards, args.shard_index)
        print(f"[info] {label} shard {args.shard_index}/{args.num_shards}: "
              f"{len(pairs)} clip(s)")
        for vi, (name, gt, ip) in enumerate(pairs, 1):
            dst = dst_fn(name)
            if dst.exists() and not args.overwrite:
                print(f"  [{vi}/{len(pairs)}] {name}: exists, skip")
                continue
            try:
                res = process_pair(model, app, name, gt, ip, device, args.max_frames)
            except Exception as e:
                print(f"  [{vi}/{len(pairs)}] {name}: FAILED {e}")
                continue
            common.save_json(dst, res)
            m = res["face_sim_mean"]
            print(f"  [{vi}/{len(pairs)}] {name}: face_sim_mean="
                  f"{m:.4f}" if m is not None else f"  [{vi}/{len(pairs)}] {name}: no valid frames")

    print("[done] adaface")


if __name__ == "__main__":
    main()

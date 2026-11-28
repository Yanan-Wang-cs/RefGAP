#!/usr/bin/env python3
"""Per-frame WHOLE-HEAD similarity, via the ViT head-appearance model
(Head-Similarity-Modeling, "beyond face recognition").

Face recognition embeddings deliberately discard hair, ears and head shape;
head_sim keeps them, so it is the metric that notices a swap that got the face
right and the head wrong. For each (gt, pred) clip pair:
  1. read both clips frame-by-frame (frame-aligned; the shorter one wins),
  2. detect the largest face (insightface), EXPAND its box to a whole-head crop
     (~2.3x the face box, shifted up to include hair/forehead/ears), resize 112,
  3. embed both crops with the ViT (branch embedding `emb_branch`),
  4. cosine similarity per frame; mean over valid frames.

Output: <out-dir>/headsim/<name>.json with head_sim_mean (higher is better).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "third_party"))
import common  # noqa: E402
from vit_2_cls import VisionTransformer  # noqa: E402


def build_model():
    return VisionTransformer(
        img_size=112, patch_size=8, num_classes=512, embed_dim=512, depth=24,
        mlp_ratio=3, num_heads=16, drop_path_rate=0.1, norm_layer="ln", mask_ratio=0)


def load_ckpt(model, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    new = {}
    for k, v in sd.items():
        nk = k
        for pre in ("model.", "net.", "module."):
            if nk.startswith(pre):
                nk = nk[len(pre):]
                break
        if nk.startswith("head."):
            continue
        new[nk] = v
    res = model.load_state_dict(new, strict=False)
    print(f"[headsim] load ckpt: missing={len(res.missing_keys)} "
          f"unexpected={len(res.unexpected_keys)}", flush=True)


def make_detector(det_gpu: int, det_size: int):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=det_gpu, det_size=(det_size, det_size))
    return app


def largest_bbox(app, rgb: np.ndarray):
    faces = app.get(np.ascontiguousarray(rgb[:, :, ::-1]))  # insightface wants BGR
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return f.bbox  # [x1,y1,x2,y2]


def head_crop(rgb: np.ndarray, bbox, out=112):
    """Expand the face bbox to a square whole-head crop (hair/forehead/ears)."""
    x1, y1, x2, y2 = bbox
    fw, fh = (x2 - x1), (y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0 - 0.20 * fh          # shift up: head extends above face
    half = max(fw, fh) * 1.15                 # ~2.3x face box -> whole head
    pad = int(np.ceil(half)) + 1
    img = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    cxp, cyp = cx + pad, cy + pad
    bx1, by1 = int(round(cxp - half)), int(round(cyp - half))
    bx2, by2 = int(round(cxp + half)), int(round(cyp + half))
    crop = img[by1:by2, bx1:bx2]
    return cv2.resize(crop, (out, out), interpolation=cv2.INTER_AREA)  # RGB uint8


@torch.no_grad()
def embed(model, app, rgb: np.ndarray, device: str):
    bbox = largest_bbox(app, rgb)
    if bbox is None:
        return None
    crop = head_crop(rgb, bbox)                       # 112x112 RGB uint8
    t = ((crop.astype(np.float32) / 255.0) - 0.5) / 0.5
    t = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(device)
    out = model(t)
    emb = out[2] if isinstance(out, (tuple, list)) and len(out) >= 5 else out  # emb_branch
    emb = F.normalize(emb.float(), dim=1)
    return emb.squeeze(0).cpu().numpy()


def process_pair(model, app, name, gt, pred, device, max_frames=0, stride=1,
                 gt_frame_map=None):
    gt_f = common.read_frames(gt, max_frames, stride)
    pr_f = common.read_frames(pred, max_frames, stride)
    gt_f, pr_f = common.align_pair(gt_f, pr_f, gt_frame_map)
    n = min(len(gt_f), len(pr_f))
    sims, frames_out = [], []
    for i in range(n):
        eg = embed(model, app, gt_f[i], device)
        ep = embed(model, app, pr_f[i], device)
        if eg is None or ep is None:
            frames_out.append({"idx": i, "head_sim": None,
                               "reason": "no_face_gt" if eg is None else "no_face_pred"})
            continue
        s = common.cosine(eg, ep)
        sims.append(s)
        frames_out.append({"idx": i, "head_sim": s})
    return {"video": name, "n_frames": n, "n_valid": len(sims),
            "head_sim_mean": common.nanmean(sims), "frames": frames_out}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="writes <out-dir>/headsim/*.json")
    ap.add_argument("--list", default=None)
    ap.add_argument("--ckpt", default=str(common.WEIGHTS / "headsim_vit2cls.ckpt"))
    ap.add_argument("--device", default="0", help="cuda id or 'cpu'")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="score every Nth frame (identity/appearance metrics barely move\n"
                         "with N=4 and cost a quarter as much; pixel and temporal\n"
                         "metrics should stay at 1)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--gt-frame-map", default=None,
                   choices=["index", "loader"],
                   help="how to pair a SHORT prediction with a longer gt. index=truncate\n"
                        "both to the shorter (historical). loader=map onto the gt frames\n"
                        "our generator actually sampled -- use for our own reduced\n"
                        "--frame_num runs. Default from $GT_FRAME_MAP, else index")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
    det_gpu = -1 if args.device == "cpu" else int(args.device)
    print(f"[headsim] ckpt={args.ckpt} device={device}", flush=True)
    model = build_model()
    load_ckpt(model, args.ckpt)
    model.eval().to(device)
    app = make_detector(det_gpu, args.det_size)

    all_pairs = common.list_pairs_dirs(args.gt_dir, args.pred_dir, args.list)
    pairs = common.shard(all_pairs, args.num_shards, args.shard_index)
    print(f"[headsim] shard {args.shard_index}/{args.num_shards}: {len(pairs)} clip(s)",
          flush=True)
    for vi, (name, gt, pred) in enumerate(pairs, 1):
        dst = common.out_path_root(args.out_dir, "headsim", name)
        if dst.exists() and not args.overwrite:
            continue
        try:
            res = process_pair(model, app, name, gt, pred, device,
                               args.max_frames, args.frame_stride,
                               args.gt_frame_map)
        except Exception as e:
            print(f"  [{vi}/{len(pairs)}] {name}: FAILED {e}", flush=True)
            continue
        common.save_json(dst, res)
        h = res["head_sim_mean"]
        print(f"  [{vi}/{len(pairs)}] {name}: head_sim={'n/a' if h is None else round(h,4)} "
              f"(valid {res['n_valid']}/{res['n_frames']})", flush=True)
    print(f"[done] headsim shard {args.shard_index}", flush=True)


if __name__ == "__main__":
    main()

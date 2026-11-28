#!/usr/bin/env python3
"""Per-frame FACE identity similarity, scored with two backbones at once.

For every (gt, pred) clip pair:
  1. read both clips frame-by-frame (frame-aligned; the shorter one wins),
  2. detect + 5-point align the largest face in each frame to a 112x112 crop
     (insightface buffalo_l detector + ArcFace alignment),
  3. embed the SAME crop with AdaFace (IR-50, MS1MV2) and with ArcFace
     (IResNet-100, the backbone train/dit uses for L_idsep),
  4. record the cosine similarity of gt-vs-pred for each backbone.

Both backbones must see the same pixels, otherwise the comparison confounds
backbone quality with alignment -- that is why one script runs both rather than
two scripts running one each. Their input conventions are NOT interchangeable
and are set explicitly below:
    AdaFace  BGR, (x/255 - 0.5)/0.5
    ArcFace  RGB, (x/255 - 0.5)/0.5   then L2-normalised

Output: <out-dir>/face/<name>.json
    {"video", "n_frames", "n_valid",
     "adaface_sim_mean", "arcface_sim_mean",
     "frames": [{"idx", "adaface_sim", "arcface_sim"}, ...]}

Higher is better (max 1.0). Frames where either stream has no detected face are
recorded as null and excluded from the mean.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "third_party"))
import common  # noqa: E402


# --------------------------------------------------------------------------- #
# Backbones
# --------------------------------------------------------------------------- #
def load_adaface(arch: str, ckpt: Path, device: str):
    """AdaFace backbone + PyTorch-Lightning ckpt (mirrors AdaFace inference.py)."""
    import adaface_net as net

    model = net.build_model(arch)
    state = torch.load(str(ckpt), map_location="cpu")
    sd = state["state_dict"] if "state_dict" in state else state
    # keys look like "model.body.0...."; keep only the backbone, strip "model.".
    backbone = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    if not backbone:  # some checkpoints are already bare backbones
        backbone = sd
    model.load_state_dict(backbone)
    return model.eval().to(device)


def load_arcface(ckpt: Path, device: str):
    """Frozen IResNet-100 ArcFace (same weights train/dit uses for L_idsep)."""
    from iresnet import iresnet100

    net = iresnet100(pretrained=False, fp16=False)
    net.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    return net.eval().to(device)


def make_detector(det_gpu: int, det_size):
    """Detector, or a fallback ladder of them when det_size is a list.

    det_10g resizes the input to det_size, so a face that is already large
    relative to the frame gets pushed past the biggest anchor stride and is
    missed entirely. Our clips are 512x512 close-ups, and at the usual
    det_size=640 that silently loses ~2% of them (every frame, so the whole
    clip). Trying the native scale next recovers all of them, and costs nothing
    on the frames where 640 already worked.
    """
    from insightface.app import FaceAnalysis

    apps = []
    for s in ([det_size] if isinstance(det_size, int) else det_size):
        app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=det_gpu, det_size=(int(s), int(s)))
        apps.append(app)
    return apps[0] if len(apps) == 1 else apps


# --------------------------------------------------------------------------- #
# Per-frame embedding
# --------------------------------------------------------------------------- #
def aligned_crop(app, rgb: np.ndarray):
    """112x112 BGR aligned crop of the biggest detected face, or None.

    `app` may be a single detector or a ladder of them (see make_detector); the
    ladder is walked until one finds a face.
    """
    from insightface.utils import face_align

    bgr = np.ascontiguousarray(rgb[:, :, ::-1])             # insightface wants BGR
    for a in (app if isinstance(app, (list, tuple)) else [app]):
        faces = a.get(bgr)
        if faces:
            f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0])
                    * (x.bbox[3] - x.bbox[1]))
            return face_align.norm_crop(bgr, f.kps, image_size=112)
    return None


@torch.no_grad()
def emb_adaface(model, crop_bgr, device):
    t = ((crop_bgr.astype(np.float32) / 255.0) - 0.5) / 0.5
    t = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(device)
    feat, _ = model(t)
    return feat.squeeze(0).cpu().numpy()


@torch.no_grad()
def emb_arcface(net, crop_bgr, device):
    rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])          # ArcFace wants RGB
    t = ((rgb.astype(np.float32) / 255.0) - 0.5) / 0.5
    t = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(device)
    f = torch.nn.functional.normalize(net(t), dim=-1)
    return f.squeeze(0).cpu().numpy()


def process_pair(ada, arc, app, name, gt, pred, device, max_frames=0, stride=1,
                 gt_frame_map=None):
    gt_frames = common.read_frames(gt, max_frames, stride)
    pr_frames = common.read_frames(pred, max_frames, stride)
    gt_frames, pr_frames = common.align_pair(gt_frames, pr_frames, gt_frame_map)
    n = min(len(gt_frames), len(pr_frames))
    frames_out, ada_sims, arc_sims = [], [], []
    for i in range(n):
        cg = aligned_crop(app, gt_frames[i])
        cp = aligned_crop(app, pr_frames[i])
        if cg is None or cp is None:
            frames_out.append({"idx": i, "adaface_sim": None, "arcface_sim": None,
                               "reason": "no_face_gt" if cg is None else "no_face_pred"})
            continue
        row = {"idx": i}
        if ada is not None:
            s = common.cosine(emb_adaface(ada, cg, device),
                              emb_adaface(ada, cp, device))
            ada_sims.append(s)
            row["adaface_sim"] = s
        if arc is not None:
            s = common.cosine(emb_arcface(arc, cg, device),
                              emb_arcface(arc, cp, device))
            arc_sims.append(s)
            row["arcface_sim"] = s
        frames_out.append(row)
    return {
        "video": name,
        "n_frames": n,
        "n_valid": max(len(ada_sims), len(arc_sims)),
        "adaface_sim_mean": common.nanmean(ada_sims),
        "arcface_sim_mean": common.nanmean(arc_sims),
        "frames": frames_out,
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="writes <out-dir>/face/*.json")
    ap.add_argument("--list", default=None, help="txt of clip names to restrict to")
    ap.add_argument("--backbones", default="adaface,arcface")
    ap.add_argument("--arch", default="ir_50", help="AdaFace backbone (ir_50 / ir_101)")
    ap.add_argument("--adaface-ckpt", default=str(common.WEIGHTS / "adaface_ir50_ms1mv2.ckpt"))
    ap.add_argument("--arcface-ckpt", default=str(common.WEIGHTS / "arcface_iresnet100.pt"))
    ap.add_argument("--device", default="0", help="cuda id (e.g. '0') or 'cpu'")
    ap.add_argument("--det-size", default="640,512,320",
                    help="detector input size(s), tried in order until a face is "
                         "found. 640 alone misses whole 512x512 close-up clips")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="score every Nth frame (identity/appearance metrics barely move\n"
                         "with N=4 and cost a quarter as much; pixel and temporal\n"
                         "metrics should stay at 1)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="only score the first N frames per clip (0 = all)")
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
    want = {b.strip() for b in args.backbones.split(",") if b.strip()}

    ada = load_adaface(args.arch, Path(args.adaface_ckpt), device) \
        if "adaface" in want else None
    # arcface 权重缺失时**降级**而不是崩: 之前是一个 FileNotFoundError 把整个脚本带走,
    # 连已经加载好的 adaface 也一起丢, summary.json 里两列全是 null —— 而对换头来说身份
    # 相似度恰恰是最关键的指标, 却完全看不出是"没算"还是"算出来是空"。
    # (2026-08-21 踩到: eval/weights/arcface_iresnet100.pt 的符号链接目标
    #  train/unet/models/arcface.pt 已被删除。想恢复 arcface 就把那个文件放回去。)
    arc = None
    if "arcface" in want:
        try:
            arc = load_arcface(Path(args.arcface_ckpt), device)
        except FileNotFoundError:
            print(f"[face] !! arcface 权重不存在({args.arcface_ckpt}), 跳过 arcface, "
                  f"只算 adaface", flush=True)
            want.discard("arcface")
    det_sizes = [int(s) for s in str(args.det_size).split(",") if s.strip()]
    app = make_detector(det_gpu, det_sizes)
    print(f"[face] backbones={sorted(want)} device={device} det={det_sizes}",
          flush=True)

    all_pairs = common.list_pairs_dirs(args.gt_dir, args.pred_dir, args.list)
    pairs = common.shard(all_pairs, args.num_shards, args.shard_index)
    print(f"[face] shard {args.shard_index}/{args.num_shards}: {len(pairs)} clip(s)",
          flush=True)

    for vi, (name, gt, pred) in enumerate(pairs, 1):
        dst = common.out_path_root(args.out_dir, "face", name)
        if dst.exists() and not args.overwrite:
            continue
        try:
            res = process_pair(ada, arc, app, name, gt, pred, device,
                               args.max_frames, args.frame_stride,
                               args.gt_frame_map)
        except Exception as e:
            print(f"  [{vi}/{len(pairs)}] {name}: FAILED {e}", flush=True)
            continue
        common.save_json(dst, res)
        a, r = res["adaface_sim_mean"], res["arcface_sim_mean"]
        print(f"  [{vi}/{len(pairs)}] {name}: adaface={'n/a' if a is None else round(a,4)} "
              f"arcface={'n/a' if r is None else round(r,4)} "
              f"(valid {res['n_valid']}/{res['n_frames']})", flush=True)
    print(f"[done] face shard {args.shard_index}", flush=True)


if __name__ == "__main__":
    main()

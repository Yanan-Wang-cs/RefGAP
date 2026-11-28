#!/usr/bin/env python3
"""Image / video quality metrics: LPIPS, SSIM, PSNR, tLPIPS + FID per subset.

For every (gt, pred) clip pair (frame-aligned, shorter one wins):

  LPIPS   torchmetrics LearnedPerceptualImagePatchSimilarity (AlexNet), per
          frame, averaged over the clip.                            lower better
  SSIM    functional structural_similarity_index_measure, per frame. higher better
  PSNR    -10*log10(per-frame MSE), data_range=1.                    higher better
  tLPIPS  temporal consistency: per consecutive pair take LPIPS(pred_t,pred_t-1)
          and LPIPS(gt_t,gt_t-1); the frame value is |LPIPS_pred - LPIPS_gt| and
          the clip value their mean -- how far the prediction's temporal change
          differs from gt's.                                        lower better
          (the raw pred / gt temporal LPIPS are stored too.)

All three per-frame metrics are computed BATCHED (chunked forward, no per-frame
.item() sync); this is the numerically identical fast path from the old
final_full/eval_image_batched.py, not the one-frame-at-a-time original.

FID is a *distribution* metric, so it is accumulated over all frames and reported
per SUBSET, split by clip-name prefix (see common.FID_BUCKETS):
    Clip   in-the-wild youtube clips (Clip+<id>...)
    ID     studio captures (ID_<n>_...)
    WDA    HDTF Weekly Democratic Address (WDA_...)
    other  everything else (WRA_, RD_Radio_, ...) -- reported so nothing is lost
    all    every clip pooled
Inception features are extracted ONCE per frame and added to both the clip's
bucket and `all` (identical arithmetic to five separate FID objects, one pass).

READ BEFORE COMPARING FIDs: FID is only comparable across *methods within one
bucket*, never across buckets -- its small-sample bias rises as the frame count
falls and the buckets differ several-fold in size. Each bucket's n_real_frames is
reported next to it; below ~2048 frames (the feature dim) the covariance is
rank-deficient and the number is noise.

Per-clip output: <out-dir>/image/<name>.json
FID output:      <out-dir>/image/_fid_parts/shard<NN>.pt  (per-shard statistics)
              -> <out-dir>/image/_fid.json                (after merge_fid.py)
With --num-shards 1 the _fid.json is written directly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


def to_tensor(frames, device):
    """List of HxWx3 uint8 RGB -> float tensor [N,3,H,W] in [0,1]."""
    arr = np.stack(frames).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device)


# --------------------------------------------------------------------------- #
# Per-frame metrics (batched)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def lpips_batched(net, a, b, chunk=32):
    out = []
    for s in range(0, a.shape[0], chunk):
        v = net(a[s:s + chunk], b[s:s + chunk], normalize=True)
        out.append(v.flatten().float().cpu())
    return torch.cat(out).tolist()


@torch.no_grad()
def ssim_batched(f_ssim, a, b, chunk=32):
    out = []
    for s in range(0, a.shape[0], chunk):
        v = f_ssim(a[s:s + chunk], b[s:s + chunk], data_range=1.0, reduction="none")
        out.append(v.flatten().float().cpu())
    return torch.cat(out).tolist()


@torch.no_grad()
def psnr_batched(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(dim=1)
    return (-10.0 * torch.log10(mse)).float().cpu().tolist()


# --------------------------------------------------------------------------- #
# FID accumulation
# --------------------------------------------------------------------------- #
class FidAcc:
    """Inception sufficient statistics for one bucket (real + fake sides).

    Mirrors torchmetrics FrechetInceptionDistance's state exactly, so partial
    states can be summed across shards and finalised with its own _compute_fid.
    """

    def __init__(self, dim: int, device):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
        self.real_sum, self.real_cov_sum, self.real_n = z(dim), z(dim, dim), 0
        self.fake_sum, self.fake_cov_sum, self.fake_n = z(dim), z(dim, dim), 0
        self.n_clips = 0

    def add(self, feats: torch.Tensor, real: bool):
        f = feats.double()
        if real:
            self.real_sum += f.sum(dim=0)
            self.real_cov_sum += f.t().mm(f)
            self.real_n += f.shape[0]
        else:
            self.fake_sum += f.sum(dim=0)
            self.fake_cov_sum += f.t().mm(f)
            self.fake_n += f.shape[0]

    def state(self):
        return {"real_sum": self.real_sum.cpu(), "real_cov_sum": self.real_cov_sum.cpu(),
                "real_n": torch.tensor(self.real_n),
                "fake_sum": self.fake_sum.cpu(), "fake_cov_sum": self.fake_cov_sum.cpu(),
                "fake_n": torch.tensor(self.fake_n),
                "n_clips": self.n_clips}


@torch.no_grad()
def inception_feats(inception, x01: torch.Tensor, chunk=32):
    """Inception-pool3 features of [N,3,H,W] float images in [0,1].

    `(x*255).byte()` is exactly what FrechetInceptionDistance.update does for
    normalize=True inputs, so these features are the same ones it would use.
    """
    out = []
    for s in range(0, x01.shape[0], chunk):
        out.append(inception((x01[s:s + chunk] * 255).byte()))
    return torch.cat(out, dim=0)


def finalize_fid(state):
    from torchmetrics.image.fid import _compute_fid

    def mean_cov(s, cs, n):
        mean = (s / n).unsqueeze(0)
        cov = (cs - n * mean.t().mm(mean)) / (n - 1)
        return mean.squeeze(0), cov

    if int(state["real_n"]) < 2 or int(state["fake_n"]) < 2:
        return None
    mr, cr = mean_cov(state["real_sum"].double(), state["real_cov_sum"].double(),
                      int(state["real_n"]))
    mf, cf = mean_cov(state["fake_sum"].double(), state["fake_cov_sum"].double(),
                      int(state["fake_n"]))
    return float(_compute_fid(mr, cr, mf, cf))


# --------------------------------------------------------------------------- #
@torch.no_grad()
def process_pair(lpips_net, f_ssim, name, g, p):
    """Per-frame metrics for already-loaded gt/pred tensors [N,3,H,W]."""
    n = g.shape[0]
    lp = lpips_batched(lpips_net, p, g)
    ssims = ssim_batched(f_ssim, p, g)
    psnrs = psnr_batched(p, g)
    frames_out = [{"idx": i, "lpips": lp[i], "ssim": ssims[i], "psnr": psnrs[i]}
                  for i in range(n)]

    tl_pred, tl_gt, tl_diff = [], [], []
    if n >= 2:
        lo = lpips_batched(lpips_net, p[1:], p[:-1])
        lg = lpips_batched(lpips_net, g[1:], g[:-1])
        for a, b in zip(lo, lg):
            tl_pred.append(a)
            tl_gt.append(b)
            tl_diff.append(abs(a - b))

    return {
        "video": name,
        "n_frames": n,
        "lpips_mean": common.nanmean(lp),
        "ssim_mean": common.nanmean(ssims),
        "psnr_mean": common.nanmean(psnrs),
        "tlpips_mean": common.nanmean(tl_diff) if tl_diff else None,
        "tlpips_pred_mean": common.nanmean(tl_pred) if tl_pred else None,
        "tlpips_gt_mean": common.nanmean(tl_gt) if tl_gt else None,
        "frames": frames_out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", required=True,
                    help="writes <out-dir>/image/*.json + FID parts")
    ap.add_argument("--list", default=None)
    ap.add_argument("--device", default="0", help="cuda id (e.g. '0') or 'cpu'")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="score every Nth frame (identity/appearance metrics barely move\n"
                         "with N=4 and cost a quarter as much; pixel and temporal\n"
                         "metrics should stay at 1)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-fid", action="store_true",
                    help="skip FID accumulation (per-clip metrics only)")
    ap.add_argument("--gt-frame-map", default=None,
                   choices=["index", "loader"],
                   help="how to pair a SHORT prediction with a longer gt. index=truncate\n"
                        "both to the shorter (historical). loader=map onto the gt frames\n"
                        "our generator actually sampled -- use for our own reduced\n"
                        "--frame_num runs. Default from $GT_FRAME_MAP, else index")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"

    from torchmetrics.functional import structural_similarity_index_measure as f_ssim
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    lpips_net = LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=True).to(device).eval().net
    inception = None
    accs = {}
    if not args.no_fid:
        # instantiated only to borrow its (frozen, no-train) InceptionV3
        inception = FrechetInceptionDistance(feature=2048,
                                            normalize=True).to(device).inception.eval()
        accs = {b: FidAcc(2048, device) for b in common.all_buckets()}

    all_pairs = common.list_pairs_dirs(args.gt_dir, args.pred_dir, args.list)
    pairs = common.shard(all_pairs, args.num_shards, args.shard_index)
    print(f"[image] shard {args.shard_index}/{args.num_shards}: {len(pairs)} of "
          f"{len(all_pairs)} pair(s) device={device}", flush=True)

    for vi, (name, gt, pred) in enumerate(pairs, 1):
        dst = common.out_path_root(args.out_dir, "image", name)
        have = dst.exists() and not args.overwrite
        if have and args.no_fid:
            continue
        try:
            gf = common.read_frames(gt, args.max_frames, args.frame_stride)
            pf = common.read_frames(pred, args.max_frames, args.frame_stride)
            gf, pf = common.align_pair(gf, pf, args.gt_frame_map)
            g = to_tensor(gf, device)
            p = to_tensor(pf, device)
        except Exception as e:
            print(f"  [{vi}/{len(pairs)}] {name}: READ FAILED {e}", flush=True)
            continue

        if accs:
            # FID must count this clip even when its per-clip json already exists.
            try:
                bucket = common.fid_bucket(name)
                fg = inception_feats(inception, g)
                fp = inception_feats(inception, p)
                for b in ("all", bucket):
                    accs[b].add(fg, real=True)
                    accs[b].add(fp, real=False)
                    accs[b].n_clips += 1
            except Exception as e:
                print(f"  [{vi}/{len(pairs)}] {name}: FID FAILED {e}", flush=True)

        if have:
            if vi % 100 == 0:
                print(f"  [{vi}/{len(pairs)}] skip+FID", flush=True)
            continue
        try:
            res = process_pair(lpips_net, f_ssim, name, g, p)
        except Exception as e:
            print(f"  [{vi}/{len(pairs)}] {name}: FAILED {e}", flush=True)
            continue
        common.save_json(dst, res)
        print(f"  [{vi}/{len(pairs)}] {name}: lpips={res['lpips_mean']:.4f} "
              f"ssim={res['ssim_mean']:.4f} psnr={res['psnr_mean']:.2f} "
              f"tlpips={res['tlpips_mean'] if res['tlpips_mean'] is None else round(res['tlpips_mean'],4)}",
              flush=True)

    if not accs:
        print(f"[done] image shard {args.shard_index} (no FID)", flush=True)
        return

    states = {b: a.state() for b, a in accs.items()}
    if args.num_shards == 1:
        out = {}
        for b, st in states.items():
            out[b] = {"fid": finalize_fid(st), "n_clips": st["n_clips"],
                      "n_real_frames": int(st["real_n"]),
                      "n_fake_frames": int(st["fake_n"])}
        common.save_json(Path(args.out_dir) / "image" / "_fid.json", out)
        for b in common.all_buckets():
            v = out[b]["fid"]
            print(f"[fid] {b:<6} {'n/a' if v is None else f'{v:8.3f}'}  "
                  f"clips={out[b]['n_clips']:<5} frames={out[b]['n_real_frames']}",
                  flush=True)
    else:
        part = Path(args.out_dir) / "image" / "_fid_parts"
        part.mkdir(parents=True, exist_ok=True)
        torch.save(states, part / f"shard{args.shard_index:02d}.pt")
        print(f"[done] image shard {args.shard_index}: FID stats saved", flush=True)


if __name__ == "__main__":
    main()

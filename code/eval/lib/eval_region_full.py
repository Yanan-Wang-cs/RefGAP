#!/usr/bin/env python3
"""[eval_region_full: 头 mask 强制为空, 只看 background_lpips_mean = 整帧 LPIPS (与 eval_region 同一读帧/对齐/缩放)]
Region-split reconstruction: score background, boundary ring and head separately.

Whole-frame LPIPS/PSNR are dominated by the static background, which lets two
opposite failures hide behind each other: a method that drifts the background can
look fine because the head is sharp, and a method that barely changes the head
can look fine because the background is untouched. Splitting the frame by the
ground-truth head mask separates them.

Three regions, from the gt head mask M:

  background   outside dilate(M_out ∪ M_in, --bg-dilate) -- must be preserved
               ⚠️ 必须扣掉**输入头**, 不能只扣输出头: 源头比输出头大的那一圈("腾空区",
               长发换短发时可占整帧 40%+, 远超 24px 缓冲)在输入里是头发、在真值里是背景。
               只扣输出头会把它算进背景, 于是"正确删掉源发"被判为背景误差、"把源发混回去"
               反而得高分 —— 尺子系统性偏袒不该被奖励的行为。给了 --mask2-dir 才启用。
  boundary     the ring dilate(M,r) \\ erode(M,r)       -- where seams show
  head         inside erode(M_out, --head-erode)       -- must be regenerated
  vacated      M_in \ M_out                             -- 源头留下、必须被抹掉的区域;
               旧发残影就出现在这里(需 --mask2-dir)

Metrics per region: LPIPS (masked, see below), PSNR and SSIM computed over the
masked pixels only. Masked PSNR/SSIM are exact -- the error map is computed
densely and averaged over the mask. LPIPS is not decomposable that way (it has
spatial support), so the region LPIPS is computed on the frame with everything
outside the region replaced by the *ground truth* pixels: the network then sees a
frame that differs from gt only inside the region, and the resulting distance is
attributable to it. This is the same convention BPM uses.

A method that freezes the head buys background fidelity at the cost of head
fidelity, and the split makes that trade visible instead of letting it average
out.

Per-clip output: <out-dir>/region/<name>.json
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

REGIONS = ("background", "boundary", "head", "vacated")


def disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def morph(mask: torch.Tensor, r: int, op: str) -> torch.Tensor:
    """Binary dilate/erode on a (B,H,W) bool tensor via max-pooling."""
    if r <= 0:
        return mask
    k = torch.from_numpy(disk(r)).to(mask.device, torch.float32)[None, None]
    x = mask[:, None].float()
    if op == "erode":
        x = 1.0 - x
    pad = r
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (pad,) * 4), k)
    out = y > 0
    return (~out if op == "erode" else out)[:, 0]


def masked_psnr(pred: torch.Tensor, gt: torch.Tensor, m: torch.Tensor):
    """pred/gt (B,3,H,W) in [0,1]; m (B,H,W) bool. Returns (B,) with nan where empty."""
    err = ((pred - gt) ** 2).mean(1)                       # (B,H,W)
    n = m.flatten(1).sum(1)
    mse = (err * m).flatten(1).sum(1) / n.clamp(min=1)
    out = -10.0 * torch.log10(mse.clamp(min=1e-12))
    return torch.where(n > 0, out, torch.full_like(out, float("nan")))


def masked_ssim(pred: torch.Tensor, gt: torch.Tensor, m: torch.Tensor, win: int = 11):
    """Local SSIM map averaged over the mask (gaussian window, data_range=1)."""
    sigma, C1, C2 = 1.5, 0.01 ** 2, 0.03 ** 2
    g = torch.arange(win, dtype=torch.float32, device=pred.device) - win // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    k = (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda t: torch.nn.functional.conv2d(t, k, padding=win // 2, groups=3)
    mu1, mu2 = f(pred), f(gt)
    s11, s22, s12 = f(pred * pred) - mu1 * mu1, f(gt * gt) - mu2 * mu2, f(pred * gt) - mu1 * mu2
    smap = (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) /
            ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))).mean(1)   # (B,H,W)
    n = m.flatten(1).sum(1)
    val = (smap * m).flatten(1).sum(1) / n.clamp(min=1)
    return torch.where(n > 0, val, torch.full_like(val, float("nan")))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--mask-dir", required=True, help="gt head masks, same clip names")
    ap.add_argument("--mask2-dir", default="",
                    help="输入头 mask(inpaint_head_mask)。给了才把腾空区排除出背景, "
                         "并额外报 vacated 区 —— 见文件头说明")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--list", default=None)
    ap.add_argument("--bg-dilate", type=int, default=24,
                    help="background = outside the mask dilated by this many px")
    ap.add_argument("--ring", type=int, default=16, help="boundary ring half-width, px")
    ap.add_argument("--head-erode", type=int, default=0,
                    help="head region = mask eroded by this many px (0 = the mask)")
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--gt-frame-map", default=None,
                   choices=["index", "loader"],
                   help="how to pair a SHORT prediction with a longer gt. index=truncate\n"
                        "both to the shorter (historical). loader=map onto the gt frames\n"
                        "our generator actually sampled -- use for our own reduced\n"
                        "--frame_num runs. Default from $GT_FRAME_MAP, else index")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    pairs = common.list_pairs_dirs(args.gt_dir, args.pred_dir, args.list)
    pairs = common.shard(pairs, args.num_shards, args.shard_index)
    out_root, mask_dir = Path(args.out_dir), Path(args.mask_dir)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    lpips.eval()

    for i, (name, gt_path, pred_path) in enumerate(pairs, 1):
        dst = common.out_path_root(out_root, "region", name)
        if dst.exists() and not args.overwrite:
            continue
        mpath = None
        for ext in (".mp4", ".avi", ".mov"):
            if (mask_dir / f"{name}{ext}").exists():
                mpath = mask_dir / f"{name}{ext}"
                break
        if mpath is None:
            print(f"[warn] no mask for {name}, skipping")
            continue
        m2path = None
        if args.mask2_dir:
            for ext in (".mp4", ".avi", ".mov"):
                if (Path(args.mask2_dir) / f"{name}{ext}").exists():
                    m2path = Path(args.mask2_dir) / f"{name}{ext}"
                    break
        g = common.read_frames(gt_path, args.max_frames, args.frame_stride)
        p = common.read_frames(pred_path, args.max_frames, args.frame_stride)
        m = common.read_frames(mpath, args.max_frames, args.frame_stride)
        m2 = common.read_frames(m2path, args.max_frames, args.frame_stride) if m2path else None
        # mask 是 gt 的逐帧标注, 必须跟 gt 走同一组下标, 否则区域切分会错位
        _ids = None
        if (args.gt_frame_map or common.GT_MAP_DEFAULT) == "loader" and len(p) < len(g):
            _ids = common.loader_frame_ids(len(g), len(p))
            g = [g[i] for i in _ids]
            m = [m[i] for i in _ids if i < len(m)]
            if m2 is not None:
                m2 = [m2[i] for i in _ids if i < len(m2)]
        n = min([len(g), len(p), len(m)] + ([len(m2)] if m2 is not None else []))
        if n == 0:
            print(f"[warn] empty {name}")
            continue

        acc = {r: {"lpips": [], "psnr": [], "ssim": [], "frac": []} for r in REGIONS}
        for s in range(0, n, args.batch):
            e = min(s + args.batch, n)
            G = torch.from_numpy(np.stack(g[s:e])).to(dev).permute(0, 3, 1, 2).float() / 255
            P = torch.from_numpy(np.stack(p[s:e])).to(dev).permute(0, 3, 1, 2).float() / 255
            if P.shape[-2:] != G.shape[-2:]:  # 生成器输出尺寸(如 JoyAI 504 宽)与 GT 不一致时双线性对齐到 GT
                P = torch.nn.functional.interpolate(P, size=G.shape[-2:], mode="bilinear", align_corners=False)
            M = torch.from_numpy(np.stack(m[s:e])).to(dev)
            if M.ndim == 4:
                M = M.float().mean(-1)
            M = M.float()
            if M.shape[-2:] != G.shape[-2:]:
                M = torch.nn.functional.interpolate(M[:, None], size=G.shape[-2:],
                                                    mode="nearest")[:, 0]
            head = M > 127.5 if M.max() > 1.5 else M > 0.5
            head = torch.zeros_like(head)   # eval_region_full: 头 mask 置空 → background = 整帧, background_lpips = 整帧 LPIPS

            head2 = None
            if m2 is not None:
                M2 = torch.from_numpy(np.stack(m2[s:e])).to(dev)
                if M2.ndim == 4:
                    M2 = M2.float().mean(-1)
                M2 = M2.float()
                if M2.shape[-2:] != G.shape[-2:]:
                    M2 = torch.nn.functional.interpolate(M2[:, None], size=G.shape[-2:],
                                                        mode="nearest")[:, 0]
                head2 = M2 > 127.5 if M2.max() > 1.5 else M2 > 0.5

            both = head if head2 is None else (head | head2)
            regions = {
                # 背景要扣掉**两个**头: 只扣输出头会把腾空区算进来(见文件头)
                "background": ~morph(both, args.bg_dilate, "dilate"),
                "boundary": morph(head, args.ring, "dilate") & ~morph(head, args.ring, "erode"),
                "head": morph(head, args.head_erode, "erode") if args.head_erode else head,
            }
            if head2 is not None:
                regions["vacated"] = head2 & ~head
            for rname, R in regions.items():
                acc[rname]["frac"].append(R.float().mean(dim=(1, 2)).cpu().numpy())
                acc[rname]["psnr"].append(masked_psnr(P, G, R).cpu().numpy())
                acc[rname]["ssim"].append(masked_ssim(P, G, R).cpu().numpy())
                # LPIPS: everything outside the region is replaced by gt, so the
                # distance the network reports is attributable to this region.
                # Only the clip mean is reported, so the whole batch goes through
                # in one forward and we accumulate (sum, count) -- calling the
                # metric once per frame left the GPU almost idle.
                keep = R.flatten(1).sum(1) > 0
                if not bool(keep.any()):
                    acc[rname]["lpips"].append((0.0, 0))
                    continue
                Rm = R[keep][:, None].float()
                comp = P[keep] * Rm + G[keep] * (1 - Rm)
                with torch.no_grad():
                    d = lpips(comp, G[keep])            # reduction='mean' over the batch
                n_keep = int(keep.sum())
                acc[rname]["lpips"].append((float(d) * n_keep, n_keep))

        res = {"video": name, "n_frames": n,
               "bg_dilate": args.bg_dilate, "ring": args.ring}
        for rname in REGIONS:
            # vacated 只在给了 --mask2-dir 时才有数据; 没有就整个区域留空,
            # 不能让 np.concatenate([]) 抛异常把整条 clip 弄丢(实测会静默产出 0 条)。
            if not acc[rname]["psnr"]:
                for k in ("psnr", "ssim", "frac", "lpips"):
                    res[f"{rname}_{k}_mean"] = None
                continue
            for k in ("psnr", "ssim", "frac"):
                v = np.concatenate(acc[rname][k])
                res[f"{rname}_{k}_mean"] = float(np.nanmean(v)) if len(v) else None
            # lpips is accumulated as (weighted sum, count) per batch
            s = sum(x for x, _ in acc[rname]["lpips"])
            c = sum(c for _, c in acc[rname]["lpips"])
            res[f"{rname}_lpips_mean"] = float(s / c) if c else None
        common.save_json(dst, res)
        print(f"  [{i}/{len(pairs)}] {name}: full-frame LPIPS={res['background_lpips_mean']:.4f}", flush=True)
    print(f"[done] region shard {args.shard_index}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Expression / landmark / blink / mouth / head-pose metrics in ONE MediaPipe pass.

The two old systems ran MediaPipe FaceLandmarker twice over the same clips --
once with blendshapes (expression metrics) and once with transformation matrices
(head pose). This asks the detector for both outputs, so every clip is decoded
and detected once instead of twice.

For every (gt, pred) clip pair, frame-aligned (the shorter one wins), per frame:

  expr_sim  cosine similarity of the two 51-d ARKit blendshape vectors (the
            constant "_neutral" coefficient is dropped).            higher better
  kpt_err   mean L2 between the 478 landmark sets (image-plane x,y), normalised
            by the gt inter-ocular distance (scale-invariant).       lower better
  blink_l1  |blink_gt - blink_pred|, blink = mean(eyeBlinkLeft, eyeBlinkRight)
            -- the MediaPipe equivalent of OpenFace AU45.            lower better
  mouth_l1  |jawOpen_gt - jawOpen_pred| -- mouth open/close amount, the
            equivalent of OpenFace AU25/AU26.                        lower better

and per clip, from the roll/pitch/yaw (deg) recovered from each frame's 4x4
facial transformation matrix (columns re-normalised to strip scale):

  euler_mse_raw       mean over frames+axes of (angle_gt - angle_pred)^2.
  euler_mse_headnorm  the SAME after removing each stream's own per-clip mean
                      angle:  ((Eg - mean Eg) - (Ep - mean Ep))^2.

  WHY headnorm IS THE ONE TO REPORT: MediaPipe fits a canonical head to the
  observed face, so a narrow head and a wide head at the *same* physical pose
  read out at different angles. That geometry difference is a constant per clip
  (empirically ~80% of the raw error on this dataset), and a face swap changes
  the head geometry by construction -- so raw euler MSE mostly measures "these
  are different people", not "the head motion is wrong". Subtracting each
  stream's own mean cancels the constant and leaves the motion comparison.
  Raw is kept alongside for reference / back-compat.

Output: <out-dir>/mediapipe/<name>.json
    {"video", "n_frames", "n_valid", "n_valid_pose",
     "expr_sim_mean", "kpt_err_mean", "blink_l1_mean", "mouth_l1_mean",
     "euler_mse_raw", "euler_mse_headnorm",
     "roll_mse_raw", "pitch_mse_raw", "yaw_mse_raw",
     "roll_mse_headnorm", "pitch_mse_headnorm", "yaw_mse_headnorm",
     "frames": [{"idx", "expr_sim", "kpt_err", "blink_l1", "mouth_l1",
                 "euler_gt": [r,p,y], "euler_pred": [r,p,y]}, ...]}

MediaPipe runs on CPU, so shards == parallel CPU workers. Pin each shard to ONE
core (`taskset -c <core>`): XNNPACK sizes its thread pool off the hardware core
count, not the cpuset, so unpinned shards oversubscribe the node catastrophically.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DEFAULT_MODEL = common.WEIGHTS / "face_landmarker.task"

# MediaPipe 468-topology eye-corner landmark indices used for inter-ocular norm.
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

# Face-shape landmarks, used for the hair-free "fullness" (胖瘦) ratios.
# A head mask cannot give this: hair hanging beside the jaw inflates the mask's
# width at chin level, so a bob-cut reads as a fat face. Landmarks ignore hair.
CHIN = 152            # bottom of the chin
FOREHEAD = 10         # top of the forehead (centre)
JAW_L, JAW_R = 172, 397        # jawline corners
CHEEK_L, CHEEK_R = 234, 454    # widest point of the cheeks


def make_detector(model_path: Path):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    return vision.FaceLandmarker.create_from_options(opts), mp


def euler_deg(matrix):
    """Pitch/yaw/roll (deg) from a 4x4 face transformation matrix.

    The upper-left 3x3 may carry scale, so each column is normalised to unit
    length first; angles then follow the standard XYZ decomposition, i.e.
    rotation about the matrix x, y and z axis in that order.

    Those three axes are *head* pitch, yaw and roll, in that order, because
    MediaPipe's canonical face frame has x to the subject's left, y up and z
    toward the viewer: turning about x nods the head (pitch), about y turns it
    (yaw), about z tilts it (roll).

    Verified empirically on 2026-07-27 (see BENCHMARK.md sec.2.2): the frames
    with the largest |channel 0| are chin-up views, and those with the largest
    |channel 1| are profile views.

    WARNING for cached data: every json written before 2026-07-27 stores the
    same three numbers in the same order but labels them roll/pitch/yaw, so in
    those files `roll_mse_*` is really pitch, `pitch_mse_*` is really yaw and
    `yaw_mse_*` is really roll. The per-axis keys below are left under their
    historical names so that the caches and their consumers stay consistent;
    only `euler_mse_*`, which sums all three axes, is unaffected either way.
    """
    R = np.array(matrix, dtype=np.float64)[:3, :3]
    for j in range(3):
        n = np.linalg.norm(R[:, j])
        if n > 0:
            R[:, j] /= n
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return [math.degrees(pitch), math.degrees(yaw), math.degrees(roll)]


def detect(detector, mp, rgb: np.ndarray):
    """Return (blendshapes[51], named_scores, landmarks[478,2], euler|None) or None."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = detector.detect(image)
    if not res.face_blendshapes or not res.face_landmarks:
        return None
    # Blendshapes come back ordered by category index; index 0 is "_neutral".
    bs = res.face_blendshapes[0]
    vec = np.array([c.score for c in bs if c.category_name != "_neutral"],
                   dtype=np.float64)
    named = {c.category_name: c.score for c in bs}
    lm = np.array([[p.x, p.y] for p in res.face_landmarks[0]], dtype=np.float64)
    eu = euler_deg(res.facial_transformation_matrixes[0]) \
        if res.facial_transformation_matrixes else None
    return vec, named, lm, eu


def blink_signal(named: dict) -> float:
    """Blink amount = mean of the two eye-blink blendshapes (== AU45)."""
    return 0.5 * (named.get("eyeBlinkLeft", 0.0) + named.get("eyeBlinkRight", 0.0))


def mouth_signal(named: dict) -> float:
    """Mouth open/close amount = jawOpen blendshape (== AU25/AU26)."""
    return named.get("jawOpen", 0.0)


def interocular(lm: np.ndarray) -> float:
    if lm is None or lm.shape[0] <= RIGHT_EYE_OUTER:
        return 0.0
    return float(np.linalg.norm(lm[LEFT_EYE_OUTER] - lm[RIGHT_EYE_OUTER]))


def face_shape(lm: np.ndarray):
    """(jaw_w/face_h, cheek_w/face_h) -- scale-invariant fullness ratios."""
    if lm is None or lm.shape[0] <= max(CHEEK_R, JAW_R, CHIN, FOREHEAD):
        return None, None
    face_h = float(np.linalg.norm(lm[FOREHEAD] - lm[CHIN]))
    if face_h <= 0:
        return None, None
    jaw = float(np.linalg.norm(lm[JAW_L] - lm[JAW_R])) / face_h
    cheek = float(np.linalg.norm(lm[CHEEK_L] - lm[CHEEK_R])) / face_h
    return jaw, cheek


def landmark_error(lg, lp):
    if lg is None or lp is None or lg.shape != lp.shape:
        return None
    d = float(np.mean(np.linalg.norm(lg - lp, axis=1)))
    iod = interocular(lg)
    return d / iod if iod > 0 else d


def process_pair(detector, mp, name, gt, pred, min_valid=5, max_frames=0,
                 stats=None, stride=1, gt_frame_map=None):
    """Score one pair. If `stats` is a dict it is filled with the raw per-frame
    blendshapes + euler of BOTH streams (the ds_stats.py dump), so the dataset
    analysis gets its input from this same detection pass instead of a second one.
    """
    gt_frames = common.read_frames(gt, max_frames, stride)
    pr_frames = common.read_frames(pred, max_frames, stride)
    gt_frames, pr_frames = common.align_pair(gt_frames, pr_frames, gt_frame_map)
    n = min(len(gt_frames), len(pr_frames))
    frames_out = []
    expr_sims, kpt_errs, blink_l1s, mouth_l1s = [], [], [], []
    Eg, Ep = [], []                      # euler angles on frames valid in BOTH
    shape = {"gt": {"jaw": [], "cheek": []}, "pred": {"jaw": [], "cheek": []}}
    if stats is not None:
        stats.update({"video": name, "n_frames": n, "bs_names": None,
                      "gt": {"bs": [], "euler": []},
                      "inpaint": {"bs": [], "euler": []}})
    for i in range(n):
        rg = detect(detector, mp, gt_frames[i])
        rp = detect(detector, mp, pr_frames[i])
        if stats is not None:
            for key, r in (("gt", rg), ("inpaint", rp)):
                if r is None:
                    stats[key]["bs"].append(None)
                    stats[key]["euler"].append(None)
                    continue
                vec, named, _lm, eu = r
                if stats["bs_names"] is None:
                    stats["bs_names"] = list(named)
                stats[key]["bs"].append([round(float(x), 4) for x in named.values()])
                stats[key]["euler"].append(None if eu is None
                                           else [round(v, 3) for v in eu])
        if rg is None or rp is None:
            frames_out.append({"idx": i, "expr_sim": None, "kpt_err": None,
                               "blink_l1": None, "mouth_l1": None,
                               "reason": "no_face_gt" if rg is None else "no_face_pred"})
            continue
        (vg, ng, lg, eg), (vp, np_, lp, ep) = rg, rp
        es = common.cosine(vg, vp)
        ke = landmark_error(lg, lp)
        bl = abs(blink_signal(ng) - blink_signal(np_))
        mo = abs(mouth_signal(ng) - mouth_signal(np_))
        expr_sims.append(es)
        if ke is not None:
            kpt_errs.append(ke)
        blink_l1s.append(bl)
        mouth_l1s.append(mo)
        for tag, lmk in (("gt", lg), ("pred", lp)):
            jw, ck = face_shape(lmk)
            if jw is not None:
                shape[tag]["jaw"].append(jw)
                shape[tag]["cheek"].append(ck)
        row = {"idx": i, "expr_sim": es, "kpt_err": ke,
               "blink_l1": bl, "mouth_l1": mo}
        if eg is not None and ep is not None:
            Eg.append(eg)
            Ep.append(ep)
            row["euler_gt"] = [round(v, 3) for v in eg]
            row["euler_pred"] = [round(v, 3) for v in ep]
        frames_out.append(row)

    res = {
        "video": name,
        "n_frames": n,
        "n_valid": len(expr_sims),
        "n_valid_pose": len(Eg),
        "expr_sim_mean": common.nanmean(expr_sims),
        "kpt_err_mean": common.nanmean(kpt_errs),
        "blink_l1_mean": common.nanmean(blink_l1s),
        "mouth_l1_mean": common.nanmean(mouth_l1s),
    }
    # face-shape medians per stream + the inpaint-vs-gt relative difference
    # (>0 = the inpaint face is the fuller one). Median, not mean: a handful of
    # bad landmark frames must not move it.
    med = lambda v: float(np.median(v)) if v else None          # noqa: E731
    for tag in ("gt", "pred"):
        res_key = "gt" if tag == "gt" else "pred"
        res.setdefault("face_shape", {})[res_key] = {
            "jaw_ratio": med(shape[tag]["jaw"]),
            "cheek_ratio": med(shape[tag]["cheek"]),
            "n": len(shape[tag]["jaw"]),
        }
    for k in ("jaw_ratio", "cheek_ratio"):
        a = res["face_shape"]["pred"][k]
        b = res["face_shape"]["gt"][k]
        res["face_shape"][f"d_{k}"] = (2.0 * (a - b) / (a + b)) \
            if (a and b and (a + b)) else None

    # NOTE: these per-axis key names are historical and mislabelled -- channel 0
    # is head pitch, channel 1 is yaw, channel 2 is roll (see euler_deg). They
    # are kept as-is so the 21k cached jsons and their consumers
    # (aggregate_methods.py, headpose_centered.py) stay readable; the paper
    # reports euler_mse_headnorm, which sums all three and is unaffected.
    pose_keys = ["euler_mse_raw", "euler_mse_headnorm"] + \
                [f"{ax}_mse_{k}" for k in ("raw", "headnorm")
                 for ax in ("roll", "pitch", "yaw")]
    if len(Eg) < min_valid:
        res.update({k: None for k in pose_keys})
    else:
        A = np.asarray(Eg, dtype=np.float64)
        B = np.asarray(Ep, dtype=np.float64)
        d_raw = A - B
        d_hn = (A - A.mean(0)) - (B - B.mean(0))     # per-clip head-geometry bias out
        per_raw = (d_raw ** 2).mean(0)               # (3,) roll/pitch/yaw
        per_hn = (d_hn ** 2).mean(0)
        res["euler_mse_raw"] = float(per_raw.mean())
        res["euler_mse_headnorm"] = float(per_hn.mean())
        for j, ax in enumerate(("roll", "pitch", "yaw")):
            res[f"{ax}_mse_raw"] = float(per_raw[j])
            res[f"{ax}_mse_headnorm"] = float(per_hn[j])
    res["frames"] = frames_out
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", required=True, help="writes <out-dir>/mediapipe/*.json")
    ap.add_argument("--list", default=None)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--min-valid", type=int, default=5,
                    help="clips with fewer both-detected frames get null pose MSE")
    ap.add_argument("--dump-stats", action="store_true",
                    help="also write <out-dir>/stats/<name>.json (raw per-frame "
                         "blendshapes + euler for both streams) from the same "
                         "detection pass -- what ds_coverage.py consumes")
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

    if not Path(args.model).exists():
        raise SystemExit(f"[error] model not found: {args.model}")
    detector, mp = make_detector(Path(args.model))
    print(f"[mediapipe] model={args.model}", flush=True)

    all_pairs = common.list_pairs_dirs(args.gt_dir, args.pred_dir, args.list)
    pairs = common.shard(all_pairs, args.num_shards, args.shard_index)
    print(f"[mediapipe] shard {args.shard_index}/{args.num_shards}: {len(pairs)} clip(s)",
          flush=True)
    for vi, (name, gt, pred) in enumerate(pairs, 1):
        dst = common.out_path_root(args.out_dir, "mediapipe", name)
        sdst = common.out_path_root(args.out_dir, "stats", name) if args.dump_stats else None
        if dst.exists() and not args.overwrite and (sdst is None or sdst.exists()):
            continue
        stats = {} if args.dump_stats else None
        try:
            res = process_pair(detector, mp, name, gt, pred,
                               args.min_valid, args.max_frames, stats,
                               args.frame_stride, args.gt_frame_map)
        except Exception as e:
            print(f"  [{vi}/{len(pairs)}] {name}: FAILED {e}", flush=True)
            continue
        common.save_json(dst, res)
        if sdst is not None:
            common.save_json(sdst, stats)
        f = lambda v, d=4: "n/a" if v is None else round(v, d)  # noqa: E731
        print(f"  [{vi}/{len(pairs)}] {name}: expr={f(res['expr_sim_mean'])} "
              f"kpt={f(res['kpt_err_mean'])} blink={f(res['blink_l1_mean'])} "
              f"mouth={f(res['mouth_l1_mean'])} "
              f"euler_hn={f(res['euler_mse_headnorm'], 3)} "
              f"(raw {f(res['euler_mse_raw'], 3)})", flush=True)
    print(f"[done] mediapipe shard {args.shard_index}", flush=True)


if __name__ == "__main__":
    main()

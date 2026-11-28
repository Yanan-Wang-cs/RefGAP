#!/bin/bash
# Score one (task, backbone) pair -- both arms -- exactly as in the paper, then collect per-clip scores.
#   bash scripts/evaluate.sh <task> <backbone>          env: GPUS="0 1" (metric shards), NCPU=16 (MediaPipe shards)
# Reads  $REFGAP_OUT/<task>/<backbone>/{base,refgap}/
# Writes $REFGAP_OUT/eval/<task>/<backbone>/...  and  $REFGAP_OUT/scores/<task>.json (via eval/collect_scores.py)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
TASK=${1:?task}; BK=${2:?backbone}
GPUS=${GPUS:-0}; G0=${GPUS%% *}; NCPU=${NCPU:-16}
PE=$REFGAP_VENVS/eval/bin/python; PC=$REFGAP_VENVS/eval_mediapipe/bin/python
CPUS=($($PC -c 'import os; print(*sorted(os.sched_getaffinity(0)))'))   # cores this process may use (MediaPipe shards are pinned to one each)
mp_shards(){ for k in $(seq 0 $((NCPU-1))); do taskset -c ${CPUS[$((k % ${#CPUS[@]}))]} $PC $EV/lib/eval_mediapipe.py "$@" --num-shards $NCPU --shard-index $k > /dev/null & done; wait; }
EV=$REFGAP_ROOT/eval; TS=$EV/tasks; B=$REFGAP_DATA/benchmarks; L=$REFGAP_ROOT/lists
P=$REFGAP_OUT/$TASK/$BK; E=$REFGAP_OUT/eval/$TASK/$BK; mkdir -p $E
IMAGE=0; case $BK in klein|kleinb|omnigen2|qwen) IMAGE=1 ;; esac
log(){ echo "[eval $TASK/$BK] $*"; }
mc(){ # metrics_compare.sh  PRED GT OUT LIST stages...
  local pred=$1 gt=$2 out=$3 list=$4; shift 4
  PRED=$pred GT=$gt OUT_DIR=$out CLIP_LIST=$list GPU_NODE= CPU_NODE= USE_ARCFACE=${USE_ARCFACE:-0} GPUS="$GPUS" NCPU=$NCPU \
    PY_GPU=$PE PY_CPU=$PC bash $EV/metrics_compare.sh "$@" > $out.log 2>&1 || { echo "metrics_compare failed, see $out.log"; exit 1; }
}
wrap_png(){ # <png dir> <mp4 dir> <glob filter: out|in> [gt dir to match size]  -- 1-frame mp4, crf 8 (as in the paper)
  $PE - "$@" <<'PY'
import sys, os, glob, subprocess, cv2
src, dst, which = sys.argv[1:4]; gt = sys.argv[4] if len(sys.argv) > 4 else None; os.makedirs(dst, exist_ok=True)
def mid(p):
    c = cv2.VideoCapture(p); n = int(c.get(7)); c.set(1, n // 2); ok, f = c.read(); return f
for p in sorted(glob.glob(f"{src}/*.png")):
    b = os.path.basename(p)[:-4]
    if which == "in":
        if not b.endswith("_in"): continue
        b = b[:-3]
    elif any(b.endswith(s) for s in ("_in", "_ref", "_src", "_mask", "_drv", "_gt")): continue
    o = f"{dst}/{b}.mp4"
    if os.path.exists(o): continue
    im = cv2.imread(p)
    if gt:
        g = mid(f"{gt}/{b}.mp4"); im = cv2.resize(im, (g.shape[1], g.shape[0]))
    t = o + ".png"; cv2.imwrite(t, im)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", t, "-frames:v", "1", "-c:v", "libx264", "-threads", str(max(1, (im.shape[0] + 15) // 16 // 2)), "-pix_fmt", "yuv420p", "-crf", "8", o], check=True); os.remove(t)
PY
}

case $TASK in
headswap)
  LIST=$L/headswap_test1040.txt; HSB=$REFGAP_HSB
  if [ $IMAGE = 1 ]; then
    # GT = middle frame of gt_frames; the edited frame is the middle frame of the driving video
    $PE - $HSB $REFGAP_OUT/eval/headswap/_gtmid $LIST <<'PY'
import sys, os, subprocess, cv2
D, O, L = sys.argv[1:]; os.makedirs(O, exist_ok=True)
for n in [l.strip().replace(".mp4", "") for l in open(L) if l.strip()]:
    o = f"{O}/{n}.mp4"
    if os.path.exists(o): continue
    c = cv2.VideoCapture(f"{D}/gt_frames/{n}.mp4"); k = int(c.get(7)); c.set(1, k // 2); ok, f = c.read(); t = f"{o}.{os.getpid()}.png"; cv2.imwrite(t, f)   # shared by parallel runs: per-process temp, atomic rename
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", t, "-frames:v", "1", "-c:v", "libx264", "-threads", str(max(1, (f.shape[0] + 15) // 16 // 2)), "-pix_fmt", "yuv420p", "-crf", "8", f"{o}.{os.getpid()}.mp4"], check=True); os.remove(t); os.replace(f"{o}.{os.getpid()}.mp4", o)
PY
    for arm in base refgap; do
      wrap_png $P/$arm $E/${arm}_v out $HSB/gt_frames
      mc $E/${arm}_v $REFGAP_OUT/eval/headswap/_gtmid $E/$arm $LIST face image mediapipe aggregate
    done
    CUDA_VISIBLE_DEVICES=$G0 $PE $TS/hs_changed.py --dirs $P/base $P/refgap --out $E/repl.json
  else
    GT=$HSB/gt_frames; PB=$P/base; PG=$P/refgap
    if [ $BK = joyai ]; then   # JoyAI returns 504x504: Lanczos to 512 and x264 crf 16 before scoring
      for arm in base refgap; do mkdir -p $E/${arm}_c16
        ls $P/$arm/*.mp4 | xargs -P 16 -I{} bash -c 'o='$E/${arm}_c16'/$(basename {}); [ -s "$o" ] || ffmpeg -y -loglevel error -i {} -vf scale=512:512:flags=lanczos -c:v libx264 -threads 16 -pix_fmt yuv420p -crf 16 "$o"'
      done; PB=$E/base_c16; PG=$E/refgap_c16
    fi
    if [ $BK = loom ]; then    # LoomVideo resamples 16 fps input to 24 fps: score against time-aligned GT
      CUDA_VISIBLE_DEVICES= $PE $REFGAP_ROOT/data_prep/make_loom_aligned.py $LIST $E/aligned_gt 16
      GT=$E/aligned_gt/gt_frames
    fi
    mc $PB $GT $E/base $LIST face image mediapipe aggregate
    mc $PG $GT $E/refgap $LIST face image mediapipe aggregate
    [ $BK = vace ] || CUDA_VISIBLE_DEVICES=$G0 $PE $TS/hs_changed_video.py --dirs $P/base $P/refgap --out $E/repl.json   # VACE input is head-masked: Repl. undefined
  fi ;;
faceswap)
  SET=$B/ffpp_faceswap_full_crop
  CUDA_VISIBLE_DEVICES=$G0 $PE $TS/eval_ffpp_ref.py  --set $SET --pred-dirs $P/base $P/refgap --out $E/id_ref.json
  CUDA_VISIBLE_DEVICES=$G0 $PE $TS/eval_ffpp_dump.py --set $SET --pred-dirs $P/base $P/refgap --out $E/id_pairs.json
  for arm in base refgap; do mkdir -p $E/mp_$arm
    if [ $IMAGE = 1 ]; then   # keypoints vs the frame the model actually edited (<clip>_in.png)
      wrap_png $P/base $E/in_v in; wrap_png $P/$arm $E/${arm}_v out
      mp_shards --gt-dir $E/in_v --pred-dir $E/${arm}_v --out-dir $E/mp_$arm --min-valid 1
    else
      mp_shards --gt-dir $SET/src --pred-dir $P/$arm --out-dir $E/mp_$arm
    fi
  done
  CUDA_VISIBLE_DEVICES=$G0 FFPP_BKS=$BK FFPP_OUT=$E/quality.json $PE $TS/ffpp_quality.py 0 ;;
tryon)
  if [ $IMAGE = 1 ]; then SET=$B/vivid_mid90; else SET=$B/vivid_unpaired90; fi
  CUDA_VISIBLE_DEVICES=$G0 $PE $TS/eval_tryon_dino.py --set $SET --pred-dirs $P/base $P/refgap --out $E/dino.json
  CUDA_VISIBLE_DEVICES=$G0 $PE $TS/eval_tryon_keep_pc.py --set $SET --pred-dirs $P/base $P/refgap --out $E/keep.json ;;
bgswap)
  CUDA_VISIBLE_DEVICES=$G0 $PE $TS/eval_taskswap.py --task bg --set $B/bg_ds_static --pred-dirs $P/base $P/refgap --out $E/bg.json ;;
*) echo "unknown task $TASK"; exit 1 ;;
esac
$PE $EV/collect_scores.py $TASK $BK
log done

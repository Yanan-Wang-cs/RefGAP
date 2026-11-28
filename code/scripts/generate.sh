#!/bin/bash
# Generate one (task, backbone, arm) cell of the main table.
#   bash scripts/generate.sh <task> <backbone> <arm>
#     task     : headswap | faceswap | tryon | bgswap
#     backbone : klein | kleinb | omnigen2 | qwen | vace | loom | joyai
#     arm      : base | refgap | profile
#                profile = base model with reference-attention logging (no bias), for the layer rule (README Sec. 5.3);
#                headswap only, default list = the 40-clip validation split; diagnostics in <out>/diag/<clip>.json
#   env: GPU=0  LIST=<clip list, default = the paper's full set>  SHARD=i/n (round-robin part i of n)
#        PORT=<free port for torchrun / accelerate / the JoyAI server>
# Output: $REFGAP_OUT/<task>/<backbone>/<arm>/  (images: <clip>.png, videos: <clip>.mp4). Existing outputs are skipped,
# so an interrupted run can simply be restarted.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
TASK=${1:?task}; BK=${2:?backbone}; ARM=${3:?arm}
GPU=${GPU:-0}; PORT=${PORT:-$((29500 + GPU))}
OUT=$REFGAP_OUT/$TASK/$BK/$ARM
case $ARM in
  base) CFG="" ;;
  refgap) CFG=$(refgap_cfg $BK) ;;
  profile) [ $TASK = headswap ] || { echo "profile runs on headswap (validation split)"; exit 1; }
           CFG="0,all,head,diag=$OUT/diag" ;;   # zero bias on every layer: only logs rho_edit / rho_keep per layer and step
  *) echo "arm must be base|refgap|profile"; exit 1 ;;
esac
mkdir -p "$OUT" "$REFGAP_OUT/logs"
LOG=$REFGAP_OUT/logs/${TASK}_${BK}_${ARM}${SHARD:+_$(echo $SHARD | tr / of)}.log
B=$REFGAP_DATA/benchmarks; L=$REFGAP_ROOT/lists; I=$REFGAP_ROOT/refgap/imgedit; T=$REFGAP_ROOT/refgap/tasks
PY_IMG=$REFGAP_VENVS/omnigen2/bin/python; PY_LOOM=$REFGAP_VENVS/loom/bin/python
export CUDA_VISIBLE_DEVICES=$GPU

# ---- task data: set root, default list, prompts (exactly as in the paper runs)
case $TASK in
  headswap) SET=$REFGAP_HSB; DEF_LIST=$L/headswap_test1040.txt; [ $ARM = profile ] && DEF_LIST=$L/headswap_val40.txt ;;
  faceswap) SET=$B/ffpp_faceswap_full_crop; DEF_LIST=$SET/list.txt ;;
  tryon)    SET=$B/vivid_unpaired90; DEF_LIST=$SET/list.txt ;;
  bgswap)   SET=$B/bg_ds_static; DEF_LIST=$L/bgswap150.txt ;;
  *) echo "unknown task $TASK"; exit 1 ;;
esac
LIST=${LIST:-$DEF_LIST}
if [ -n "${SHARD:-}" ]; then   # round-robin shard i/n of the list
  k=${SHARD%/*}; n=${SHARD#*/}; SL=$OUT/.list_${k}of$n.txt
  awk -v k=$k -v n=$n 'NF && (NR-1)%n==k' "$LIST" > "$SL"; LIST=$SL
fi
VID_PROMPT_FACE="Replace the face of the person in the video with the face in the image. Keep the head pose, expression, hair, clothing and background unchanged."
VID_PROMPT_TRYON="Replace the clothes the person is wearing in the video with the garment in the image. Keep the person's identity, pose and the background unchanged."
VID_PROMPT_BG="Replace the background of the video with the scene in the image. Keep the person in the video exactly unchanged."
HEAD_PROMPT="Replace the person head in the video with the head in the image."

echo "[gen] $TASK/$BK/$ARM  steer='${CFG}'  list=$LIST ($(grep -c . $LIST) clips)  gpu=$GPU" | tee -a $LOG

# ---------------------------------------------------------------- image backbones (edit one frame)
img_backend() { case $BK in klein) echo klein ;; kleinb) echo kleinb ;; omnigen2) echo omnigen2 ;; qwen) echo qwen ;; esac; }
img_py() { [ $BK = qwen ] && echo $PY_LOOM || echo $PY_IMG; }
img_headswap() {   # middle frame of the driving video + reference image
  local env=FLUX2_STEER args=""
  case $BK in
    klein)    S=$I/flux2_klein_headswap.py; args="--model $REFGAP_MODELS/FLUX.2-klein-4B" ;;
    kleinb)   S=$I/flux2_klein_headswap.py; args="--model $REFGAP_MODELS/FLUX.2-klein-base-4B --steps 50 --cfg 4.0" ;;
    omnigen2) S=$I/omnigen2_headswap.py; env=OMNI_STEER; args="--model $REFGAP_MODELS/OmniGen2" ;;
    qwen)     S=$I/qwen_edit_headswap.py; env=QWEN_STEER; args="--model $REFGAP_MODELS/Qwen-Image-Edit-2509 --native --steps 20" ;;
  esac
  env HS_DATA=$SET $env="$CFG" $(img_py) $S --list $LIST --out $OUT $args
}
img_task() {   # faceswap (frame 16 of 33), bgswap (frame 40 of 65), tryon (ViViD-90 frame map)
  local extra=""; [ $BK = qwen ] && extra="--native"
  [ $BK = kleinb ] && extra="--model $REFGAP_MODELS/FLUX.2-klein-base-4B --steps 50 --cfg 4.0"
  case $TASK in
    faceswap) env EDIT_STEER="$CFG" $(img_py) $T/edit_task_swap.py --backend $(img_backend) --task face --set $SET --list $LIST --out $OUT --no_blackout $extra ;;
    bgswap)   env EDIT_STEER="$CFG" $(img_py) $T/edit_task_swap.py --backend $(img_backend) --task bg --set $SET --list $LIST --out $OUT --no_blackout $extra ;;
    tryon)    local M=$B/vivid_mid90
              env EDIT_STEER="$CFG" $(img_py) $T/edit_task_tryon.py --backend $(img_backend) --task tryon --set $SET --list $LIST --frame_map $M/frame_idx.txt --out $OUT --no_blackout $extra ;;
  esac
}

# ---------------------------------------------------------------- Wan-VACE 1.3B
run_vace() {  # $1 frames, $2 prompt (empty = VACE default "A person is talking in the real world")
  cd $REFGAP_ROOT/third_party/VACE
  env VACE_STEER="$CFG" $REFGAP_VENVS/vace/bin/python -m torch.distributed.run --nproc_per_node=1 --master_port=$PORT \
    vace/directswap_swap_generation.py --input_dir $SET/vace_input --mask_dir $SET/vace_mask --ref_dir $SET/ref --out_dir $OUT \
    --model_name vace-1.3B --ckpt_dir $REFGAP_MODELS/Wan2.1-VACE-1.3B --size 480p --frame_num $1 --frame_num_auto --sample_steps 30 \
    --skip_existing --list $LIST ${2:+--prompt "$2"}
}

# ---------------------------------------------------------------- LoomVideo
run_loom() {  # $1 video subdir, $2 mask subdir, $3 prompt, [$4 W $5 H]
  cd $REFGAP_ROOT/third_party/LoomVideo
  env LOOM_STEER="$CFG" LOOM_STEER_DILATE=1 $REFGAP_VENVS/loom/bin/accelerate launch --num_processes=1 --main_process_port $PORT \
    scripts/inference/generate_batch.py --config_path configs/inference/generation.yaml --ckpt_path checkpoints/LoomVideo/RL \
    --ref_dir $SET/ref --video_dir $SET/$1 --mask_dir $SET/$2 --list $LIST --prompt "$3" --output_dir $OUT \
    --num_inference_steps 50 --seed 0 ${4:+--width $4} ${5:+--height $5}
}

# ---------------------------------------------------------------- JoyAI-Video-Edit (resident server + websocket client)
run_joyai() {  # $1 video subdir, $2 query-mask subdir, $3 ref-mask subdir (or ""), $4 prompt, $5 W, $6 H, $7 frames
  local R=$REFGAP_ROOT/third_party/JoyAI-Video-Edit PY=$REFGAP_VENVS/joyai/bin/python TMP=$OUT/.joy
  mkdir -p $TMP; local CF=$TMP/cfg.txt MF=$TMP/mask.txt RF=$TMP/refmask.txt
  echo "$CFG" > $CF; : > $MF; : > $RF
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1; then echo "[gen] port $PORT is already in use; pick another PORT"; exit 1; fi
  # own process group, so the whole server tree (bash -> python) can be stopped at the end
  ( cd $R && exec env JOY_STEER_FILE=$CF JOY_STEER_MASK_FILE=$MF JOY_STEER_REFMASK_FILE=$RF JOYOMNI_CUDA_GRAPH_OVERRIDE=0 JOYOMNI_RECORD_DIR=$TMP/recordings \
      PATH=$REFGAP_VENVS/joyai/bin:$PATH setsid bash deploy/run_server.sh --port $PORT --no-use-pe > $TMP/server.log 2>&1 < /dev/null ) &
  sleep 2; local PGID; PGID=$(ps -o pgid= -p $(pgrep -f "run_server.sh --port $PORT" | head -1) | tr -d ' ')
  trap "kill -TERM -- -$PGID 2>/dev/null || true; for i in \$(seq 1 30); do pgrep -g $PGID >/dev/null || break; sleep 2; done; kill -KILL -- -$PGID 2>/dev/null || true" EXIT   # set -e: every command must succeed
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 6; done   # first load takes ~8 min
  curl -sf http://127.0.0.1:$PORT/health >/dev/null || { echo "[gen] JoyAI server did not start, see $TMP/server.log"; exit 1; }
  while read -r f; do n=${f%.mp4}; n=${n%.jpg}; [ -n "$n" ] || continue; [ -s $OUT/$n.mp4 ] && continue
    echo "$SET/$2/$n.mp4" > $MF; [ -n "$3" ] && echo "$SET/$3/$n.png" > $RF
    $PY $R/bench/ws_client.py --video $SET/$1/$n.mp4 --prompt "$4" --ref-image $SET/ref/$n.jpg --port $PORT \
      --width $5 --height $6 --steps 2 --max-temporal-ids 8 --max-frames $7 --seed 42 --timeout 1800 \
      --out-dir $TMP/tmp --out-file $OUT/$n.mp4 2>&1 | tail -1 || echo "[gen] FAILED $n (rerun the same command to retry)"   # 1st request compiles: slow
  done < $LIST
  if [ $ARM = profile ]; then   # the server writes a clip's diagnostics when the next clip starts: one extra request flushes the last clip
    n=$(grep -m1 . $LIST); n=${n%.mp4}; n=${n%.jpg}; echo "$SET/$2/__flush__.mp4" > $MF
    $PY $R/bench/ws_client.py --video $SET/$1/$n.mp4 --prompt "$4" --ref-image $SET/ref/$n.jpg --port $PORT \
      --width $5 --height $6 --steps 2 --max-temporal-ids 8 --max-frames $7 --seed 42 --timeout 1800 \
      --out-dir $TMP/tmp --out-file $TMP/flush.mp4 2>&1 | tail -1 || true
  fi
  rm -rf $TMP/recordings $TMP/tmp   # the server records every request; not needed
}

{
case $BK in
  klein|kleinb|omnigen2|qwen) [ $TASK = headswap ] && img_headswap || img_task ;;
  vace) case $TASK in
          headswap) run_vace 121 "" ;;
          faceswap) run_vace 33 "" ;;
          tryon)    run_vace 65 "A person wearing the garment shown in the reference image." ;;
          bgswap)   run_vace 65 "The same person in front of the scene shown in the reference image." ;;
        esac ;;
  loom) case $TASK in
          headswap) run_loom inpaint inpaint_head_mask "$HEAD_PROMPT" ;;
          faceswap) run_loom src vace_mask "$VID_PROMPT_FACE" 512 512 ;;
          tryon)    run_loom src vace_mask "$VID_PROMPT_TRYON" 640 832 ;;
          bgswap)   run_loom src vace_mask "$VID_PROMPT_BG" 512 512 ;;
        esac ;;
  joyai) case $TASK in
          headswap) run_joyai inpaint inpaint_head_mask ref_head_mask "$HEAD_PROMPT" 512 512 121 ;;
          faceswap) run_joyai src vace_mask "" "$VID_PROMPT_FACE" 512 512 33 ;;
          tryon)    run_joyai src vace_mask "" "$VID_PROMPT_TRYON" 624 832 65 ;;
          bgswap)   run_joyai src vace_mask "" "$VID_PROMPT_BG" 512 512 65 ;;
        esac ;;
  *) echo "unknown backbone $BK"; exit 1 ;;
esac
} 2>&1 | tee -a $LOG
echo "[gen] done: $(ls $OUT | grep -cE '^[^_].*[0-9a-z]\.(png|mp4)$' || true) outputs in $OUT" | tee -a $LOG

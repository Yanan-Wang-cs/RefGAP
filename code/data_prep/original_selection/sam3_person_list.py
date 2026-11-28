# -*- coding: utf-8 -*-
"""SAM3 'person' 分割 (列表版, 不移动文件): --list 里每条 <name> 读 <src_dir>/<name>.mp4 → <out_dir>/<name>.mp4 (所有 person id 并集, 白=人) + <out_dir>/<name>.json (id 数/逐 id 面积/逐帧 id 一致性).
用法: cd tools/sam3 && .venv/bin/python sam3_person_list.py --src-dir D --list L --out-dir O"""
import os, sys, json, argparse, glob, subprocess, tempfile, numpy as np, cv2, torch, sam3
from sam3.model_builder import build_sam3_video_predictor
ap = argparse.ArgumentParser(); ap.add_argument("--src-dir", required=True); ap.add_argument("--list", required=True); ap.add_argument("--out-dir", required=True); a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True); names = [l.strip() for l in open(a.list) if l.strip()]
predictor = build_sam3_video_predictor(gpus_to_use=[torch.cuda.current_device()])
def propagate(sid):
    out = {}
    for r in predictor.handle_stream_request(request=dict(type="propagate_in_video", session_id=sid)): out[r["frame_index"]] = r["outputs"]
    return out
def write(p, frames, fps=24):
    tmp = tempfile.mkdtemp()
    for i, f in enumerate(frames): cv2.imwrite(f"{tmp}/{i:05d}.png", f)
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", p], check=True); subprocess.run(["rm", "-rf", tmp])
for n in names:
    op = f"{a.out_dir}/{n}.mp4"
    if os.path.exists(op): print("exists", n, flush=True); continue
    vp = f"{a.src_dir}/{n}.mp4"
    try:
        sid = predictor.handle_request(request=dict(type="start_session", resource_path=vp))["session_id"]
        predictor.handle_request(request=dict(type="reset_session", session_id=sid))
        predictor.handle_request(request=dict(type="add_prompt", session_id=sid, frame_index=0, text="person"))
        outs = propagate(sid); predictor.handle_request(request=dict(type="close_session", session_id=sid))
    except Exception as e:
        print("FAIL", n, repr(e)[:120], flush=True); json.dump({"name": n, "error": repr(e)[:200]}, open(f"{a.out_dir}/{n}.json", "w")); continue
    idx = sorted(outs); frames = []; ids_per_frame = []; area = {}
    for i in idx:
        o = outs[i]; ids = list(map(int, o["out_obj_ids"])); m = np.asarray(o["out_binary_masks"]).astype(bool)
        if m.ndim == 2: m = m[None]
        u = np.zeros(m.shape[-2:], bool)
        for k, oid in enumerate(ids): u |= m[k]; area[oid] = area.get(oid, 0.0) + float(m[k].mean())
        frames.append(cv2.cvtColor((u * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)); ids_per_frame.append(sorted(ids))
    write(op, frames); tot = sum(area.values()) or 1.0
    info = {"name": n, "n_frames": len(idx), "ids": sorted(area), "area_frac": {str(k): v / len(idx) for k, v in area.items()}, "dominant_share": max(area.values()) / tot if area else 0.0, "ids_consistent": all(x == ids_per_frame[0] for x in ids_per_frame), "union_area": float(np.mean([f[..., 0].mean() / 255 for f in frames]))}
    json.dump(info, open(f"{a.out_dir}/{n}.json", "w")); print(n, len(info["ids"]), "ids dom=%.2f area=%.3f" % (info["dominant_share"], info["union_area"]), flush=True)
predictor.shutdown()

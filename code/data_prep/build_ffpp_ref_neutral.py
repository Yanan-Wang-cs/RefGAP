# -*- coding: utf-8 -*-
"""FF++ 换脸: 为每对 <tgt>_<src> 从源视频里挑"表情最中性"的一帧做参考 (mediapipe blendshape 幅度最小, 优先闭嘴不眨眼), 按 build_ffpp 同样边距裁剪.
输出 <set>_neutral/ref/<name>.jpg, 其余子目录 symlink 到原集合. 用法: python build_ffpp_ref_neutral.py"""
import os, sys, glob, cv2, numpy as np
sys.path.insert(0, os.environ["REFGAP_ROOT"] + "/eval/lib"); import eval_mediapipe as EM
F = os.environ["REFGAP_DATA"] + "/benchmarks/FFpp"; O = f"{F}/original_sequences/youtube/c23/videos"
S = os.environ.get("FFPP_SET", os.environ["REFGAP_DATA"] + "/benchmarks/ffpp_faceswap"); N = S + "_neutral"   # FFPP_SET 可指定 full 集
os.makedirs(f"{N}/ref", exist_ok=True)
for sub in ["src", "vace_input", "vace_mask", "person_mask", "gallery", "list.txt"]:
    if not os.path.exists(f"{N}/{sub}"): os.symlink(f"{S}/{sub}", f"{N}/{sub}")
det, mp = EM.make_detector(EM.DEFAULT_MODEL)
def score(bgr):
    r = EM.detect(det, mp, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if r is None: return None
    bs, named, lm, _ = r; H, W = bgr.shape[:2]
    x0, y0 = lm[:, 0].min(), lm[:, 1].min(); x1, y1 = lm[:, 0].max(), lm[:, 1].max()
    if x1 <= 1.5 and y1 <= 1.5: x0, x1, y0, y1 = x0 * W, x1 * W, y0 * H, y1 * H   # 归一化坐标
    mag = float(np.linalg.norm(np.asarray(bs))) + 2.0 * named.get("jawOpen", 0) + 1.0 * EM.blink_signal(named)
    return mag, (int(x0), int(y0), int(x1), int(y1))
names = [l.strip() for l in open(f"{S}/list.txt") if l.strip()]; done = 0
if len(sys.argv) > 1:   # --shard k/n: 并行分片
    k, n = map(int, sys.argv[1].split("/")); names = names[k::n]
for name in names:
    out = f"{N}/ref/{name}.jpg"
    if os.path.exists(out): done += 1; continue
    tgt, src = name.split("_"); c = cv2.VideoCapture(f"{O}/{src}.mp4"); nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); best = None
    for i in range(0, min(nf, 300), 10):
        c.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = c.read()
        if not ok: continue
        s = score(f)
        if s is None: continue
        if best is None or s[0] < best[0]: best = (s[0], i, f, s[1])
    c.release()
    if best is None:   # MediaPipe finds no face in the sampled frames: keep the frame-0 face crop of build_ffpp.py (as in the paper)
        import shutil; shutil.copy(f"{S}/ref/{name}.jpg", out); done += 1; print("nofrace", name, "-> frame-0 ref", flush=True); continue
    _, i, f, (x0, y0, x1, y1) = best; w, h = x1 - x0, y1 - y0
    crop = f[max(0, y0 - h // 2):y1 + h // 3, max(0, x0 - w // 3):x1 + w // 3]
    cv2.imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 95]); done += 1; print("ref", name, "frame", i, "mag %.2f" % best[0], flush=True)
print("REF_NEUTRAL_DONE", done)

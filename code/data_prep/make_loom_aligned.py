# LoomVideo 换头输出按 24fps 重采样 (源 16fps, 5s 上限): 输出第 k 帧 ↔ GT 第 round(2k/3) 帧 (实测 30→20, 60→40, 90→60, 120→80).
# 生成与 Loom 输出逐帧对齐的 GT / GT 头 mask: out/{gt_frames,gt_masks}/<clip>.mp4 (121 帧). 用法: python make_loom_aligned.py <list> <out> [nproc]
import sys, os, cv2, subprocess, numpy as np
from multiprocessing import Pool
T = os.environ["REFGAP_HSB"]; L, O = sys.argv[1], sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 16
def rd(p):
    c = cv2.VideoCapture(p); fr = []
    while True:
        ok, f = c.read()
        if not ok: break
        fr.append(f)
    return fr
def one(n):
    for sub, crf in (("gt_frames", "8"), ("gt_masks", "0")):
        o = f"{O}/{sub}/{n}.mp4"
        if os.path.exists(o): continue
        fr = rd(f"{T}/{sub}/{n}.mp4"); K = len(fr); idx = [min(int(round(2 * k / 3)), K - 1) for k in range(K)]
        h, w = fr[0].shape[:2]; p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-threads", str(max(1, (h + 15) // 16 // 2)), "-pix_fmt", "yuv420p", "-crf", crf, o + ".tmp.mp4"], stdin=subprocess.PIPE)
        for i in idx: p.stdin.write(fr[i].tobytes())
        p.stdin.close(); p.wait(); os.rename(o + ".tmp.mp4", o)
    return n
if __name__ == "__main__":
    for s in ("gt_frames", "gt_masks"): os.makedirs(f"{O}/{s}", exist_ok=True)
    names = sorted({l.strip().replace(".mp4", "") for l in open(L) if l.strip()})
    with Pool(NP) as pool: done = list(pool.imap_unordered(one, names))
    print(f"aligned {len(done)} clips -> {O}")

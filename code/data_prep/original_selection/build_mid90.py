# -*- coding: utf-8 -*-
"""建 ViViD 中间帧图像集: 逐片段选“离中间最近且服装 mask 有效”的帧。
   目标帧 = min(32, nframes-1); 若该帧 mask 无效, 向两侧等距搜索最近的有效帧。
   有效 = mask 面积 >= 1% 画幅 (够定出服装外接框)。输出 frame_idx.txt 供生成端用同一帧。"""
import cv2, os, numpy as np
B = os.environ["REFGAP_DATA"] + "/benchmarks"
SRC, DST = B + "/vivid_unpaired90", B + "/vivid_mid90"
for d in ("src", "mask", "ref"):
    os.makedirs(f"{DST}/{d}", exist_ok=True)
names = [l.strip().replace(".mp4", "") for l in open(f"{SRC}/list.txt") if l.strip()]

def mask_frames(p):
    c = cv2.VideoCapture(p); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127)
    c.release(); return out

rows, moved = [], []
for n in names:
    M = mask_frames(f"{SRC}/cloth_mask/{n}.mp4")
    nf = len(M)
    tgt = min(32, nf - 1)
    valid = [i for i, m in enumerate(M) if m.mean() >= 0.01]
    if not valid:
        rows.append((n, tgt, nf, "无有效帧")); continue
    idx = min(valid, key=lambda i: (abs(i - tgt), i))
    if idx != tgt: moved.append((n, tgt, idx, round(float(M[tgt].mean()), 4), round(float(M[idx].mean()), 4)))
    c = cv2.VideoCapture(f"{SRC}/src/{n}.mp4"); c.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, s = c.read(); c.release()
    if not ok: rows.append((n, idx, nf, "src 读帧失败")); continue
    cv2.imwrite(f"{DST}/src/{n}.jpg", s, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(f"{DST}/mask/{n}.png", (M[idx].astype(np.uint8) * 255))
    if not os.path.exists(f"{DST}/ref/{n}.jpg"):
        import shutil; shutil.copy(f"{SRC}/ref/{n}.jpg", f"{DST}/ref/{n}.jpg")
    rows.append((n, idx, nf, "ok"))

ok = [r for r in rows if r[3] == "ok"]
open(f"{DST}/list.txt", "w").write("\n".join(r[0] for r in ok) + "\n")
open(f"{DST}/frame_idx.txt", "w").write("\n".join(f"{r[0]} {r[1]}" for r in ok) + "\n")
open(f"{DST}/notes.txt", "w").write(
    "逐片段帧号 = 离 min(32, nframes-1) 最近且服装 mask 面积 >=1% 的帧\n"
    + "\n".join(f"{n}\t目标帧{t}(面积{at}) -> 实用帧{i}(面积{ai})" for n, t, i, at, ai in moved)
    + ("\n" if moved else "") + "\n".join(f"{r[0]}\t{r[3]}" for r in rows if r[3] != "ok") + "\n")
print("保留 %d / %d" % (len(ok), len(names)))
print("偏离目标帧的片段 %d 条:" % len(moved))
for m in moved: print("   ", m)
print("失败:", [r for r in rows if r[3] != "ok"])

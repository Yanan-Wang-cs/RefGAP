# -*- coding: utf-8 -*-
"""FF++ 换脸画质, 与论文其余任务同口径。
  non-face LPIPS : 两边人脸区都置为输入的人脸像素, 只比非人脸区与输入的差异
                   (= 换头的 region-split LPIPS / 换装的 non-garment LPIPS / 换背景的 subject LPIPS)
  tLPIPS         : 输出相邻采样帧之间的 LPIPS(闪烁), 仅视频骨干
用法: FFPP_BKS="klein vace" FFPP_OUT=out.json ffpp_quality.py <n条|0=全部> [stride]   (reads $REFGAP_OUT/faceswap/<backbone>/{base,refgap})
"""
import os, sys, cv2, numpy as np, torch, lpips, json, collections
F=os.environ.get("FFPP_PRED_ROOT", os.environ["REFGAP_OUT"] + "/faceswap")   # <root>/<backbone>/<arm>/
B=os.environ["REFGAP_DATA"] + "/benchmarks/ffpp_faceswap_full_crop"
BKS=os.environ.get("FFPP_BKS", "vace loom joyai qwen klein kleinb omnigen2").split()
VIDEO={"vace","loom","joyai"}
NLIM=int(sys.argv[1]); STRIDE=int(sys.argv[2]) if len(sys.argv)>2 else 8
OUT=os.environ.get("FFPP_OUT","/tmp/ffpp_quality.json")
dev="cuda" if torch.cuda.is_available() else "cpu"
net=lpips.LPIPS(net="alex").to(dev).eval()
def t(im): return (torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/127.5-1).unsqueeze(0)
def grab(p, idx):
    """按索引取帧, 不整片解码。"""
    if p is None: return {}
    if not p.endswith(".mp4"):
        im=cv2.imread(p); return {i:im for i in idx} if im is not None else {}
    c=cv2.VideoCapture(p); out={}
    for i in idx:
        c.set(cv2.CAP_PROP_POS_FRAMES, i); ok,f=c.read()
        if ok: out[i]=f
    c.release(); return out
def nframes(p):
    if p is None or not p.endswith(".mp4"): return 1
    c=cv2.VideoCapture(p); n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.release(); return max(n,1)
def ffind(d,n):
    for e in (".mp4",".png",".jpg"):
        if os.path.exists(f"{d}/{n}{e}"): return f"{d}/{n}{e}"
    return None
names=[l.strip() for l in open(f"{B}/list.txt") if l.strip()]
if NLIM: names=names[:NLIM]
# src / mask 只解码一次, 七骨干共用
SRC={}; MSK={}; PICK={}
for n in names:
    sp=f"{B}/src/{n}.mp4"; mp=f"{B}/vace_mask/{n}.mp4"
    if not (os.path.exists(sp) and os.path.exists(mp)): continue
    N=min(nframes(sp), nframes(mp)); idx=list(range(0,N,STRIDE)); mid=N//2
    need=sorted(set(idx+[mid]))
    s=grab(sp,need); m=grab(mp,need)
    if not s or not m: continue
    SRC[n]=s; MSK[n]=m; PICK[n]=(idx,mid)
print(f"预读 {len(SRC)}/{len(names)} 条 src+mask", flush=True)
res={}
for bk in BKS:
    per={}
    for arm in ("base","refgap"):
        d=f"{F}/{bk}/{arm}"
        if not os.path.isdir(d): continue
        nf_, tl_ = [], []
        per_clip = {}
        for n in SRC:
            op=ffind(d,n)
            if not op: continue
            idx, mid = PICK[n]
            use = idx if (bk in VIDEO and op.endswith(".mp4")) else [mid]
            of = grab(op, use) if op.endswith(".mp4") else {mid: cv2.imread(op)}
            seq=[]
            for i in use:
                o=of.get(i); s=SRC[n].get(i); m=MSK[n].get(i)
                if o is None or s is None or m is None: continue
                if o.shape!=s.shape: o=cv2.resize(o,(s.shape[1],s.shape[0]))
                M=(cv2.resize(m,(s.shape[1],s.shape[0]))>127).astype(np.float32)
                oc=(o*(1-M)+s*M).astype(np.uint8)
                with torch.no_grad(): nf_.append(net(t(oc).to(dev), t(s).to(dev)).item())
                seq.append(o)
            cl = [x for x in nf_[len(nf_)-len(seq):]] if seq else []
            tv = None
            if bk in VIDEO and len(seq)>1:
                with torch.no_grad():
                    tv = float(np.mean([net(t(seq[k]).to(dev), t(seq[k+1]).to(dev)).item()
                                        for k in range(len(seq)-1)]))
                tl_.append(tv)
            if cl: per_clip[n] = [float(np.mean(cl)), tv]
        per[arm]=dict(n_frames=len(nf_), nonface_lpips=float(np.mean(nf_)) if nf_ else None,
                      n_clips=len(tl_), tlpips=float(np.mean(tl_)) if tl_ else None,
                      per_clip=per_clip)
    res[bk]=per
    b,g=per.get("base",{}),per.get("refgap",{})
    f1=lambda v: "  --  " if v is None else f"{v:.4f}"
    print(f"{bk:11s} non-face LPIPS {f1(b.get('nonface_lpips'))} -> {f1(g.get('nonface_lpips'))}"
          f"   tLPIPS {f1(b.get('tlpips'))} -> {f1(g.get('tlpips'))}", flush=True)
json.dump(res, open(OUT,"w"), indent=1)
print("写出", OUT, flush=True)

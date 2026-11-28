# -*- coding: utf-8 -*-
"""[逐条版, 供主表配对区间] 非配对换装的保持指标: 输出与输入 src 在 cloth mask(膨胀 15) 之外的 LPIPS / L1 (越低越好), 视频取 stride 帧. 用法: python eval_tryon_keep.py --set SET --pred-dirs A B ... [--stride 4]"""
import os, sys, glob, argparse, cv2, numpy as np, torch, lpips
ap=argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--pred-dirs", nargs="+", required=True); ap.add_argument("--stride", type=int, default=4); ap.add_argument("--out", required=True); a=ap.parse_args()
import json; DEV="cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(int(os.environ.get("NTHR","4")))
S=a.set; video=os.path.isdir(f"{S}/cloth_mask"); names=[l.strip().rsplit(".",1)[0] for l in open(f"{S}/list.txt") if l.strip()]
L=lpips.LPIPS(net="alex").to(DEV).eval(); k=np.ones((15,15),np.uint8)
def frames(p, st):
    if p.endswith((".jpg",".png")): return {0: cv2.imread(p)}
    c=cv2.VideoCapture(p); i=0; out={}
    while True:
        ok,f=c.read()
        if not ok: break
        if i%st==0: out[i]=f
        i+=1
    c.release(); return out
def t(x): return torch.from_numpy(x[:,:,::-1].copy()).permute(2,0,1)[None].float().to(DEV)/127.5-1
RES={}
for d in a.pred_dirs:
    lp=[]; l1=[]; n=0; pcl={}
    for nm in names:
        pf=glob.glob(f"{d}/{nm}.mp4")+glob.glob(f"{d}/{nm}.png"); 
        if not pf: continue
        P=frames(pf[0], a.stride); Sf=frames(f"{S}/src/{nm}.mp4" if video else f"{S}/src/{nm}.jpg", a.stride); M=frames(f"{S}/cloth_mask/{nm}.mp4", a.stride) if video else {0: cv2.imread(f"{S}/mask/{nm}.png")}
        c0=len(lp)
        for i,p in P.items():
            if i not in Sf or i not in M: continue
            s=Sf[i]; p=cv2.resize(p,(s.shape[1],s.shape[0])); m=cv2.dilate((cv2.cvtColor(M[i],cv2.COLOR_BGR2GRAY)>127).astype(np.uint8),k)>0
            keep=~m
            if keep.sum()<100: continue
            mk=torch.from_numpy(keep).float().to(DEV)[None,None]
            with torch.no_grad(): dm=L(t(p)*mk, t(s)*mk).item()
            lp.append(dm); l1.append(float(np.abs(p.astype(np.float32)-s.astype(np.float32))[keep].mean()))
        if len(lp)>c0: pcl[nm]=float(np.mean(lp[c0:]))
        n+=1
    print(f"{os.path.basename(d.rstrip('/')):22s} n={n} keep_lpips={np.mean(lp):.4f} keep_l1={np.mean(l1):.2f}", flush=True); RES[d]=pcl
json.dump(RES, open(a.out,"w"))

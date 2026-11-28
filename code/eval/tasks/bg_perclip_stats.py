import os
import json,random,numpy as np
N=os.environ["REFGAP_OUT"]
COMMON=set(json.load(open(N+"/bgswap4/joyai_v3/eval150_perclip.json"))["base"]["names"])
def boot(d,n=2000):
    d=np.array(d); r=random.Random(0); bs=sorted(np.mean([d[r.randrange(len(d))] for _ in range(len(d))]) for _ in range(n)); return bs[50],bs[1949]
def arm(f,a):
    e=json.load(open(N+"/"+f))[a]; L=len(e["names"]); o={}
    for k in ("dino","keep_lpips","keep_l1","id_src"): o[k]={n:v for n,v in zip(e["names"][:len(e[k])],e[k]) if n in COMMON}
    return o
BG={"JoyAI-Video-Edit":("bgswap4/joyai_v3/eval150_perclip.json","gap","bgswap4/joyai_fb/eval_xfer_perclip.json","fb"),
    "Qwen-Image-Edit":("bgswap5/qwen_native/eval150_perclip.json","gap","bgswap5/qwen_native/eval_xfer_perclip.json","fb2.0"),
    "FLUX.2-klein":("bgswap5/klein_v3_srcin/eval_fix_perclip.json","gap_fix","bgswap5/klein_v3_srcin/eval_fb2_perclip.json","fb2"),
    "FLUX.2-klein-base":("bgswap5/kleinb_v3_srcin/eval_fix_perclip.json","gap_fix","bgswap5/kleinb_v3_srcin/eval_xfer_perclip.json","fb2.0"),
    "Wan-VACE":("bgswap4/vace_v3/eval150_perclip.json","gap",None,None),"LoomVideo":("bgswap4/loom_v3/eval150_perclip.json","gap",None,None),
    "OmniGen2":("bgswap5/omnigen2_v3_srcin/eval150_perclip.json","gap",None,None)}
out={}
for bk,(f,ga,ff,fa) in BG.items():
    b=arm(f,"base"); g=arm(f,ga); r={}
    for k in ("dino","keep_lpips","keep_l1","id_src"):
        r[k+"_base"]=float(np.mean(list(b[k].values()))); r[k+"_gap"]=float(np.mean(list(g[k].values()))); r["n_"+k]=(len(b[k]),len(g[k]))
    ks=sorted(set(b["dino"])&set(g["dino"])); d=[g["dino"][k]-b["dino"][k] for k in ks]; lo,hi=boot(d); r["dino_delta"]=float(np.mean(d)); r["dino_ci"]=[lo,hi]; r["n_pair"]=len(ks)
    ks=sorted(set(b["keep_lpips"])&set(g["keep_lpips"])); d=[g["keep_lpips"][k]-b["keep_lpips"][k] for k in ks]; lo,hi=boot(d); r["keep_delta"]=float(np.mean(d)); r["keep_ci"]=[lo,hi]
    if ff:
        c=arm(ff,fa); ks=sorted(set(g["dino"])&set(c["dino"])); d=[g["dino"][k]-c["dino"][k] for k in ks]; lo,hi=boot(d); r["presc_minus_const"]=float(np.mean(d)); r["pmc_ci"]=[lo,hi]; r["const_dino"]=float(np.mean([c["dino"][k] for k in ks]))
        ks2=sorted(set(c["dino"])&set(b["dino"])); d2=[c["dino"][k]-b["dino"][k] for k in ks2]; lo2,hi2=boot(d2); r["const_minus_base"]=float(np.mean(d2)); r["cmb_ci"]=[lo2,hi2]
    out[bk]=r
    print(f"{bk:18s} n={r['n_pair']} DINO {r['dino_base']:.3f}->{r['dino_gap']:.3f} Δ{r['dino_delta']:+.3f} CI[{r['dino_ci'][0]:+.3f},{r['dino_ci'][1]:+.3f}] | keep {r['keep_lpips_base']:.4f}->{r['keep_lpips_gap']:.4f} Δ{r['keep_delta']:+.4f} CI[{r['keep_ci'][0]:+.4f},{r['keep_ci'][1]:+.4f}] | L1 {r['keep_l1_base']:.1f}->{r['keep_l1_gap']:.1f} | id_src {r['id_src_base']:.3f}->{r['id_src_gap']:.3f} (n {r['n_id_src']})"+(f" | presc−const {r['presc_minus_const']:+.3f} [{r['pmc_ci'][0]:+.3f},{r['pmc_ci'][1]:+.3f}] const {r['const_dino']:.3f}; const−base {r['const_minus_base']:+.3f} [{r['cmb_ci'][0]:+.3f},{r['cmb_ci'][1]:+.3f}]" if ff else ""))
json.dump(out,open(os.environ["REFGAP_OUT"] + "/bg150_perclip_stats.json","w"),indent=1)

# -*- coding: utf-8 -*-
"""换背景配对分析(按身份聚类): 先在身份内平均 Δ, 再对身份求 CI。
逐条 CI 会因为同一人多条近重复片段而虚假变窄, 这里给诚实区间。
用法: python bg_ci_cluster.py [tag...]"""
import json, os, sys, re, collections, numpy as np
N=os.environ["REFGAP_OUT"]
DIRS={"klein":"bgswap5/klein_v3_srcin","klein-base":"bgswap5/kleinb_v3_srcin","OmniGen2":"bgswap5/omnigen2_v3_srcin",
      "Qwen":"bgswap5/qwen_native","VACE":"bgswap4/vace_v3","Loom":"bgswap4/loom_v3","JoyAI":"bgswap4/joyai_v3"}
TAGS = sys.argv[1:] or ["eval180","eval150","eval70"]
DELTA=0.02
def ident(n):
    if n.startswith('Clip+'):
        p=n.split('+'); return '+'.join(p[1:3]) if len(p)>=3 else n
    m=re.match(r'^(ID_\d+)_', n)
    if m: return m.group(1)
    m=re.match(r'^([A-Z]+_[A-Za-z0-9]+)_', n)
    if m: return m.group(1)
    return n.split('_')[0]
print(f"{'骨干':11s} {'n片':>4} {'n人':>4} {'Δ逐条':>8} {'CI逐条':>19} {'Δ按人':>8} {'CI按人':>19} {'判定(按人)':>12}")
for name,sub in DIRS.items():
    tag=None
    for t in TAGS:
        if os.path.exists(f"{N}/{sub}/{t}_perclip.json"): tag=t; break
    if tag is None: print(f"{name:11s}  -- 未完成"); continue
    j=json.load(open(f"{N}/{sub}/{tag}_perclip.json"))
    nb=dict(zip(j["base"]["names"],j["base"]["dino"])); ng=dict(zip(j["gap"]["names"],j["gap"]["dino"]))
    k=[x for x in nb if x in ng]
    d=np.array([ng[x]-nb[x] for x in k]); n=len(d)
    m=d.mean(); h=1.96*d.std(ddof=1)/np.sqrt(n)
    by=collections.defaultdict(list)
    for x in k: by[ident(x)].append(ng[x]-nb[x])
    dm=np.array([np.mean(v) for v in by.values()]); G=len(dm)
    mg=dm.mean(); hg=1.96*dm.std(ddof=1)/np.sqrt(G) if G>1 else float('nan')
    lo,hi=mg-hg,mg+hg
    if G<2: v="人数不足"
    elif lo>0 or hi<0: v="够(有方向)"
    elif lo>-DELTA and hi<DELTA: v="够(可忽略)"
    else: v="不够"
    print(f"{name:11s} {n:4d} {G:4d} {m:+8.4f} [{m-h:+.4f},{m+h:+.4f}] {mg:+8.4f} [{lo:+.4f},{hi:+.4f}] {v:>12}")

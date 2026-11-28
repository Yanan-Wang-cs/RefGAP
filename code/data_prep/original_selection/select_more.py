# 放宽上界后的补充选片: 静止相机 + 至少 65 帧 + 主体占比 0.10-0.40 + 每个源视频一条, 排除已用的 70 条
import json, re, os
B=os.environ["REFGAP_DATA"] + "/benchmarks/bg_ds_static"
st=json.load(open(B+"/ds_stats.json")); used={l.strip() for l in open(B+"/list.txt") if l.strip()}
def yid(k): return k.split("+")[1] if k.startswith("Clip+") else re.sub(r"_clip.*","",k)
used_ids={yid(k) for k in used}
ok=[(k,v) for k,v in st.items() if v["bg_flow_px"] is not None and v["n"]>=65 and "__sup" not in k
    and v["bg_flow_px"]<=0.1 and 0.10<=v["head_area"]<=0.40]
byid={}
for k,v in sorted(ok,key=lambda kv:(kv[1]["head_area"],kv[1]["bg_flow_px"])):
    if yid(k) in used_ids: continue
    byid.setdefault(yid(k),k)
new=list(byid.values())
open(B+"/extra_more.txt","w").write("\n".join(new)+"\n")
print(f"已用 {len(used)} 条 / {len(used_ids)} 个视频; 新增候选 {len(new)} 条")

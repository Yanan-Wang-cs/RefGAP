import os
import json, re, numpy as np
B=os.environ["REFGAP_DATA"] + "/benchmarks/bg_ds_static"; st=json.load(open(B+"/ds_stats.json"))
def yid(k): return k.split("+")[1] if k.startswith("Clip+") else re.sub(r"_clip.*","",k)
ok=[(k,v) for k,v in st.items() if v["bg_flow_px"] is not None and v["n"]>=65 and "__sup" not in k and v["bg_flow_px"]<=0.1 and 0.12<=v["head_area"]<=0.32]
byid={}
for k,v in sorted(ok,key=lambda kv:(kv[1]["head_area"],kv[1]["bg_flow_px"])): byid.setdefault(yid(k),(k,v))
sel=list(byid.values())[:70]; open(B+"/candidates.txt","w").write("\n".join(k for k,v in sel)+"\n")
print("eligible",len(ok),"ids",len(byid),"selected",len(sel)); [print(k,round(v["bg_flow_px"],3),round(v["head_area"],3)) for k,v in sel[:5]]

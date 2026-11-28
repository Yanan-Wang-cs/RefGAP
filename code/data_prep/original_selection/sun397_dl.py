from huggingface_hub import hf_hub_download
import os; D=os.environ["REFGAP_DATA"] + "/benchmarks/sun397"; os.makedirs(D, exist_ok=True)
for i in (0,2,3,5,8,9,11,14,17):
    p=hf_hub_download("tanganke/sun397", f"data/test-{i:05d}-of-00018.parquet", repo_type="dataset", local_dir=D); print("got", p)
try: hf_hub_download("tanganke/sun397", "README.md", repo_type="dataset", local_dir=D)
except Exception as e: print("readme", e)

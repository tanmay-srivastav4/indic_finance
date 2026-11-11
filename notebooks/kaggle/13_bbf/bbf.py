# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 13: fetch BhashaBench-Finance (CC-BY-4.0, gated; terms accepted by tanmay891) -> jsonl. CPU only.
# Output is used for an EXTERNAL evaluation only (real exam questions, English + Hindi). Never trained on.

# %%
import glob, json

import pandas as pd
from huggingface_hub import hf_hub_download

token = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
for lang in ("English", "Hindi"):
    f = hf_hub_download("bharatgenai/BhashaBench-Finance", f"{lang}/test-00000-of-00001.parquet", repo_type="dataset",
                        token=token)
    df = pd.read_parquet(f)
    print(lang, df.shape, list(df.columns))
    print(df.dtypes)
    for c in df.columns:
        if df[c].dtype == object and df[c].nunique() < 60:
            print("--", c, df[c].value_counts().head(30).to_dict())
    print(df.head(3).T)
    df.to_json(f"/kaggle/working/bbf_{lang.lower()}.jsonl", orient="records", lines=True, force_ascii=False)

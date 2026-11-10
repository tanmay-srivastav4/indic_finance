# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 08: publish the E1 SFT adapter (stage 1, best on dev) from the `indicfin-03-sft` kernel output to HF.
# CPU only. The SFT run skipped its push because the code dataset still had `hf_repo: null`.

# %%
import glob, os

from huggingface_hub import HfApi

token = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
src = os.path.dirname(glob.glob("/kaggle/input/**/sft_run/sft1/final/adapter_config.json", recursive=True)[0])
print(src, sorted(os.listdir(src)))
api = HfApi(token=token)
repo = "tanmay891/tiny-aya-indicfin-sft"
api.create_repo(repo, private=False, exist_ok=True)
api.upload_folder(folder_path=src, repo_id=repo, commit_message="E1 SFT stage 1 (best on dev: acc 0.273, n=150)",
                  ignore_patterns=["checkpoint-*", "*.bin"])
info = api.model_info(repo)
print(repo, "sha", info.sha, "private", info.private, [s.rfilename for s in info.siblings])

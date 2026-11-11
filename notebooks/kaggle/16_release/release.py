# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # indicfin 16: publish model cards (new README revisions) + create the demo Space. CPU only.
# The Space needs an HF_TOKEN secret (gated base model); the owner adds it in the Space settings.

# %%
import glob, os

from huggingface_hub import HfApi

token = open(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)[0]).read().strip()
api = HfApi(token=token)
rel = os.path.dirname(glob.glob("/kaggle/input/**/release/cards/grpo-run3.md", recursive=True)[0]).rsplit("/cards", 1)[0]
REPOS = {"sft": "tiny-aya-indicfin-sft", "rft": "tiny-aya-indicfin-rft", "grpo": "tiny-aya-indicfin-grpo",
         "grpo-run2": "tiny-aya-indicfin-grpo-run2", "sft3": "tiny-aya-indicfin-sft3",
         "grpo-run3": "tiny-aya-indicfin-grpo-run3"}
for slug, repo in REPOS.items():
    rid = f"tanmay891/{repo}"
    try:
        api.upload_file(path_or_fileobj=f"{rel}/cards/{slug}.md", path_in_repo="README.md", repo_id=rid,
                        commit_message="Model card")
        print("card ->", rid)
    except Exception as e:
        print("card FAILED", rid, type(e).__name__, str(e)[:200])

# %% Space
space = "tanmay891/indicfin-demo"
api.create_repo(space, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
api.upload_folder(folder_path=f"{rel}/space", repo_id=space, repo_type="space", commit_message="IndicFinance Reasoner demo")
info = api.space_info(space)
print("space", space, "sha", info.sha, "stage", getattr(info.runtime, "stage", None))

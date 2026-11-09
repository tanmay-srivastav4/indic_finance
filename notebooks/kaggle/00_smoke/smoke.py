# Go/no-go part 1: environment + AlignTune API inspection + Tiny Aya generation on T4.
# Each section is independent so one failure doesn't hide the rest.
import json, os, subprocess, sys, time, traceback

R = {}


def section(name):
    def deco(fn):
        print(f"\n===== {name} =====", flush=True)
        try:
            R[name] = fn()
        except Exception:
            R[name] = "ERROR"
            traceback.print_exc()
        return fn
    return deco


@section("secrets")
def _():
    try:
        from kaggle_secrets import UserSecretsClient
        s = UserSecretsClient()
    except Exception as e:
        return f"no secrets client: {e}"
    got = {}
    for k in ["HF_TOKEN", "WANDB_API_KEY"]:
        try:
            os.environ[k] = s.get_secret(k)
            got[k] = True
        except Exception as e:
            got[k] = f"{type(e).__name__}: {e}"
    print(got)
    return got


@section("gpu")
def _():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout
    print(out)
    return out


@section("install_aligntune")
def _():
    p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "aligntune"], capture_output=True, text=True)
    print(p.stdout[-3000:], p.stderr[-3000:])
    return p.returncode


@section("versions")
def _():
    import importlib
    v = {}
    for m in ["aligntune", "transformers", "trl", "peft", "torch", "unsloth", "bitsandbytes", "accelerate", "vllm"]:
        try:
            v[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception as e:
            v[m] = f"{type(e).__name__}: {str(e)[:200]}"
    print(json.dumps(v, indent=1))
    return v


@section("aligntune_api")
def _():
    import inspect, pkgutil, aligntune
    top = [n for n in dir(aligntune) if not n.startswith("_")]
    mods = [m.name for m in pkgutil.walk_packages(aligntune.__path__, "aligntune.", onerror=lambda n: None)]
    print("top-level:", top)
    print("modules:", mods)
    sigs = {}
    for n in top:
        f = getattr(aligntune, n)
        if callable(f):
            try:
                sigs[n] = str(inspect.signature(f))
            except Exception:
                pass
            if n.startswith("create_"):
                print(f"\n--- {n}{sigs.get(n, '')}\n{inspect.getdoc(f)}")
    return {"top": top, "modules": mods, "signatures": sigs}


@section("aligntune_detail")
def _():
    # Full signatures/docs + how custom reward callables and RAFT/curriculum are wired, so we code against real APIs.
    import importlib, inspect, aligntune
    print({k: getattr(aligntune, k) for k in dir(aligntune) if k.endswith("_AVAILABLE")})
    print("UNSLOTH_ERROR_INFO:", getattr(aligntune, "UNSLOTH_ERROR_INFO", None))
    for n in ["create_rl_trainer", "create_sft_trainer"]:
        f = getattr(aligntune, n)
        print(f"\n##### {n}{inspect.signature(f)}\n{inspect.getdoc(f)}")
        src = inspect.getsource(f)
        print("\n".join(l for l in src.splitlines() if "reward" in l.lower() or "kwargs" in l)[:6000])
    for m in ["aligntune.rewards.verifiable", "aligntune.data.curriculum", "aligntune.backends.trl.raft.raft_trainer",
              "aligntune.backends.trl.rl.grpo.grpo"]:
        try:
            mod = importlib.import_module(m)
            print(f"\n##### {m}\n{(inspect.getdoc(mod) or '')[:1500]}")
            for n, o in inspect.getmembers(mod, lambda o: (inspect.isclass(o) or inspect.isfunction(o)) and o.__module__ == m):
                try:
                    print(f"  {n}{inspect.signature(o)}"[:700])
                except Exception:
                    print(f"  {n}")
        except Exception as e:
            print(m, "->", e)
    g = importlib.import_module("aligntune.backends.trl.rl.grpo.grpo")
    print("\n##### grpo.py lines mentioning reward_funcs / custom / callable")
    print("\n".join(l for l in inspect.getsource(g).splitlines()
                    if any(x in l for x in ["reward_func", "custom", "callable", "GRPOConfig(", "mask_truncated", "loss_type", "beta"]))[:6000])
    # How a `rewards` entry becomes a callable: print the code around prepared_rewards + registry API.
    src = inspect.getsource(g).splitlines()
    for idx, l in enumerate(src):
        if "prepared_rewards =" in l or "def _prepare_reward" in l or "def setup_rewards" in l:
            print(f"\n----- grpo.py:{idx}\n" + "\n".join(src[max(0, idx - 5): idx + 40]))
    reg = aligntune.RewardRegistry
    print("\nRewardRegistry:", {n: str(inspect.signature(getattr(reg, n))) for n in dir(reg)
                                if not n.startswith("_") and callable(getattr(reg, n))})
    import aligntune.rewards.training as rt
    print("\nrewards.training members:", [n for n in dir(rt) if not n.startswith("_")])
    return "printed"


@section("tiny_aya_generate")
def _():
    if not os.environ.get("HF_TOKEN"):
        return "SKIPPED: HF_TOKEN secret not attached"
    import torch
    from huggingface_hub import login
    from transformers import AutoModelForCausalLM, AutoTokenizer

    login(os.environ["HF_TOKEN"])
    mid = "CohereLabs/tiny-aya-global"
    tok = AutoTokenizer.from_pretrained(mid)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float16, device_map={"": 0})
    print(f"loaded in {time.time() - t0:.0f}s; mem {torch.cuda.memory_allocated(0) / 1e9:.1f} GB; arch {model.config.model_type}")
    system = (
        "You are a careful financial calculator for Indian users. Solve the problem step by step in the same language as the question. "
        "Then write `calc:` followed by one arithmetic expression, using the numbers from the question, that computes the answer. "
        "End with the final answer in `\\boxed{}`. If the question does not give enough information to compute the answer, "
        "say what is missing and answer `\\boxed{INSUFFICIENT}`. Do not give financial advice."
    )
    qs = [
        "A shirt costs ₹2,500 before 18% GST. What is the final price?",
        "₹5,00,000 के लोन पर 9% सालाना ब्याज और 60 महीने की अवधि है। मासिक EMI कितनी होगी?",
        "Mera loan ₹3 lakh ka hai, 10% interest. EMI kitni hogi?",  # unanswerable: no tenure
    ]
    outs = []
    for q in qs:
        ids = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": q}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(0)
        t = time.time()
        out = model.generate(**ids, max_new_tokens=320, do_sample=False)
        n = out.shape[1] - ids["input_ids"].shape[1]
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n--- Q: {q}\n--- {n} tok, {n / (time.time() - t):.1f} tok/s\n{text}")
        outs.append({"q": q, "tokens": n, "tok_s": round(n / (time.time() - t), 1), "text": text})
    return outs


os.makedirs("/kaggle/working", exist_ok=True)
with open("/kaggle/working/smoke.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=str)
print("\n===== SUMMARY =====\n", {k: ("ERROR" if v == "ERROR" else "ok") for k, v in R.items()})

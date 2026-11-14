"""VeRC-GRPO phases A -> B -> C (spec 8.5) via AlignTune create_rl_trainer(algorithm="grpo", backend="unsloth").

Every phase trains the same in-memory LoRA model, which starts from the SFT adapter. Plain TRL 1.7.1 would copy the
pre-trained adapter into a frozen "ref" adapter, but under Unsloth's patched trainer the smoke run measured KL ~1.0
at step 1, i.e. the reference is the base model; configs/grpo.yaml therefore sets beta 0. After each phase the dev split is
scored with the verifier.

Kaggle: run(cfg, phase_rows, dev_rows, adapter, out_dir, max_steps=None).
"""

import json
import logging
import time
from pathlib import Path

from indicfin.rewards import aligntune_reward_specs
from indicfin.training.curriculum import prompt_text

log = logging.getLogger(__name__)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DROP = ("messages", "prefix")  # everything else is a reward column; "prompt" is the plain-string prefilled prompt


def write_prompts(rows: list[dict], tokenizer, path: str | Path) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(
            json.dumps(
                {**{k: v for k, v in r.items() if k not in DROP}, "prompt": prompt_text(r, tokenizer)},
                ensure_ascii=False,
            )
            + "\n"
            for r in rows
        )
    return str(path)


def _trainable(model):
    from unsloth import FastLanguageModel

    if "ref" in getattr(model, "peft_config", {}):  # left over from the previous phase; TRL re-creates it
        model.delete_adapter("ref")
    model.set_adapter("default")
    for n, p in model.named_parameters():
        if "lora_" in n and ".default." in n:
            p.requires_grad_(True)
    FastLanguageModel.for_training(model)


def run(
    cfg: dict,
    phase_rows: dict[str, list[dict]],
    dev_rows: list[dict],
    adapter: str | None,
    out_dir: str,
    max_steps: int | None = None,
    eval_max_new_tokens: int = 400,
) -> dict:
    import aligntune
    import torch

    from indicfin.training.sft import _load_adapter, dev_eval

    t = cfg["train"]
    max_len = max(p["max_completion_length"] for p in cfg["phases"].values())
    if adapter:  # continue an adapter (SFT -> GRPO)
        model, tok = _load_adapter(adapter, int(max_len / 0.4))
    else:  # E4: GRPO from the base model; phase A builds a fresh LoRA, later phases continue it
        from transformers import AutoTokenizer

        model, tok = None, AutoTokenizer.from_pretrained(cfg["model"])
    report = {}
    for phase, rows in phase_rows.items():
        pc = cfg["phases"][phase]
        steps = max_steps or pc["steps"]
        phase_dir = Path(out_dir) / f"grpo_{phase}"
        phase_dir.mkdir(parents=True, exist_ok=True)
        data = write_prompts(rows, tok, phase_dir / "prompts.jsonl")
        if model is not None:
            _trainable(model)
        trainer = aligntune.create_rl_trainer(
            model_name=cfg["model"],
            dataset_name=data,
            algorithm="grpo",
            backend="unsloth",
            output_dir=str(phase_dir),
            max_steps=steps,
            num_epochs=1,
            batch_size=t["batch_size"],
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            num_generations=t["num_generations"],
            learning_rate=t["learning_rate"],
            max_seq_length=int(pc["max_completion_length"] / 0.4),
            max_completion_length=pc["max_completion_length"],
            beta=t["beta"],
            epsilon=t["epsilon"],
            epsilon_high=t["epsilon_high"],
            loss_type=t["loss_type"],
            scale_rewards=t["scale_rewards"],
            mask_truncated_completions=t["mask_truncated_completions"],
            temperature=t["temperature"],
            top_p=t["top_p"],
            use_peft=True,
            lora_r=t["lora"]["r"],
            lora_alpha=t["lora"]["alpha"],
            lora_dropout=t["lora"]["dropout"],
            lora_target_modules=LORA_TARGETS,
            quantization={"load_in_4bit": True},
            precision=t["precision"],
            seed=t["seed"],
            logging_steps=1,
            save_interval=25,
            rewards=aligntune_reward_specs(pc["rewards"]),
        )

        if model is not None:

            def setup_model(trainer=trainer, m=model, t=tok):
                trainer.model, trainer.tokenizer = m, t

            trainer.setup_model = setup_model
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = trainer.train()
        train_s = time.time() - t0
        hist = trainer.trainer.state.log_history
        model, tok = trainer.model, trainer.tokenizer
        if "ref" in model.peft_config:
            model.delete_adapter("ref")
        model.save_pretrained(str(phase_dir / "final"))
        tok.save_pretrained(str(phase_dir / "final"))
        ev = dev_eval(model, tok, dev_rows, eval_max_new_tokens, 16)
        (phase_dir / "dev_completions.jsonl").write_text(
            "".join(
                json.dumps({"id": r["id"], "completion": c}, ensure_ascii=False) + "\n"
                for r, c in zip(dev_rows, ev["completions"], strict=True)
            ),
            encoding="utf-8",
        )
        report[phase] = {
            "prompts": len(rows),
            "steps": res.get("total_steps"),
            "train_s": round(train_s),
            "s_per_step": round(train_s / max(res.get("total_steps") or 1, 1), 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "dev": ev["metrics"],
            "dev_samples": ev["samples"],
            "adapter": str(phase_dir / "final"),
            "log_history": hist,
        }
        (Path(out_dir) / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        log.info("phase %s: %s s/step, dev %s", phase, report[phase]["s_per_step"], ev["metrics"])
    return report

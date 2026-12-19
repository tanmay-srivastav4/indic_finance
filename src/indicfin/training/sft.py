"""Curriculum SFT on code-written solutions, via AlignTune's Unsloth backend.

    stage 1: T1+T2 rows (incl. unanswerable), 1 epoch
    stage 2: T3 rows x t3_weight + `replay` fraction of T1/T2 rows, 1 epoch, continuing stage-1 LoRA weights

Loss is completion-only (Unsloth train_on_responses_only around AlignTune's inner trainer; verified in the
indicfin-01-sft-smoke Kaggle run: only the assistant turn is trained). After each stage the dev split is scored with the verifier.

Kaggle: run(cfg, sft_rows, dev_rows, out_dir, max_steps=None, resume_from=None). Pure helpers are tested locally.
"""

import json
import logging
import random
from pathlib import Path

from indicfin.prompts import SYSTEM_PROMPT, messages

log = logging.getLogger(__name__)


# ---------- pure: stage datasets ----------
def stage_rows(rows: list[dict], stage: int, seed: int, t3_weight: int = 2, replay: float = 0.3) -> list[dict]:
    rng = random.Random(f"{seed}-sft-{stage}")
    easy = [r for r in rows if r["tier"] <= 2]
    if stage == 0:  # single stage on everything (RFT)
        out = list(rows)
    elif stage == 1:
        out = list(easy)
    else:
        hard = [r for r in rows if r["tier"] == 3]
        out = hard * t3_weight + rng.sample(easy, round(len(easy) * replay))
    rng.shuffle(out)
    return out


def to_sft_jsonl(rows: list[dict], path: str | Path) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(
            json.dumps({"id": r["id"], "messages": messages(r["question"], r["solution"])}, ensure_ascii=False) + "\n"
            for r in rows
        )
    return str(path)


# ---------- Kaggle side (lazy imports) ----------
def _chat_markers(tokenizer) -> tuple[str, str]:
    conv = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "QQQ"}]
    s = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    sys_end = s.index(SYSTEM_PROMPT) + len(SYSTEM_PROMPT)
    return s[sys_end : s.index("QQQ")], s.split("QQQ")[1]  # (instruction_part, response_part)


def _patch_completion_only():
    """Wrap AlignTune's inner HF trainer with train_on_responses_only and assert the mask on the first batch."""
    from aligntune.backends.unsloth.sft.sft import UnslothSFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    if getattr(UnslothSFTTrainer, "_indicfin_patched", False):
        return
    orig = UnslothSFTTrainer.setup_trainer

    def setup_trainer(self, *a, **k):
        r = orig(self, *a, **k)
        inst, resp = _chat_markers(self.tokenizer)
        self.trainer = train_on_responses_only(self.trainer, instruction_part=inst, response_part=resp)
        b = next(iter(self.trainer.get_train_dataloader()))
        trained = self.tokenizer.decode(b["input_ids"][0][b["labels"][0] != -100])
        assert "boxed" in trained and SYSTEM_PROMPT[:40] not in trained, f"loss mask wrong: {trained[:300]}"
        log.info("completion-only mask OK; trained text sample: %s", trained[:200].replace("\n", " | "))
        return r

    UnslothSFTTrainer.setup_trainer = setup_trainer
    UnslothSFTTrainer._indicfin_patched = True


def _reuse_model(trainer, model, tokenizer):
    """Make an AlignTune trainer train an existing (in-memory) LoRA model instead of loading a fresh one."""

    def setup_model():
        trainer.unsloth_model, trainer.model, trainer.tokenizer = model, model, tokenizer

    trainer.setup_model = setup_model


def _load_adapter(path: str, max_seq_length: int):
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length=max_seq_length, load_in_4bit=True, dtype=None)
    for n, p in model.named_parameters():  # a loaded adapter may come back frozen; we continue training it
        if "lora_" in n:
            p.requires_grad_(True)
    return model, tok


def dev_eval(model, tokenizer, dev_rows: list[dict], max_new_tokens: int, batch_size: int) -> dict:
    from unsloth import FastLanguageModel

    from indicfin.evaluation.generate import generate, score

    FastLanguageModel.for_inference(model)
    comps = generate(model, tokenizer, dev_rows, max_new_tokens=max_new_tokens, batch_size=batch_size)
    FastLanguageModel.for_training(model)
    return {"metrics": score(dev_rows, comps), "samples": comps[:6], "completions": comps}


def run(
    cfg: dict,
    sft_rows: list[dict],
    dev_rows: list[dict],
    out_dir: str,
    max_steps: int | None = None,
    stages=(1, 2),
    resume_from: str | None = None,
) -> dict:
    import aligntune

    _patch_completion_only()
    t = cfg["train"]
    common = {
        "model_name": cfg["model"],
        "num_epochs": t["num_epochs"],
        "batch_size": t["batch_size"],
        "gradient_accumulation_steps": t["gradient_accumulation_steps"],
        "learning_rate": t["learning_rate"],
        "lr_scheduler": t["lr_scheduler"],
        "warmup_ratio": t["warmup_ratio"],
        "max_seq_length": t["max_seq_length"],
        "use_peft": True,
        "lora_r": t["lora"]["r"],
        "lora_alpha": t["lora"]["alpha"],
        "lora_dropout": t["lora"]["dropout"],
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "quantization": {"load_in_4bit": True},
        "precision": t["precision"],
        "seed": cfg["seed"],
        "device_map": {"": 0},
    }
    if max_steps:
        common["max_steps"] = max_steps
    model = tok = None
    if resume_from:
        model, tok = _load_adapter(resume_from, t["max_seq_length"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    report = {}
    for stage in stages:
        rows = stage_rows(sft_rows, stage, cfg["seed"], **cfg["stage2"])
        data = to_sft_jsonl(rows, Path(out_dir) / f"sft{stage}.jsonl")
        stage_dir = str(Path(out_dir) / f"sft{stage}")
        trainer = aligntune.create_sft_trainer(
            dataset_name=data, backend="unsloth", output_dir=stage_dir, use_unsloth=True, **common
        )
        if model is not None:
            _reuse_model(trainer, model, tok)
        res = trainer.train()
        model, tok = trainer.unsloth_model, trainer.tokenizer
        trainer.save_model(stage_dir + "/final")
        ev = dev_eval(model, tok, dev_rows, cfg["eval"]["max_new_tokens"], cfg["eval"]["batch_size"])
        report[f"stage{stage}"] = {
            "rows": len(rows),
            "final_loss": res.get("final_loss"),
            "steps": res.get("total_steps"),
            "train_s": round(res.get("training_time", 0)),
            "dev": ev["metrics"],
            "dev_samples": ev["samples"],
            "adapter": stage_dir + "/final",
        }
        log.info("stage %s dev: %s", stage, ev["metrics"])
    best = max(report, key=lambda s: report[s]["dev"]["accuracy"] or 0)
    report["best"] = best
    return report

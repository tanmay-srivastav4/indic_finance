"""IndicFinance Reasoner demo (spec 11). Gradio Space.

Only our model runs live; base Tiny Aya answers for the presets are precomputed (presets.json) and shown side by side.
Every answer's `calc:` line is re-executed in our AST sandbox and checked with the same verifier used for training
rewards and evaluation.

Env: ADAPTER (HF repo of our LoRA adapter), BASE (CohereLabs/tiny-aya-global), HF_TOKEN (Space secret; the base model
is gated), DEMO_FAKE=1 to run the UI without a model (local UI checks).
"""

import json
import os
import re
from decimal import Decimal
from pathlib import Path

from indicfin.calc.sandbox import calc_ok, evaluate, extract_calc
from indicfin.evaluation.generate import calc_executed, stop_ids
from indicfin.prompts import messages
from indicfin.verifier.normalize import INSUFFICIENT, ascii_digits, parse_answer
from indicfin.verifier.verify import extract_boxes, verify

BASE = os.environ.get("BASE", "CohereLabs/tiny-aya-global")
ADAPTER = os.environ.get("ADAPTER", "tanmay891/tiny-aya-indicfin-grpo-run3")  # final model (frozen 11 Nov)
PRESETS = json.loads(Path(__file__).with_name("presets.json").read_text(encoding="utf-8"))
DISCLAIMER = (
    "**Not financial advice.** Supported: GST added / removed, single and successive discounts, simple and compound "
    "interest, EMI (English, Hindi, Hinglish). A ✅ calc check means the model's formula uses the question's numbers "
    "and reproduces its answer; it does **not** guarantee the answer is right. The model is a 3B research prototype."
)

_model = _tok = None


def load():
    global _model, _tok
    if _model is None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN")
        kw = (
            {"device_map": "auto", "torch_dtype": torch.float16}
            if torch.cuda.is_available()
            else {"torch_dtype": torch.bfloat16}
        )
        _tok = AutoTokenizer.from_pretrained(BASE, token=token)
        _model = PeftModel.from_pretrained(
            AutoModelForCausalLM.from_pretrained(BASE, token=token, **kw), ADAPTER, token=token
        )
        _model.eval()
    return _model, _tok


def generate(question: str) -> str:
    if os.environ.get("DEMO_FAKE"):
        return "1. GST = 1000 × 18/100 = 180\n2. Total = 1000 + 180 = 1180\ncalc: 1000*(1+18/100)\n\\boxed{1180}"
    import torch

    model, tok = load()
    text = tok.apply_chat_template(messages(question), add_generation_prompt=True, tokenize=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=stop_ids(tok)
        )
    return tok.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)


def question_numbers(q: str) -> list[Decimal]:
    return [Decimal(x) for x in re.findall(r"\d+(?:\.\d+)?", ascii_digits(q).replace(",", ""))]


def check(question: str, answer: str, record: dict | None = None) -> str:
    """Markdown verdict: boxed answer, calc re-executed in the sandbox, anti-gaming rule, gold check for presets."""
    boxes = extract_boxes(answer)
    if len(boxes) != 1:
        return f"❌ Expected exactly one `\\boxed{{}}`, found {len(boxes)}."
    boxed = parse_answer(boxes[0])
    lines = [f"**Answer:** `{boxes[0]}`"]
    if boxed == INSUFFICIENT:
        lines.append("The model says the question is missing information (no calculation attempted).")
    else:
        expr = extract_calc(answer)
        if expr is None:
            lines.append("❌ No `calc:` line to check.")
        else:
            val = evaluate(expr)
            ok = isinstance(boxed, Decimal) and calc_ok(
                answer, question_numbers(question), boxed, Decimal(1), Decimal("0.001")
            )
            lines.append(f"**calc:** `{expr}` → sandbox value **{val if val is None else f'{val:.2f}'}**")
            if ok:
                lines.append("✅ calc check passed: the formula uses the question's numbers and reproduces the answer.")
            elif val is not None and isinstance(boxed, Decimal):
                lines.append(
                    f"⚠️ The formula gives **{val:.2f}** but the model boxed **{boxes[0]}**: a mental-arithmetic slip. "
                    f"Use the calculator value (**model + calculator** answer: {val:.2f})."
                )
            else:
                lines.append(
                    "❌ calc check failed: the formula does not evaluate or does not use the question's numbers."
                )
    if record:
        gold = record["target"]["value"]
        v = verify(record, answer)
        lines.append(
            f"**Gold (computed by our code):** `{gold}` → model answer " + ("✅ correct" if v.correct else "❌ wrong")
        )
        if not v.correct and record["answerable"]:
            vc = verify(record, calc_executed(answer))
            lines.append("model + calculator answer " + ("✅ correct" if vc.correct else "❌ wrong"))
    return "\n\n".join(lines)


def run(question: str, preset_label: str):
    preset = next((p for p in PRESETS if p["label"] == preset_label and p["record"]["question"] == question), None)
    record = preset["record"] if preset else None
    ours = generate(question)
    base = preset.get("base_answer") if preset else None
    base_md = (
        (base + "\n\n---\n" + check(question, base, record))
        if base
        else "_Base answers are precomputed for the presets only._"
    )
    return ours, check(question, ours, record), base_md


def pick(label: str):
    return next(p["record"]["question"] for p in PRESETS if p["label"] == label)


def build():
    import gradio as gr

    with gr.Blocks(title="IndicFinance Reasoner") as demo:
        gr.Markdown(
            "# IndicFinance Reasoner\nStep-by-step Indian money maths in English, हिंदी and Hinglish, with a "
            "re-executable `calc:` line, by Tiny Aya Global post-trained with verifiable rewards (SFT → VeRC-GRPO)."
        )
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            preset = gr.Dropdown([p["label"] for p in PRESETS], label="Preset", value=PRESETS[0]["label"])
            q = gr.Textbox(label="Question", value=PRESETS[0]["record"]["question"], lines=3)
        btn = gr.Button("Solve", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Our model (live)")
                ours = gr.Textbox(label="Solution", lines=10)
                verdict = gr.Markdown()
            with gr.Column():
                gr.Markdown("### Base Tiny Aya Global (same prompt, precomputed)")
                base = gr.Markdown()
        preset.change(pick, preset, q)
        btn.click(run, [q, preset], [ours, verdict, base])
    return demo


if __name__ == "__main__":
    build().launch()

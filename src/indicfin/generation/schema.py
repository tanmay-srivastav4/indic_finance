"""Record schema (spec 6.1). Decimals are stored as strings."""

from typing import Literal

from pydantic import BaseModel


class Target(BaseModel):
    type: Literal["currency", "insufficient"]
    value: str
    unit: str = "INR"
    tol_abs: str
    tol_rel: str


class StepRec(BaseModel):
    kind: str
    expr: str
    value: str


class Record(BaseModel):
    id: str
    group_id: str
    task_family: str
    tier: int
    language: Literal["en", "hi", "hinglish"]
    template_id: str
    params: dict[str, str]  # unanswerable items: the missing param is absent
    missing_param: str | None = None
    question_numbers: list[str]  # numbers actually stated in the question (calc anti-gaming, numeric gate)
    question: str
    answerable: bool
    target: Target
    reference_calc: str | None
    steps: list[StepRec]
    solution: str
    source: Literal["template", "paraphrase"] = "template"
    split: str
    generator_version: str
    seed: int
    provenance: dict = {"paraphrase_model": None, "curator_run": None}

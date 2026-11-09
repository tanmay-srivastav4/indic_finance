"""AST-whitelisted evaluator for the model's `calc:` line. Model output is untrusted: never eval/exec it.

evaluate(expr) -> Decimal | None. Only numbers, + - * / **, unary +/- and brackets are allowed.
Limits: input <= 200 chars, |exponent| <= 400, |base| <= 1e6, every intermediate |value| <= 1e15.
"""

import ast
import re
from decimal import Decimal, DecimalException, localcontext

from indicfin.verifier.normalize import ascii_digits

MAX_LEN = 200
MAX_EXP = 400
MAX_BASE = Decimal("1e6")
CAP = Decimal("1e15")
_CALC_LINE = re.compile(r"^\s*calc:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_OPS = {ast.Add: Decimal.__add__, ast.Sub: Decimal.__sub__, ast.Mult: Decimal.__mul__, ast.Div: Decimal.__truediv__}


class _Reject(Exception):
    pass


def extract_calc(text: str) -> str | None:
    """Last `calc:` line of a completion, or None (also None if longer than MAX_LEN)."""
    m = _CALC_LINE.findall(text)
    return m[-1] if m and len(m[-1]) <= MAX_LEN else None


def _normalise(expr: str) -> str:
    s = ascii_digits(expr).strip().strip("`")
    s = s.split("=")[0]  # "calc: 2500*1.18 = 2950" -> left side only
    s = re.sub(r"(?<=\d),(?=\d)", "", s)  # Indian/Western digit grouping
    for a, b in (("×", "*"), ("÷", "/"), ("−", "-"), ("^", "**"), ("₹", "")):
        s = s.replace(a, b)
    return s


def _parse(expr: str) -> ast.Expression | None:
    if not expr or len(expr) > MAX_LEN:
        return None
    try:
        return ast.parse(_normalise(expr), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _ev(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):  # bool/complex/str/Ellipsis rejected
            raise _Reject
        v = Decimal(repr(node.value))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand)
        v = -v if isinstance(node.op, ast.USub) else v
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exp = _ev(node.left), _ev(node.right)
        if abs(exp) > MAX_EXP or abs(base) > MAX_BASE:
            raise _Reject
        v = base**exp
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        v = _OPS[type(node.op)](_ev(node.left), _ev(node.right))
    else:
        raise _Reject
    if not v.is_finite() or abs(v) > CAP:
        raise _Reject
    return v


def evaluate(expr: str) -> Decimal | None:
    tree = _parse(expr)
    if tree is None:
        return None
    try:
        with localcontext() as ctx:
            ctx.prec = 28
            return _ev(tree.body)
    except (_Reject, DecimalException, ZeroDivisionError, OverflowError, RecursionError, ValueError):
        return None


def _constants(expr: str) -> list[Decimal]:
    tree = _parse(expr)
    return [abs(Decimal(repr(n.value))) for n in ast.walk(tree) if isinstance(n, ast.Constant)] if tree else []


def _has_operator(expr: str) -> bool:
    tree = _parse(expr)
    return tree is not None and any(isinstance(n, ast.BinOp) for n in ast.walk(tree))


def _derived(qn: Decimal) -> list[Decimal]:
    """Forms a question number legitimately takes in a calc: 18% -> 0.18, 1.18, 0.82, 82; 9% p.a. -> 9/1200 ..."""
    p = qn / 100
    return [
        p,
        1 + p,
        1 - p,
        100 - qn,
        100 + qn,
        qn / 12,
        qn / 200,
        qn / 400,
        qn / 1200,
        1 + qn / 200,
        1 + qn / 400,
        1 + qn / 1200,
    ]


def _uses(c: Decimal, qn: Decimal) -> bool:
    if c == qn:
        return True  # raw question numbers must match exactly
    return any(v != 0 and abs(c - v) <= Decimal("0.001") * abs(v) for v in _derived(qn))


def run_calc(text: str) -> Decimal | None:
    expr = extract_calc(text)
    return evaluate(expr) if expr else None


def calc_ok(text: str, question_numbers: list[Decimal], boxed: Decimal, tol_abs: Decimal, tol_rel: Decimal) -> bool:
    """Anti-gaming rule (spec 7.3): >=1 operator, >=2 distinct question numbers used, value matches the box."""
    expr = extract_calc(text)
    if not expr or not _has_operator(expr):
        return False
    value = evaluate(expr)
    if value is None or abs(value - boxed) > max(tol_abs, tol_rel * abs(boxed)):
        return False
    consts = _constants(expr)
    used = {qn for qn in set(question_numbers) if any(_uses(c, qn) for c in consts)}
    return len(used) >= 2

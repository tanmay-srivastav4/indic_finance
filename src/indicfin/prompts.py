"""Single source of the system prompt: used for SFT data, GRPO/RFT prompts, every eval system (incl. base) and the demo."""

SYSTEM_PROMPT = (
    "You are a careful financial calculator for Indian users. Solve the problem step by step in the same language "
    "as the question. Then write `calc:` followed by one arithmetic expression, using the numbers from the question, "
    "that computes the answer. End with the final answer in `\\boxed{}`. If the question does not give enough "
    "information to compute the answer, say what is missing and answer `\\boxed{INSUFFICIENT}`. "
    "Do not give financial advice."
)


def messages(question: str, answer: str | None = None) -> list[dict[str, str]]:
    m = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    if answer is not None:
        m.append({"role": "assistant", "content": answer})
    return m

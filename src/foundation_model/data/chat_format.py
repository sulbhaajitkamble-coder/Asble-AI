"""How a verified-task question is asked as a chat turn (shared by training data and evaluation).

``direct`` asks for the final answer only; ``reasoning`` asks for step-by-step working that ends
with ``Answer: ...``.  Kept free of torch so that dataset tools can import it cheaply.
"""

from __future__ import annotations

CHAT_MODES = ("direct", "reasoning")
CHAT_INSTRUCTIONS = {
    "direct": "Reply with only the final answer, nothing else.",
    "reasoning": "Work it out step by step, then write the final answer on the last line in the form "
                 "'Answer: <answer>'.",
}


#: Other wordings of the same two requests.  Training data may use them so that a fine-tuned
#: model learns what is asked rather than one sentence; evaluation always uses
#: :data:`CHAT_INSTRUCTIONS` (the first entry of each tuple).
INSTRUCTION_VARIANTS = {
    "direct": (
        CHAT_INSTRUCTIONS["direct"],
        "Give only the final answer.",
        "Just the answer, please, with no explanation.",
        "Answer with the result only.",
        "Respond with the final answer and nothing more.",
        "No working, only the answer.",
    ),
    "reasoning": (
        CHAT_INSTRUCTIONS["reasoning"],
        "Show your working step by step. Put the final answer on the last line as 'Answer: <answer>'.",
        "Think it through step by step and finish with a line of the form 'Answer: <answer>'.",
        "Solve this step by step. End with the final answer on its own line, written as 'Answer: <answer>'.",
        "Explain each step, then give the result on the last line in the form 'Answer: <answer>'.",
        "Work through it carefully, step by step. The last line must be 'Answer: <answer>'.",
    ),
}


def chat_question(question: str, mode: str, variant: int = 0) -> str:
    """The user turn for ``question``: the question, a blank line, then the instruction.

    ``variant`` picks a wording from :data:`INSTRUCTION_VARIANTS`; 0 is the standard one.
    """
    if mode not in CHAT_MODES:
        raise ValueError(f"mode must be one of {CHAT_MODES}")
    if not 0 <= variant < len(INSTRUCTION_VARIANTS[mode]):
        raise ValueError(f"variant must be in 0..{len(INSTRUCTION_VARIANTS[mode]) - 1}")
    return f"{question}\n\n{INSTRUCTION_VARIANTS[mode][variant]}"


__all__ = ["CHAT_INSTRUCTIONS", "CHAT_MODES", "INSTRUCTION_VARIANTS", "chat_question"]

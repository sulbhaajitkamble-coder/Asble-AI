"""Step-by-step solutions for the synthetic verified tasks, written by code.

``worked_solution(task, question)`` returns the working a careful person would write (column
addition with carries, partial products, digit-by-digit remainders, ...) and ends with a line
``Answer: <answer>``.  Every step is computed here from the question text, and the final answer
is checked against the task's independent verifier before it is returned: a solution whose
answer disagrees raises :class:`~foundation_model.core.errors.DatasetError` instead of being
written to a dataset.

The solutions are training targets for the "reasoning" chat instruction
(:data:`foundation_model.evaluation.verified_tasks.CHAT_INSTRUCTIONS`).  They cover the narrow
tasks of :mod:`foundation_model.data.synthetic` only.
"""

from __future__ import annotations

import ast
import itertools
import json
import re
from collections.abc import Callable

from foundation_model.core.errors import DatasetError
from foundation_model.data.synthetic import DEVANAGARI, TASKS

ANSWER_PREFIX = "Answer: "


def _match(pattern: str, question: str) -> re.Match[str]:
    m = re.fullmatch(pattern, question, flags=re.DOTALL)
    if m is None:
        raise DatasetError(f"question does not match the task format: {question!r}")
    return m


def _finish(steps: list[str], answer: str) -> str:
    return "\n".join([*steps, f"{ANSWER_PREFIX}{answer}"])


# ---------------------------------------------------------------- arithmetic
def _column_addition(a: int, b: int) -> tuple[list[str], int]:
    """Lines for a + b (non-negative) added column by column from the right."""
    da, db = str(a)[::-1], str(b)[::-1]
    carry, digits, lines = 0, [], []
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        total = x + y + carry
        expr = f"{x} + {y}" + (f" + {carry} (carry)" if carry else "")
        carry_note = f", carry {total // 10}" if total >= 10 else ""
        lines.append(f"- {expr} = {total}: write {total % 10}{carry_note}")
        digits.append(total % 10)
        carry = total // 10
    if carry:
        lines.append(f"- the final carry {carry} becomes the leading digit")
        digits.append(carry)
    return lines, int("".join(map(str, reversed(digits))))


def _solve_addition(q: str) -> str:
    m = _match(r"What is (\d+) \+ (\d+)\?", q)
    a, b = int(m[1]), int(m[2])
    if max(a, b) < 100:
        return _finish([f"{a} + {b} = {a + b}."], str(a + b))
    lines, total = _column_addition(a, b)
    return _finish(["Add the digits column by column from the right, carrying when a column reaches 10:",
                    *lines, f"Reading the digits from the left: {a} + {b} = {total}."], str(total))


def _column_subtraction(top: int, bottom: int) -> tuple[list[str], int]:
    """Lines for top - bottom with top >= bottom >= 0, column by column with borrows."""
    dt, db = str(top)[::-1], str(bottom)[::-1]
    borrow, digits, lines = 0, [], []
    for i in range(len(dt)):
        x = int(dt[i]) - borrow
        y = int(db[i]) if i < len(db) else 0
        shown = f"{dt[i]} - {borrow} (borrowed) = {x}, then " if borrow else ""
        if x < y:
            lines.append(f"- {shown}{x} is less than {y}, so borrow 1: {x + 10} - {y} = {x + 10 - y}")
            digits.append(x + 10 - y)
            borrow = 1
        else:
            lines.append(f"- {shown}{x} - {y} = {x - y}")
            digits.append(x - y)
            borrow = 0
    return lines, int("".join(map(str, reversed(digits))))


def _solve_subtraction(q: str) -> str:
    m = _match(r"What is (\d+) - (\d+)\?", q)
    a, b = int(m[1]), int(m[2])
    steps: list[str] = []
    top, bottom, sign = (a, b, "") if a >= b else (b, a, "-")
    if sign:
        steps.append(f"{b} is larger than {a}, so the result is negative: {a} - {b} = -({b} - {a}).")
    if top < 100:
        diff = top - bottom
        steps.append(f"{top} - {bottom} = {diff}.")
    else:
        lines, diff = _column_subtraction(top, bottom)
        steps += [f"Subtract {top} - {bottom} column by column from the right:", *lines,
                  f"Reading the digits from the left: {top} - {bottom} = {diff}."]
    result = -diff if sign else diff
    if sign:
        steps.append(f"So {a} - {b} = {result}.")
    return _finish(steps, str(result))


def _times_single_digit(a: int, d: int) -> tuple[str, int]:
    """'800*4 + 40*4 + 5*4 = 3200 + 160 + 20 = 3380' for a * d (d a single digit)."""
    s = str(a)
    parts = [(int(ch) * 10 ** (len(s) - 1 - i)) for i, ch in enumerate(s) if ch != "0"]
    if len(parts) <= 1:
        return f"{a}*{d} = {a * d}", a * d
    terms = " + ".join(f"{p}*{d}" for p in parts)
    products = " + ".join(str(p * d) for p in parts)
    return f"{terms} = {products} = {a * d}", a * d


def _solve_multiplication(q: str) -> str:
    m = _match(r"What is (\d+) \* (\d+)\?", q)
    a, b = int(m[1]), int(m[2])
    if a < 10 and b < 10:
        return _finish([f"{a} * {b} = {a * b}."], str(a * b))
    steps: list[str] = []
    tens, ones = divmod(b, 10)
    if tens == 0:
        line, product = _times_single_digit(a, ones)
        return _finish([f"{a} * {b} = {line}."], str(product))
    if ones == 0:
        steps.append(f"{a} * {b} = ({a} * {tens}) * 10.")
    else:
        steps.append(f"Split the second number: {a} * {b} = {a} * {tens * 10} + {a} * {ones}.")
        line, part_ones = _times_single_digit(a, ones)
        steps.append(f"{a} * {ones} = {line}.")
    if ones == tens:
        part_tens = part_ones
        steps.append(f"{a} * {tens * 10} = ({a} * {tens}) * 10 = {part_tens} * 10 = {part_tens * 10}.")
    else:
        line, part_tens = _times_single_digit(a, tens)
        steps.append(f"{a} * {tens} = {line}, so {a} * {tens * 10} = {part_tens * 10}.")
    if ones == 0:
        steps.append(f"So {a} * {b} = {a * b}.")
    else:
        steps.append(f"Add the parts: {part_tens * 10} + {part_ones} = {a * b}.")
    return _finish(steps, str(a * b))


def _solve_comparison(q: str) -> str:
    m = _match(r"Which is larger: (\d+) or (\d+)\?", q)
    sa, sb = m[1], m[2]
    a, b = int(sa), int(sb)
    larger = max(a, b)
    if len(sa) != len(sb):
        more = sa if len(sa) > len(sb) else sb
        return _finish([f"{more} has more digits, so it is the larger number."], str(larger))
    for i, (x, y) in enumerate(zip(sa, sb, strict=True)):
        if x != y:
            place = "the first digit" if i == 0 else f"digit {i + 1} from the left"
            same = "" if i == 0 else f"The first {i} digit{'s are' if i > 1 else ' is'} the same. "
            return _finish([f"Both numbers have {len(sa)} digits, so compare them digit by digit from the left.",
                            f"{same}They first differ in {place}: {x} versus {y}.",
                            f"{max(x, y)} is bigger, so {larger} is the larger number."], str(larger))
    raise DatasetError(f"comparison of equal numbers: {q!r}")


def _solve_linear_equation(q: str) -> str:
    m = _match(r"Solve for x: (\d*)x ([+-]) (\d+) = (-?\d+)", q)
    a = int(m[1]) if m[1] else 1
    b = int(m[3]) * (1 if m[2] == "+" else -1)
    c = int(m[4])
    lhs = "x" if a == 1 else f"{a}x"
    steps = []
    if b > 0:
        steps.append(f"Subtract {b} from both sides: {lhs} = {c} - {b} = {c - b}.")
    elif b < 0:
        steps.append(f"Add {-b} to both sides: {lhs} = {c} + {-b} = {c - b}.")
    else:
        steps.append(f"Adding 0 changes nothing: {lhs} = {c}.")
    num = c - b
    if a != 1:
        if num % a:
            raise DatasetError(f"equation has no integer solution: {q!r}")
        steps.append(f"Divide both sides by {a}: x = {num} / {a} = {num // a}.")
    x = num // a
    left = a * x + b
    shown_x = f"({x})" if x < 0 else str(x)
    steps.append(f"Check: {f'{a}*' if a != 1 else ''}{shown_x} {m[2]} {m[3]} = {left}. Correct.")
    return _finish(steps, str(x))


def _solve_modulo(q: str) -> str:
    m = _match(r"What is (\d+) mod (\d+)\?", q)
    a, n = int(m[1]), int(m[2])
    if a < 100:
        quotient, rem = divmod(a, n)
        return _finish([f"{a} mod {n} is the remainder when {a} is divided by {n}.",
                        f"{n} * {quotient} = {n * quotient}, and {a} - {n * quotient} = {rem}."], str(a % n))
    steps = [f"{a} mod {n} is the remainder when {a} is divided by {n}.",
             "Go through the digits from the left, keeping only the remainder:"]
    rem = 0
    for ch in str(a):
        value = rem * 10 + int(ch)
        quotient = value // n
        new = value % n
        if quotient:
            steps.append(f"- {value}: {n} * {quotient} = {n * quotient}, {value} - {n * quotient} = {new}")
        else:
            steps.append(f"- {value} is less than {n}, so the remainder is {new}")
        rem = new
    steps.append(f"The last remainder is {rem}.")
    return _finish(steps, str(rem))


def _solve_sequence(q: str) -> str:
    m = _match(r"What comes next: (-?\d+(?:, -?\d+)+), \?", q)
    seq = [int(v) for v in m[1].split(", ")]
    d = seq[1] - seq[0]
    if any(y - x != d for x, y in itertools.pairwise(seq)):
        raise DatasetError(f"not an arithmetic sequence: {q!r}")
    diffs = ", ".join(f"{y} - ({x}) = {y - x}" if x < 0 else f"{y} - {x} = {y - x}"
                      for x, y in itertools.pairwise(seq[:3]))
    step = f"adds {d}" if d > 0 else f"subtracts {-d}"
    nxt = seq[-1] + d
    sign = "+" if d > 0 else "-"
    return _finish([f"Differences between neighbours: {diffs}. Every step {step}.",
                    f"Next term: {seq[-1]} {sign} {abs(d)} = {nxt}."], str(nxt))


# ---------------------------------------------------------------- reasoning / manipulation
def _solve_sorting(q: str) -> str:
    m = _match(r"Sort ascending: (\d+(?: \d+)*)", q)
    values = [int(v) for v in m[1].split()]
    remaining = list(values)
    steps = ["Repeatedly take the smallest number that is left:"]
    taken: list[int] = []
    while remaining:
        smallest = min(remaining)
        remaining.remove(smallest)
        taken.append(smallest)
        left = " ".join(map(str, remaining)) if remaining else "nothing"
        steps.append(f"- take {smallest}; left: {left}")
    answer = " ".join(map(str, taken))
    return _finish(steps, answer)


def _solve_reverse(q: str) -> str:
    word = _match(r"Reverse the letters of: ([a-z]+)", q)[1]
    return _finish([f"Letters in order: {' '.join(word)}",
                    f"Backwards: {' '.join(reversed(word))}",
                    f"Joined together: {word[::-1]}"], word[::-1])


def _solve_count(q: str) -> str:
    m = _match(r"How many times does the letter '([a-z])' appear in '([a-z]+)'\?", q)
    letter, word = m[1], m[2]
    count, marks = 0, []
    for ch in word:
        if ch == letter:
            count += 1
            marks.append(f"{ch} ({count})")
        else:
            marks.append(ch)
    return _finish([f"Go through '{word}' letter by letter, counting each '{letter}':",
                    ", ".join(marks),
                    f"The letter '{letter}' appears {count} time{'s' if count != 1 else ''}."], str(count))


def _solve_parity(q: str) -> str:
    n = _match(r"Is (\d+) even or odd\?", q)[1]
    last = int(n[-1])
    kind = "even" if last % 2 == 0 else "odd"
    return _finish(["A whole number is even exactly when its last digit is 0, 2, 4, 6 or 8.",
                    f"The last digit of {n} is {last}, which is {kind}, so {n} is {kind}."], kind)


def _eval_flat(expr: str) -> str:
    from foundation_model.data.synthetic import _eval_bool  # the verifier's own evaluator

    return str(_eval_bool(ast.parse(expr, mode="eval").body))


_NOT_LITERAL = re.compile(r"\bnot (True|False)\b")
_INNER_GROUP = re.compile(r"\(([^()]*)\)")


def _solve_logic(q: str) -> str:
    expr = _match(r"Evaluate: ([A-Za-z() ]+)", q)[1]
    steps = ["Simplify step by step: first 'not' in front of a single value, then the innermost parentheses "
             "('not' before 'and', 'and' before 'or'):", expr]
    for _ in range(100):
        if expr in ("True", "False"):
            break
        new = _NOT_LITERAL.sub(lambda mt: "False" if mt[1] == "True" else "True", expr)
        if new == expr:
            new = _INNER_GROUP.sub(lambda mt: _eval_flat(mt[1]), expr)
        if new == expr:
            new = _eval_flat(expr)
        expr = new
        steps.append(f"= {expr}")
    else:  # pragma: no cover - expressions are small
        raise DatasetError(f"boolean expression did not simplify: {q!r}")
    return _finish(steps, expr)


# ---------------------------------------------------------------- programming / structured data
def _solve_trace(q: str) -> str:
    m = _match(r"What does this program print\?\nx = (-?\d+)((?:\nx = x [+*-] \d+)*)\nprint\(x\)", q)
    x = int(m[1])
    steps = [f"x starts at {x}."]
    for op, k_text in re.findall(r"x = x ([+*-]) (\d+)", m[2]):
        k = int(k_text)
        new = x + k if op == "+" else x - k if op == "-" else x * k
        shown = f"({x})" if x < 0 else str(x)
        steps.append(f"x = x {op} {k}: {shown} {op} {k} = {new}")
        x = new
    steps.append(f"print(x) prints {x}.")
    return _finish(steps, str(x))


def _solve_json(q: str) -> str:
    m = _match(r'In (\{.*\}), what is the value of "([a-z]+)"\?', q)
    try:
        value = json.loads(m[1])[m[2]]
    except (json.JSONDecodeError, KeyError) as exc:
        raise DatasetError(f"bad JSON lookup question: {q!r}") from exc
    return _finish([f'Find the key "{m[2]}" in the object: "{m[2]}": {value}.'], str(value))


def _solve_devanagari(q: str) -> str:
    n = _match(r"Write (\d+) in Devanagari digits\.", q)[1]
    table = ", ".join(f"{d}={d.translate(DEVANAGARI)}" for d in "0123456789")
    pairs = ", ".join(f"{d}→{d.translate(DEVANAGARI)}" for d in n)
    return _finish([f"Devanagari digits: {table}.", f"Replace each digit of {n}: {pairs}."], n.translate(DEVANAGARI))


SOLVERS: dict[str, Callable[[str], str]] = {
    "addition": _solve_addition,
    "subtraction": _solve_subtraction,
    "multiplication": _solve_multiplication,
    "comparison": _solve_comparison,
    "linear_equation": _solve_linear_equation,
    "modulo": _solve_modulo,
    "sequence_next": _solve_sequence,
    "sorting": _solve_sorting,
    "reverse": _solve_reverse,
    "count_letter": _solve_count,
    "parity": _solve_parity,
    "boolean_logic": _solve_logic,
    "program_trace": _solve_trace,
    "json_lookup": _solve_json,
    "devanagari_digits": _solve_devanagari,
}


def final_answer(solution: str) -> str:
    """The text after the last ``Answer: `` line of a worked solution."""
    lines = solution.rstrip().splitlines()
    if not lines or not lines[-1].startswith(ANSWER_PREFIX):
        raise DatasetError("a worked solution must end with an 'Answer: ...' line")
    return lines[-1][len(ANSWER_PREFIX):]


def worked_solution(task: str, question: str) -> str:
    """Step-by-step solution ending in ``Answer: ...``, checked against the task's verifier."""
    if task not in SOLVERS:
        raise DatasetError(f"no worked solutions for task {task!r}")
    solution = SOLVERS[task](question)
    expected = TASKS[task].verify(question)
    if final_answer(solution) != expected:
        raise DatasetError(f"{task}: worked solution ends with {final_answer(solution)!r}, "
                           f"the verifier says {expected!r} for {question!r}")
    return solution


__all__ = ["ANSWER_PREFIX", "SOLVERS", "final_answer", "worked_solution"]

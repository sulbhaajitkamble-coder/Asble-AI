"""Synthetic, verifiable tasks: generated locally from a seed, with no third-party content.

Each task has a seeded **generator** (question + canonical answer + difficulty level) and an
independent **verifier** that parses the *question text* and recomputes the answer: evaluation
never trusts a stored answer string.  The generator's own answers are checked against the
verifier when the dataset is built.

Text format, friendly to the byte-level tokenizer::

    Q: What is 4821 + 397?
    A: 5218

Splits are assigned by a SHA-256 hash of the question, so train, validation and test can never
share a question (whatever the seed or sizes); every split is also de-duplicated.

What these tasks are: narrow, checkable skills (arithmetic, ordering, string manipulation,
simple logic, tracing tiny programs, JSON lookup, Devanagari digits).  What they are not:
natural language, world knowledge or general reasoning.  A model trained only on them is a
pipeline check and a narrow-skill model, not an assistant.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import re
import string
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from foundation_model.core.errors import DatasetError

GENERATOR_VERSION = "1"
DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Task:
    name: str
    category: str
    levels: int
    generate: Callable[[np.random.Generator, int], tuple[str, str]]
    verify: Callable[[str], str]  # question text -> canonical answer (independent recomputation)


def _digits(rng: np.random.Generator, n: int) -> int:
    """A uniformly random integer with exactly ``n`` digits (``n == 1`` includes 0)."""
    low = 0 if n == 1 else 10 ** (n - 1)
    return int(rng.integers(low, 10**n))


def _match(pattern: str, question: str) -> re.Match[str]:
    m = re.fullmatch(pattern, question, flags=re.DOTALL)
    if m is None:
        raise DatasetError(f"question does not match the task format: {question!r}")
    return m


# ---------------------------------------------------------------- mathematics
def _gen_add(rng: np.random.Generator, level: int) -> tuple[str, str]:
    a, b = _digits(rng, level), int(rng.integers(0, 10**level))
    if rng.random() < 0.5:
        a, b = b, a
    return f"What is {a} + {b}?", str(a + b)


def _ver_add(q: str) -> str:
    m = _match(r"What is (\d+) \+ (\d+)\?", q)
    return str(int(m[1]) + int(m[2]))


def _gen_sub(rng: np.random.Generator, level: int) -> tuple[str, str]:
    a, b = _digits(rng, level), int(rng.integers(0, 10**level))
    if level >= 3 and rng.random() < 0.3:
        a, b = b, a  # negative results from level 3
    elif b > a:
        a, b = b, a
    return f"What is {a} - {b}?", str(a - b)


def _ver_sub(q: str) -> str:
    m = _match(r"What is (\d+) - (\d+)\?", q)
    return str(int(m[1]) - int(m[2]))


def _gen_mul(rng: np.random.Generator, level: int) -> tuple[str, str]:
    a, b = _digits(rng, level), _digits(rng, min(level, 2))
    return f"What is {a} * {b}?", str(a * b)


def _ver_mul(q: str) -> str:
    m = _match(r"What is (\d+) \* (\d+)\?", q)
    return str(int(m[1]) * int(m[2]))


def _gen_compare(rng: np.random.Generator, level: int) -> tuple[str, str]:
    a = _digits(rng, level + 1)
    while True:
        if rng.random() < 0.5:  # change one digit: forces a digit-by-digit comparison
            s = list(str(a))
            i = int(rng.integers(len(s)))
            s[i] = str(int(rng.integers(1 if i == 0 else 0, 10)))
            b = int("".join(s))
        else:
            b = _digits(rng, level + 1)
        if b != a:
            break
    return f"Which is larger: {a} or {b}?", str(max(a, b))


def _ver_compare(q: str) -> str:
    m = _match(r"Which is larger: (\d+) or (\d+)\?", q)
    return str(max(int(m[1]), int(m[2])))


def _gen_equation(rng: np.random.Generator, level: int) -> tuple[str, str]:
    a_max, x_lim, b_lim = {1: (1, 50, 50), 2: (12, 30, 50), 3: (20, 100, 200)}[level]
    a = 1 if level == 1 else int(rng.integers(2, a_max + 1))
    x = int(rng.integers(0 if level == 1 else -x_lim, x_lim + 1))
    b = int(rng.integers(0 if level == 1 else -b_lim, b_lim + 1))
    c = a * x + b
    coef = "" if a == 1 else str(a)
    return f"Solve for x: {coef}x {'+' if b >= 0 else '-'} {abs(b)} = {c}", str(x)


def _ver_equation(q: str) -> str:
    m = _match(r"Solve for x: (\d*)x ([+-]) (\d+) = (-?\d+)", q)
    a = int(m[1]) if m[1] else 1
    b = int(m[3]) * (1 if m[2] == "+" else -1)
    num = int(m[4]) - b
    if a == 0 or num % a:
        raise DatasetError(f"equation has no integer solution: {q!r}")
    return str(num // a)


def _gen_mod(rng: np.random.Generator, level: int) -> tuple[str, str]:
    a = _digits(rng, level)
    m = int(rng.integers(2, 6 if level == 1 else 13))
    return f"What is {a} mod {m}?", str(a % m)


def _ver_mod(q: str) -> str:
    m = _match(r"What is (\d+) mod (\d+)\?", q)
    return str(int(m[1]) % int(m[2]))


def _gen_sequence(rng: np.random.Generator, level: int) -> tuple[str, str]:
    lo, hi, d_lim = {1: (0, 50, 9), 2: (-50, 100, 12), 3: (-500, 500, 50)}[level]
    start = int(rng.integers(lo, hi + 1))
    d = int(rng.integers(1, d_lim + 1)) if level == 1 else int(rng.choice([v for v in range(-d_lim, d_lim + 1) if v]))
    seq = [start + d * i for i in range(int(rng.integers(3, 4 + level)) + 1)]
    return f"What comes next: {', '.join(map(str, seq))}, ?", str(seq[-1] + d)


def _ver_sequence(q: str) -> str:
    m = _match(r"What comes next: (-?\d+(?:, -?\d+)+), \?", q)
    seq = [int(v) for v in m[1].split(", ")]
    d = seq[1] - seq[0]
    if any(b - a != d for a, b in itertools.pairwise(seq)):
        raise DatasetError(f"not an arithmetic sequence: {q!r}")
    return str(seq[-1] + d)


# ---------------------------------------------------------------- reasoning / manipulation
def _gen_sort(rng: np.random.Generator, level: int) -> tuple[str, str]:
    values = [int(v) for v in rng.integers(0, 100, size=level + 2)]
    return "Sort ascending: " + " ".join(map(str, values)), " ".join(map(str, sorted(values)))


def _ver_sort(q: str) -> str:
    m = _match(r"Sort ascending: (\d+(?: \d+)*)", q)
    return " ".join(map(str, sorted(int(v) for v in m[1].split())))


def _gen_reverse(rng: np.random.Generator, level: int) -> tuple[str, str]:
    word = "".join(rng.choice(list(string.ascii_lowercase), size=2 * level + 1))
    return f"Reverse the letters of: {word}", word[::-1]


def _ver_reverse(q: str) -> str:
    return _match(r"Reverse the letters of: ([a-z]+)", q)[1][::-1]


def _gen_count(rng: np.random.Generator, level: int) -> tuple[str, str]:
    word = "".join(rng.choice(list("abcd"), size=2 + 2 * level))
    letter = str(rng.choice(list("abcd")))
    return f"How many times does the letter '{letter}' appear in '{word}'?", str(word.count(letter))


def _ver_count(q: str) -> str:
    m = _match(r"How many times does the letter '([a-z])' appear in '([a-z]+)'\?", q)
    return str(m[2].count(m[1]))


def _gen_parity(rng: np.random.Generator, level: int) -> tuple[str, str]:
    n = _digits(rng, level)
    return f"Is {n} even or odd?", "even" if n % 2 == 0 else "odd"


def _ver_parity(q: str) -> str:
    return "even" if int(_match(r"Is (\d+) even or odd\?", q)[1]) % 2 == 0 else "odd"


def _bool_expr(rng: np.random.Generator, depth: int) -> str:
    if depth == 0:
        return "True" if rng.random() < 0.5 else "False"
    roll = rng.random()
    if roll < 0.2:
        inner = _bool_expr(rng, depth - 1)
        return f"not {inner}" if inner in ("True", "False") or inner.startswith("(") else f"not ({inner})"
    op = "and" if roll < 0.6 else "or"
    return f"({_bool_expr(rng, depth - 1)} {op} {_bool_expr(rng, int(rng.integers(0, depth)))})"


def _gen_logic(rng: np.random.Generator, level: int) -> tuple[str, str]:
    """Balanced: the answer is True or False with equal probability (random expressions are
    mostly True, which would let "always True" look like skill)."""
    want = "True" if rng.random() < 0.5 else "False"
    for _ in range(100):
        question = f"Evaluate: {_bool_expr(rng, level)}"
        answer = _ver_logic(question)
        if answer == want:
            break
    return question, answer


def _eval_bool(node: ast.AST) -> bool:
    """Evaluate a parsed expression made only of True/False, and, or, not (nothing is executed)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_bool(node.operand)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        values = [_eval_bool(v) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    raise DatasetError(f"unsupported element in a boolean expression: {ast.dump(node)[:80]}")


def _ver_logic(q: str) -> str:
    expr = _match(r"Evaluate: ([A-Za-z() ]+)", q)[1]
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise DatasetError(f"malformed boolean expression: {expr!r}") from exc
    return str(_eval_bool(tree.body))


# ---------------------------------------------------------------- programming / structured data
def _gen_trace(rng: np.random.Generator, level: int) -> tuple[str, str]:
    lines = [f"x = {int(rng.integers(0, 10))}"]
    for _ in range(level):
        op = str(rng.choice(["+", "-", "*"]))
        k = int(rng.integers(2, 4)) if op == "*" else int(rng.integers(1, 10))
        lines.append(f"x = x {op} {k}")
    question = "What does this program print?\n" + "\n".join(lines) + "\nprint(x)"
    return question, _ver_trace(question)


def _ver_trace(q: str) -> str:
    m = _match(r"What does this program print\?\nx = (-?\d+)((?:\nx = x [+*-] \d+)*)\nprint\(x\)", q)
    x = int(m[1])
    for op, k in re.findall(r"x = x ([+*-]) (\d+)", m[2]):
        x = x + int(k) if op == "+" else x - int(k) if op == "-" else x * int(k)
    return str(x)


def _gen_json(rng: np.random.Generator, level: int) -> tuple[str, str]:
    keys: list[str] = []
    while len(keys) < level + 1:
        key = "".join(rng.choice(list(string.ascii_lowercase), size=3))
        if key not in keys:
            keys.append(key)
    obj = {k: int(rng.integers(0, 1000)) for k in keys}
    target = keys[int(rng.integers(len(keys)))]
    return f'In {json.dumps(obj)}, what is the value of "{target}"?', str(obj[target])


def _ver_json(q: str) -> str:
    m = _match(r'In (\{.*\}), what is the value of "([a-z]+)"\?', q)
    try:
        return str(json.loads(m[1])[m[2]])
    except (json.JSONDecodeError, KeyError) as exc:
        raise DatasetError(f"bad JSON lookup question: {q!r}") from exc


def _gen_devanagari(rng: np.random.Generator, level: int) -> tuple[str, str]:
    n = _digits(rng, level)
    return f"Write {n} in Devanagari digits.", str(n).translate(DEVANAGARI)


def _ver_devanagari(q: str) -> str:
    return _match(r"Write (\d+) in Devanagari digits\.", q)[1].translate(DEVANAGARI)


TASKS: dict[str, Task] = {t.name: t for t in (
    Task("addition", "mathematics", 5, _gen_add, _ver_add),
    Task("subtraction", "mathematics", 5, _gen_sub, _ver_sub),
    Task("multiplication", "mathematics", 3, _gen_mul, _ver_mul),
    Task("comparison", "mathematics", 4, _gen_compare, _ver_compare),
    Task("linear_equation", "mathematics", 3, _gen_equation, _ver_equation),
    Task("modulo", "mathematics", 4, _gen_mod, _ver_mod),
    Task("sequence_next", "mathematics", 3, _gen_sequence, _ver_sequence),
    Task("sorting", "reasoning", 6, _gen_sort, _ver_sort),
    Task("reverse", "reasoning", 5, _gen_reverse, _ver_reverse),
    Task("count_letter", "reasoning", 5, _gen_count, _ver_count),
    Task("parity", "reasoning", 6, _gen_parity, _ver_parity),
    Task("boolean_logic", "reasoning", 3, _gen_logic, _ver_logic),
    Task("program_trace", "programming", 4, _gen_trace, _ver_trace),
    Task("json_lookup", "structured_data", 5, _gen_json, _ver_json),
    Task("devanagari_digits", "multilingual", 6, _gen_devanagari, _ver_devanagari),
)}


def format_example(question: str, answer: str) -> str:
    return f"Q: {question}\nA: {answer}\n"


def eval_prompt(question: str) -> str:
    return f"Q: {question}\nA:"


_COMMUTATIVE = {
    "addition": r"What is (\d+) \+ (\d+)\?",
    "multiplication": r"What is (\d+) \* (\d+)\?",
    "comparison": r"Which is larger: (\d+) or (\d+)\?",
}


def split_key(task: str, question: str) -> str:
    """The key a split is decided by: ``a + b`` and ``b + a`` share one, so a test question's
    commutative twin can never be in the training split."""
    pattern = _COMMUTATIVE.get(task)
    if pattern is not None:
        m = re.fullmatch(pattern, question)
        if m is not None:
            return f"{task}:{' '.join(sorted((m[1], m[2])))}"
    return question


def split_of(question: str, *, task: str = "", validation_permille: int = 20, test_permille: int = 20) -> str:
    key = split_key(task, question) if task else question
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 1000
    if bucket < test_permille:
        return "test"
    if bucket < test_permille + validation_permille:
        return "validation"
    return "train"


def check_answer(task: str, question: str, model_answer: str) -> bool:
    """True when ``model_answer`` (whitespace-stripped) equals the independently recomputed answer."""
    return model_answer.strip() == TASKS[task].verify(question)


def generate_task_split(task: Task, rng: np.random.Generator, targets: dict[str, int], *,
                        max_attempt_factor: int = 50,
                        accept: Callable[[str], bool] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Draw questions until every split has its target; ``accept`` may refuse a question, and
    another is drawn in its place (without it, the draw is the same as before it existed)."""
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    seen: set[str] = set()
    attempts, limit = 0, max_attempt_factor * max(sum(targets.values()), 1)
    while any(len(out[s]) < targets.get(s, 0) for s in SPLITS) and attempts < limit:
        attempts += 1
        level = int(rng.integers(1, task.levels + 1))
        question, answer = task.generate(rng, level)
        if question in seen:
            continue
        split = split_of(question, task=task.name)
        if len(out[split]) >= targets.get(split, 0):
            continue
        if accept is not None and not accept(question):
            seen.add(question)
            continue
        if task.verify(question) != answer:  # generator and verifier must agree
            raise DatasetError(f"{task.name}: generator answer {answer!r} != verifier for {question!r}")
        seen.add(question)
        out[split].append({"task": task.name, "category": task.category, "level": level, "question": question,
                           "answer": answer, "text": format_example(question, answer)})
    return out


def build_dataset(out_dir: str | Path, *, seed: int, train_per_task: int, validation_per_task: int,
                  test_per_task: int, tasks: Sequence[str] | None = None) -> dict[str, Any]:
    """Write ``{train,validation,test}.jsonl``, one manifest per split and a generation report."""
    from foundation_model.core.config import sha256_file
    from foundation_model.data.manifests import DataFile, DatasetManifest, LicenseInfo, ProvenanceInfo

    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise DatasetError(f"{root} exists and is not empty; choose a new directory (datasets are never overwritten)")
    names = list(tasks or TASKS)
    unknown = [n for n in names if n not in TASKS]
    if unknown:
        raise DatasetError(f"unknown task(s) {unknown}; known: {sorted(TASKS)}")
    targets = {"train": train_per_task, "validation": validation_per_task, "test": test_per_task}
    rows: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for i, name in enumerate(names):
        produced = generate_task_split(TASKS[name], np.random.default_rng([seed, i]), targets)
        for split in SPLITS:
            rows[split].extend(produced[split])
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"generator": f"foundation_model.data.synthetic v{GENERATOR_VERSION}", "seed": seed,
                              "tasks": names, "targets_per_task": targets, "files": {}, "counts": {}}
    keys = {s: {split_key(r["task"], r["question"]) for r in rows[s]} for s in SPLITS}
    report["split_overlap"] = {f"{a}&{b}": len(keys[a] & keys[b])
                               for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    report["split_overlap_note"] = ("questions compared by split key (exact text; operand order ignored for "
                                    "addition, multiplication and comparison)")
    report["shortfall"] = {name: {s: targets[s] - report_counts for s in SPLITS
                                  if (report_counts := sum(1 for r in rows[s] if r["task"] == name)) < targets[s]}
                           for name in names}
    report["shortfall"] = {k: v for k, v in report["shortfall"].items() if v}
    if any(report["split_overlap"].values()):
        raise DatasetError(f"split overlap detected: {report['split_overlap']}")
    for split in SPLITS:
        order = np.random.default_rng([seed, 99, SPLITS.index(split)]).permutation(len(rows[split]))
        path = root / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for j, k in enumerate(order):
                fh.write(json.dumps({"id": f"{split}-{j:07d}", **rows[split][int(k)]}, ensure_ascii=False) + "\n")
        report["files"][split] = {"path": path.name, "records": len(rows[split]), "sha256": sha256_file(path)}
        report["counts"][split] = dict(Counter(r["task"] for r in rows[split]))
        manifest = DatasetManifest(
            name=f"synthetic-verifiable-{split}", version=f"v{GENERATOR_VERSION}-seed{seed}",
            description=f"Synthetic verifiable tasks ({split} split), generated locally; no third-party content. "
                        "English templates; one task writes numbers in Devanagari digits.",
            text_field="text",
            license=LicenseInfo(spdx="LicenseRef-locally-generated", reviewed=False, reviewed_by="",
                                notes="Generated by this project's code from a seed; contains no third-party text. "
                                      "The owner decides how it may be used and licensed."),
            provenance=ProvenanceInfo(source="generated locally by foundation_model.data.synthetic",
                                      authorized_for_training=False, contains_personal_data="no"),
            files=[DataFile(path=path.name, format="jsonl", sha256=report["files"][split]["sha256"],
                            num_records=len(rows[split]), languages=["en"], domain="synthetic-verifiable")],
        )
        manifest.save(root / f"{split}.manifest.yaml")
    (root / "generation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


__all__ = ["SPLITS", "TASKS", "Task", "build_dataset", "check_answer", "eval_prompt", "format_example", "split_of"]

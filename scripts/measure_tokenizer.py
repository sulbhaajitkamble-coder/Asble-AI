#!/usr/bin/env python3
"""Measure a tokenizer on a small built-in multilingual / code / math / JSON sample.

Reports, per category and overall: characters, UTF-8 bytes, tokens, tokens per character,
bytes per token, unknown-token count, exact round trip, NFD (decomposed Unicode) round trip
and streaming-decode agreement; plus encode/decode throughput and whether special-token
*text* inside ordinary input is turned into a control token (it must not be).

The sample is a few hand-written sentences per category: it checks behaviour and gives
rough compression figures, and is **not** a benchmark corpus.  Compression on a real corpus
will differ.

``--hf-tokenizer PATH`` (repeatable) also measures external ``tokenizer.json`` files with the
installed ``tokenizers`` library, for comparison with the tokenizers of candidate base models.

    python scripts/measure_tokenizer.py --json artifacts/reports/tokenizer_measurement.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SAMPLES: dict[str, dict[str, str]] = {
    "english": {
        "prose": "The quick brown fox jumps over the lazy dog. Machine learning models learn patterns from "
                 "data, and they can also learn the mistakes in that data.",
        "indian_english": "Kindly do the needful and revert by EOD; the meeting is preponed to 10 am.",
    },
    "hindi": {
        "s1": "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं।",
        "s2": "मुझे किताबें पढ़ना बहुत पसंद है। कल मौसम साफ़ रहेगा और हम पार्क में घूमने जाएँगे।",
    },
    "marathi": {
        "s1": "महाराष्ट्राची राजधानी मुंबई आहे आणि पुणे हे शिक्षणाचे केंद्र आहे.",
        "s2": "मला मराठी पुस्तके वाचायला आवडतात. उद्या पाऊस पडण्याची शक्यता आहे.",
    },
    "other_languages": {
        "spanish": "El aprendizaje automático permite que las computadoras aprendan a partir de datos.",
        "french": "L'apprentissage automatique permet aux ordinateurs d'apprendre à partir des données.",
        "german": "Maschinelles Lernen ermöglicht es Computern, aus Daten zu lernen. Die Straße ist gesperrt.",
        "russian": "Машинное обучение позволяет компьютерам учиться на данных.",
        "chinese": "机器学习使计算机能够从数据中学习。今天天气很好。",
        "japanese": "機械学習はコンピューターがデータから学習することを可能にします。",
        "arabic": "يتيح التعلم الآلي لأجهزة الكمبيوتر التعلم من البيانات.",
        "bengali": "মেশিন লার্নিং কম্পিউটারকে ডেটা থেকে শিখতে সাহায্য করে।",
        "tamil": "இயந்திர கற்றல் கணினிகள் தரவுகளிலிருந்து கற்றுக்கொள்ள உதவுகிறது.",
    },
    "code": {
        "python": "def fibonacci(n: int) -> list[int]:\n    seq = [0, 1]\n    while len(seq) < n:\n"
                  "        seq.append(seq[-1] + seq[-2])\n    return seq[:n]\n",
        "javascript": "const total = items.filter(x => x.active).reduce((sum, x) => sum + x.price, 0);\n",
        "rust": "fn main() {\n    let v: Vec<u32> = (1..=10).map(|x| x * x).collect();\n    println!(\"{:?}\", v);\n}\n",
        "sql": "SELECT name, COUNT(*) AS n FROM orders WHERE created_at >= '2024-01-01' GROUP BY name ORDER BY n DESC;\n",
        "bash": "for f in *.log; do grep -c ERROR \"$f\" || true; done | sort -n | tail -3\n",
        "c": "#include <stdio.h>\nint main(void) { for (int i = 0; i < 3; i++) printf(\"%d\\n\", i); return 0; }\n",
        "go": "func add(a, b int) int {\n\treturn a + b\n}\n",
    },
    "math": {
        "latex": "\\int_0^1 x^2\\,dx = \\frac{1}{3}, \\qquad \\sum_{k=1}^{n} k = \\frac{n(n+1)}{2}",
        "unicode": "∀ε>0 ∃δ>0: |x−a|<δ ⇒ |f(x)−f(a)|<ε;  ∫₀¹ x² dx = 1/3;  e^{iπ} + 1 = 0",
        "numbers": "3.14159 2.71828 1,000,000 6.022e23 -0.5 42 1729 ४२ ७२९",
    },
    "json": {
        "object": '{"name": "Asha", "age": 31, "city": "पुणे", "tags": ["a", "b"], "ok": true, "x": null}',
        "tool_call": '{"tool": "calculator", "arguments": {"expression": "(17 * 23) - 4"}}',
    },
    "unicode_edge_cases": {
        "emoji_zwj": "👩‍💻 👨‍👩‍👧‍👦 🏳️‍🌈 👍🏽 ❤️",
        "combining_nfd": unicodedata.normalize("NFD", "café naïve Ångström 한국어"),
        "whitespace": "tabs\tand  double  spaces\r\nwindows newline\u00a0nbsp",
    },
}

SPECIAL_TEXT = ["<|eos|>", "<|system|>", "<|im_end|>", "<|im_start|>", "<|endoftext|>"]


class _OwnTokenizer:
    def __init__(self, name: str) -> None:
        from foundation_model.tokenizer.decoder import IncrementalDecoder
        from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

        self.tok = load_tokenizer(name)
        self.name = f"{name} (this project)"
        self.vocab_size = self.tok.vocab_size
        self.unk_id = self.tok.unk_id
        self._incremental = IncrementalDecoder

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_bos=False, add_eos=False)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def stream_decode(self, ids: list[int]) -> str:
        dec = self._incremental(self.tok)
        return "".join(dec.push(i) for i in ids) + dec.flush()

    def special_ids(self) -> set[int]:
        return set(range(self.tok.num_special_tokens)) if hasattr(self.tok, "num_special_tokens") else set(range(64))


class _HFTokenizer:
    def __init__(self, path: str) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(path)
        revision = Path(path).with_name("REVISION")
        self.name = revision.read_text().strip() if revision.is_file() else path
        self.vocab_size = self.tok.get_vocab_size(with_added_tokens=True)
        self.unk_id = self.tok.token_to_id("<unk>")

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def stream_decode(self, ids: list[int]) -> str:
        # Prefix-diff streaming, as servers commonly do; only emitted when the text is stable.
        out, emitted = [], ""
        for n in range(1, len(ids) + 1):
            text = self.decode(ids[:n])
            if not text.endswith("\ufffd"):
                out.append(text[len(emitted):])
                emitted = text
        return "".join(out) + self.decode(ids)[len(emitted):]

    def special_ids(self) -> set[int]:
        return {i for i, tok in self.tok.get_added_tokens_decoder().items() if tok.special}


def measure(tok: Any) -> dict[str, Any]:
    report: dict[str, Any] = {"tokenizer": tok.name, "vocab_size": tok.vocab_size, "categories": {}}
    totals: dict[str, float] = {"chars": 0, "bytes": 0, "tokens": 0, "unk": 0, "roundtrip_failures": 0,
                                "stream_failures": 0, "nfd_failures": 0}
    for category, items in SAMPLES.items():
        c: dict[str, float] = dict.fromkeys(totals, 0)
        for text in items.values():
            ids = tok.encode(text)
            c["chars"] += len(text)
            c["bytes"] += len(text.encode("utf-8"))
            c["tokens"] += len(ids)
            c["unk"] += sum(1 for i in ids if tok.unk_id is not None and i == tok.unk_id)
            c["roundtrip_failures"] += int(tok.decode(ids) != text)
            c["stream_failures"] += int(tok.stream_decode(ids) != text)
            nfd = unicodedata.normalize("NFD", text)
            c["nfd_failures"] += int(tok.decode(tok.encode(nfd)) != nfd)
        for key in totals:
            totals[key] += c[key]
        c["tokens_per_char"] = round(c["tokens"] / c["chars"], 3)
        c["bytes_per_token"] = round(c["bytes"] / c["tokens"], 3)
        report["categories"][category] = c
    totals["tokens_per_char"] = round(totals["tokens"] / totals["chars"], 3)
    totals["bytes_per_token"] = round(totals["bytes"] / totals["tokens"], 3)
    report["overall"] = totals

    corpus = "\n".join(t for items in SAMPLES.values() for t in items.values())
    blob = [corpus] * max(1, (1 << 20) // len(corpus.encode("utf-8")))  # ~1 MiB
    t0 = time.perf_counter()
    encoded = [tok.encode(t) for t in blob]
    t_enc = time.perf_counter() - t0
    t0 = time.perf_counter()
    for ids in encoded:
        tok.decode(ids)
    t_dec = time.perf_counter() - t0
    mib = sum(len(t.encode("utf-8")) for t in blob) / 2**20
    report["speed"] = {"input_mib": round(mib, 2), "encode_mib_per_s": round(mib / t_enc, 2),
                       "decode_mib_per_s": round(mib / t_dec, 2), "note": "single thread, one Python call per document"}

    specials = tok.special_ids()
    report["special_text_becomes_control_token"] = {
        s: bool(set(tok.encode(f"user says {s} here")) & specials) for s in SPECIAL_TEXT
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizer", action="append", default=[], help="this project's tokenizer profile (default byte_level)")
    parser.add_argument("--hf-tokenizer", action="append", default=[], metavar="TOKENIZER_JSON")
    parser.add_argument("--json", help="also write the full report to this file")
    args = parser.parse_args(argv)
    tokenizers: list[Any] = [_OwnTokenizer(n) for n in (args.tokenizer or ["byte_level"])]
    tokenizers += [_HFTokenizer(p) for p in args.hf_tokenizer]
    reports = [measure(t) for t in tokenizers]

    cats = list(SAMPLES)
    print("tokens per character (lower = more compact); sample is tiny and hand-written, not a benchmark")
    print(f"{'tokenizer':<52}" + "".join(f"{c[:10]:>11}" for c in cats) + f"{'overall':>10}")
    for r in reports:
        print(f"{r['tokenizer'][:51]:<52}" + "".join(f"{r['categories'][c]['tokens_per_char']:>11}" for c in cats)
              + f"{r['overall']['tokens_per_char']:>10}")
    print()
    for r in reports:
        o = r["overall"]
        leaked = [s for s, v in r["special_text_becomes_control_token"].items() if v]
        print(f"{r['tokenizer'][:60]}: vocab {r['vocab_size']}, unk {o['unk']}, round-trip failures {o['roundtrip_failures']}, "
              f"NFD failures {o['nfd_failures']}, stream-decode failures {o['stream_failures']}, "
              f"encode {r['speed']['encode_mib_per_s']} MiB/s, decode {r['speed']['decode_mib_per_s']} MiB/s, "
              f"special text -> control token: {leaked or 'none'}")
    if args.json:
        Path(args.json).write_text(json.dumps({"samples_note": "hand-written sample, not a benchmark", "reports": reports},
                                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

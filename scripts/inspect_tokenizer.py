#!/usr/bin/env python3
"""Inspect a tokenizer: metadata, special tokens and how sample texts are encoded.

Only tokenizers that exist locally can be loaded.  No BPE vocabulary has been trained in
this project, so the BPE profiles report that clearly instead of loading anything; this
script never trains or downloads a tokenizer.

    python scripts/inspect_tokenizer.py
    python scripts/inspect_tokenizer.py --text "def f(x): return x ** 2" --show-pieces
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SAMPLES = [
    "Hello, world!",
    "नमस्ते दुनिया — मराठी आणि हिंदी",
    "def square(x: int) -> int:\n    return x * x",
    "emoji: 🎉 and math: ∑ x² ≤ 10",
]


def main(argv: list[str] | None = None) -> int:
    from foundation_model.core.errors import TokenizerError
    from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", default="byte_level", help="tokenizer profile (configs/tokenizer/<name>.yaml)")
    parser.add_argument("--text", action="append", help="text to encode (repeatable; default: built-in samples)")
    parser.add_argument("--show-pieces", action="store_true", help="print each token's bytes")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        tokenizer = load_tokenizer(args.tokenizer)
    except TokenizerError as exc:
        print(f"Tokenizer {args.tokenizer!r} is not available: {exc}", file=sys.stderr)
        return 1

    samples = []
    for text in args.text or DEFAULT_SAMPLES:
        ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        decoded = tokenizer.decode(ids)
        entry: dict[str, object] = {
            "text": text,
            "utf8_bytes": len(text.encode("utf-8")),
            "tokens": len(ids),
            "bytes_per_token": round(len(text.encode("utf-8")) / max(len(ids), 1), 3),
            "round_trip_ok": decoded == tokenizer.normalizer(text),
            "ids": ids,
        }
        if args.show_pieces:
            entry["pieces"] = [tokenizer.id_to_bytes(i).decode("utf-8", errors="backslashreplace") for i in ids]
        samples.append(entry)

    info = tokenizer.describe()
    if args.json:
        print(json.dumps({"tokenizer": info, "samples": samples}, indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(info, indent=2, ensure_ascii=False))
    for entry in samples:
        print(f"\n{entry['text']!r}")
        print(f"  {entry['tokens']} tokens for {entry['utf8_bytes']} UTF-8 bytes "
              f"({entry['bytes_per_token']} bytes/token), round trip ok: {entry['round_trip_ok']}")
        print(f"  ids: {entry['ids']}")
        if args.show_pieces:
            print(f"  pieces: {entry['pieces']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

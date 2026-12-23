# Tokenizer

Status: the **byte-level tokenizer is implemented, tested and usable now.** The **BPE
tokenizer and its trainer are implemented and tested with hand-written merges, but no BPE
vocabulary has been trained**, so the `bpe_*` profiles refuse to load. Tokenizer training is
locked (`TOKENIZER_TRAINING_ENABLED=false`) and was never run during development.

## One ID layout for every tokenizer

| IDs | Meaning |
|---|---|
| 0–63 | special tokens (31 named, 33 reserved for future use) |
| 64–319 | the 256 byte values: byte `b` is ID `64 + b` |
| 320 and up | BPE merges, in merge order (BPE profiles only) |

Because the first 320 IDs are identical everywhere, a byte-level model's embedding rows keep
their meaning if the vocabulary later grows with BPE merges, and any text can be encoded with
no unknown tokens.

### Special tokens

| ID | Token | Use |
|---|---|---|
| 0 | `<\|pad\|>` | padding |
| 1 | `<\|bos\|>` | beginning of sequence |
| 2 | `<\|eos\|>` | end of sequence |
| 3 | `<\|unk\|>` | reserved (byte fallback means it is never produced) |
| 4–7 | `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|tool\|>` | chat roles |
| 8–9 | `<\|end_of_message\|>`, `<\|end_of_turn\|>` | message and turn ends |
| 10–13 | `<\|tool_call\|>` … `<\|/tool_call\|>`, `<\|tool_result\|>` … `<\|/tool_result\|>` | tool calling |
| 14–16 | `<\|reasoning\|>` … `<\|/reasoning\|>`, `<\|channel\|>` | optional reasoning or channel spans |
| 17–18 | `<\|untrusted\|>` … `<\|/untrusted\|>` | wraps tool results and retrieved text |
| 19–27 | `<\|image\|>`, `<\|audio\|>`, `<\|video_frame\|>` and start/end markers | reserved for future multimodal input (the model is text-only) |
| 28–30 | `<\|fim_prefix\|>`, `<\|fim_middle\|>`, `<\|fim_suffix\|>` | fill-in-the-middle |
| 31–63 | `<\|reserved_special_N\|>` | reserved |

The tokens are defined in `tokenizer/special_tokens.py`, and a manifest stored with every
saved tokenizer pins their IDs.

### Untrusted text never becomes a special token

`encode(text)` never produces special-token IDs from text unless the caller passes
`allow_special` explicitly. A user who types `<|assistant|>` gets ordinary byte tokens,
not a role switch. The chat template inserts role and control tokens **by ID**, and
`contains_special_text` reports literal special-token strings for audits.

## Byte-level tokenizer (`tokenizer/byte_level.py`)

* 320 IDs, lossless: `decode(encode(text)) == text` for every string, including emoji,
  Devanagari, CJK, code and control characters. Invalid UTF-8 inside an ID sequence decodes to
  U+FFFD and never raises.
* Adds `<|bos|>` by default (`add_bos`), not `<|eos|>`.
* One token per UTF-8 byte, so sequences are long: Devanagari text costs about three tokens per
  character. This is the price of having no trained vocabulary.

```bash
python scripts/inspect_tokenizer.py --show-pieces
```

## BPE tokenizer (`tokenizer/bpe.py`)

* A byte-level BPE whose fast path is Hugging Face `tokenizers` (the library only, never a
  downloaded vocabulary), converted to the canonical ID layout above.
* A dependency-free reference encoder (`ReferenceBPE`) and a pure-Python pre-tokeniser
  (`tokenizer/pretokenizer.py`) implement the same algorithm. Tests check that both paths
  agree and round-trip, using hand-written merges (`BPETokenizer(MERGES)`), and that a
  zero-merge BPE equals the byte-level tokenizer.
* Pre-tokenisation keeps combining marks (`\p{M}`) attached to their letters, so Devanagari,
  Tamil, Bengali, Thai and other abugidas are not split inside a syllable. Numbers are grouped
  in at most three digits, and contractions are split as usual.
* Profiles `bpe_16k`, `bpe_32k`, `bpe_64k`, `bpe_128k` (`configs/tokenizer/`) describe the
  vocabulary sizes 16,384, 32,768, 65,536 and 128,256. Loading one fails with
  `TokenizerError: BPE tokenizer 'bpe_32k' has no trained vocabulary at artifacts/tokenizer/bpe_32k …`
  until the owner trains it.

## Other components

* `normalizer.py`: `none` (default, lossless) or Unicode `NFC` / `NFKC`.
* `postprocessor.py`: special-token wrapping (BOS/EOS), truncation and batch padding (left
  or right), in pure Python.
* `decoder.py`: incremental decoding that holds back incomplete UTF-8 sequences, used for
  streaming.
* `interface.py`: `BaseTokenizer` (batch encode/decode, special-token helpers, a fingerprint
  of vocabulary, specials and settings, `save` / `load` with metadata).
* `tokenizer_registry.py`: `load_tokenizer(name_or_path)` resolves a profile or a saved
  directory. Nothing is ever fetched from the network.

## Chat template (`conversation/templates.py`)

```
<|bos|>
<|system|> TEXT <|end_of_turn|>
<|user|> TEXT <|end_of_turn|>
<|assistant|> TEXT <|tool_call|> {"name": ..., "arguments": ...} <|/tool_call|> <|end_of_turn|>
<|tool|> <|tool_result|> <|untrusted|> TEXT <|/untrusted|> <|/tool_result|> <|end_of_turn|>
<|assistant|>            <- generation prompt
```

`render()` also returns an `assistant_mask` (the tokens a fine-tuning loss trains on), so
training and inference share one definition of the format. An untrained model has not learned
this format; it is a convention that SFT data would teach.

## Training a BPE vocabulary (future, owner-approved only)

`tokenizer/tokenizer_trainer.py` (`train_bpe_tokenizer`) is complete code that has never been
run. Its first action is `begin_training_run`, which raises `TrainingLockedError` and reads
no data unless every approval condition holds. A test passes it a corpus iterator that fails if
touched and checks that it is never read. A future run would:

1. Prepare a local, licence-reviewed corpus with a dataset manifest (`fm data create-manifest`,
   then review the licence and provenance fields; see [TRAINING_GUIDE.md](TRAINING_GUIDE.md)).
2. Copy `configs/training/tokenizer.yaml` to a dedicated run file (not a template), with a
   run ID, an output directory, a hardware budget and the manifest.
3. `fm train validate --config <run.yaml> --out <report.json>`, then sign an approval record
   (`fm train approval-template`).
4. With `TOKENIZER_TRAINING_ENABLED=true` set deliberately:
   `fm tokenizer train --config <run.yaml> --i-approve-training --confirm-run-id <id> --approval <record.yaml> --validation-report <report.json>`.

The trained merges are mapped to the canonical layout and saved with provenance (run ID,
configuration hash, documents and bytes read). Changing the tokenizer of an existing
checkpoint is a model change: a checkpoint stores its tokenizer with a fingerprint, and
loading fails if the stored tokenizer no longer matches it.

## Evaluating a tokenizer

`fm eval tokenizer --tokenizer byte_level --file <local text or jsonl>` reports bytes per
token, tokens per word and round-trip exactness (`evaluation/tokenizer_eval.py`). No tokenizer
evaluation has been run on real data in this project.

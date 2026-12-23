"""Byte-level BPE tokenizer backed by HF ``tokenizers``, plus a pure-Python reference.

Canonical ID layout (identical for every BPE vocabulary of this project)::

    0   .. 63        special tokens (manifest)
    64  .. 319       the 256 single-byte tokens, ID = 64 + byte value
    320 .. V-1       merged tokens, in merge order

Because the byte tokens sit at the same IDs as in :class:`ByteLevelTokenizer`, a BPE
tokenizer with zero merges is *exactly* the byte-level tokenizer — a property the test
suite uses to validate the HF pipeline without any training.

Vocabularies are learned by :mod:`~foundation_model.tokenizer.tokenizer_trainer`, which is
locked by default.  No BPE vocabulary has been trained in this development phase.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from foundation_model.core.config import sha256_file
from foundation_model.core.errors import TokenizerError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.tokenizer.decoder import bytes_to_token_string, bytes_to_unicode, token_string_to_bytes
from foundation_model.tokenizer.interface import METADATA_FILENAME, AllowSpecial, BaseTokenizer
from foundation_model.tokenizer.normalizer import ensure_encodable
from foundation_model.tokenizer.pretokenizer import DEFAULT_PATTERN, pretokenize
from foundation_model.tokenizer.special_tokens import DEFAULT_MANIFEST, SpecialTokenManifest

if TYPE_CHECKING:  # pragma: no cover
    import tokenizers

HF_TOKENIZER_FILENAME = "tokenizer.json"
Merge = tuple[str, str]


def _require_hf() -> Any:
    try:
        import tokenizers
    except ImportError as exc:  # pragma: no cover - dependency is declared in pyproject
        raise TokenizerError("the 'tokenizers' package (>=0.20,<1.0) is required for BPE tokenizers") from exc
    return tokenizers


# --------------------------------------------------------------------------------------
# Vocabulary construction
# --------------------------------------------------------------------------------------


def build_canonical_vocab(manifest: SpecialTokenManifest, merges: Sequence[Merge]) -> dict[str, int]:
    """Assign IDs in the canonical layout, validating the merge list.

    Every merge must combine tokens that already exist (bytes or earlier merge results),
    must not involve special tokens, and must not produce a special-token string.  Two
    merges may yield the same string (BPE trainers can produce ``ab+c`` and ``a+bc``);
    the string then keeps the ID of its first occurrence.
    """
    vocab: dict[str, int] = {t.content: t.id for t in manifest}
    specials = set(vocab)
    offset = len(manifest)
    for byte, char in bytes_to_unicode().items():
        vocab[char] = offset + byte
    next_id = offset + 256
    for index, merge in enumerate(merges):
        if len(merge) != 2:
            raise TokenizerError(f"merge #{index} must be a pair, got {merge!r}")
        left, right = merge
        for part in (left, right):
            if part in specials:
                raise TokenizerError(f"merge #{index} {merge!r} involves a special token")
            if part not in vocab:
                raise TokenizerError(f"merge #{index} {merge!r} uses {part!r} before it exists")
        merged = left + right
        if merged in specials:
            raise TokenizerError(f"merge #{index} {merge!r} would produce special token {merged!r}")
        if merged not in vocab:
            vocab[merged] = next_id
            next_id += 1
    return vocab


def build_hf_tokenizer(
    vocab: dict[str, int], merges: Sequence[Merge], manifest: SpecialTokenManifest, normalization: str = "none"
) -> tokenizers.Tokenizer:
    """Assemble the HF ``tokenizers`` pipeline used in production."""
    hf = _require_hf()
    from tokenizers import AddedToken, Regex, decoders, models, normalizers, pre_tokenizers

    model = models.BPE(
        vocab=dict(vocab),
        merges=[(left, right) for left, right in merges],
        dropout=None,
        unk_token=None,
        fuse_unk=False,
        byte_fallback=False,
        ignore_merges=False,
    )
    tokenizer = hf.Tokenizer(model)
    if normalization == "NFC":
        tokenizer.normalizer = normalizers.NFC()
    elif normalization == "NFKC":
        tokenizer.normalizer = normalizers.NFKC()
    elif normalization != "none":
        raise TokenizerError(f"unknown normalization {normalization!r}")
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(DEFAULT_PATTERN), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [AddedToken(t.content, special=True, normalized=False, single_word=False, lstrip=False, rstrip=False) for t in manifest]
    )
    # Special-token strings inside input text are encoded as ordinary text; the Python
    # wrapper inserts special IDs only where ``allow_special`` explicitly permits it.
    tokenizer.encode_special_tokens = True
    for token in manifest:
        if tokenizer.token_to_id(token.content) != token.id:
            raise TokenizerError(f"special token {token.content!r} did not receive its reserved ID {token.id}")
    return tokenizer


def parse_merges(raw: Any) -> list[Merge]:
    """Read merges from a ``tokenizer.json`` model section (list-of-pairs or legacy strings)."""
    merges: list[Merge] = []
    for item in raw or []:
        if isinstance(item, str):
            left, sep, right = item.partition(" ")
            if not sep:
                raise TokenizerError(f"malformed merge {item!r}")
            merges.append((left, right))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            merges.append((str(item[0]), str(item[1])))
        else:
            raise TokenizerError(f"malformed merge {item!r}")
    return merges


# --------------------------------------------------------------------------------------
# Pure-Python reference implementation
# --------------------------------------------------------------------------------------


def bpe_merge(symbols: list[str], ranks: dict[Merge, int]) -> list[str]:
    """Apply BPE merges to one pre-token: repeatedly merge the lowest-rank adjacent pair
    (all non-overlapping occurrences, left to right) until no merge applies."""
    symbols = list(symbols)
    while len(symbols) > 1:
        best_rank, best_pair = None, None
        for pair in itertools.pairwise(symbols):
            rank = ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank, best_pair = rank, pair
        if best_pair is None:
            break
        merged: list[str] = []
        i = 0
        while i < len(symbols):
            if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best_pair:
                merged.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        symbols = merged
    return symbols


class ReferenceBPE:
    """Slow, dependency-free BPE encoder used to cross-check the HF pipeline."""

    def __init__(self, vocab: dict[str, int], merges: Sequence[Merge]) -> None:
        self.vocab = dict(vocab)
        self.ranks = {tuple(m): i for i, m in enumerate(merges)}  # type: ignore[misc]
        self._encode_piece = lru_cache(maxsize=65536)(self._encode_piece_uncached)

    def _encode_piece_uncached(self, piece: str) -> tuple[int, ...]:
        symbols = list(bytes_to_token_string(piece.encode("utf-8")))
        return tuple(self.vocab[s] for s in bpe_merge(symbols, self.ranks))  # type: ignore[arg-type]

    def encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in pretokenize(text):
            ids.extend(self._encode_piece(piece))
        return ids


# --------------------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------------------


class BPETokenizer(BaseTokenizer):
    """Byte-level BPE tokenizer (HF ``tokenizers`` backend)."""

    type_name = "bpe"

    def __init__(
        self,
        merges: Sequence[Merge],
        *,
        name: str = "bpe",
        manifest: SpecialTokenManifest | None = None,
        normalization: str = "none",
        add_bos: bool = True,
        add_eos: bool = False,
        trained: bool = False,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name, manifest=manifest, normalization=normalization, add_bos=add_bos, add_eos=add_eos)
        self.merges: list[Merge] = [(str(a), str(b)) for a, b in merges]
        self._vocab = build_canonical_vocab(self.manifest, self.merges)
        self._hf = build_hf_tokenizer(self._vocab, self.merges, self.manifest, normalization)
        self._trained = trained
        self.provenance = dict(provenance or {})
        size = len(self._vocab)
        id_to_string: list[str | None] = [None] * size
        for token, token_id in self._vocab.items():
            id_to_string[token_id] = token
        if any(s is None for s in id_to_string):
            raise TokenizerError("BPE vocabulary IDs are not contiguous")
        self._id_to_string: list[str] = id_to_string  # type: ignore[assignment]
        self._id_to_bytes: list[bytes] = [
            b"" if i < self.num_special_tokens else token_string_to_bytes(s) for i, s in enumerate(self._id_to_string)
        ]

    # ------------------------------------------------------------------ properties
    @property
    def vocab_size(self) -> int:
        return len(self._id_to_string)

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    @property
    def is_trained(self) -> bool | None:
        return self._trained

    @property
    def hf_tokenizer(self) -> tokenizers.Tokenizer:
        return self._hf

    def vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def reference(self) -> ReferenceBPE:
        """Pure-Python encoder with the same vocabulary (for verification)."""
        return ReferenceBPE(self._vocab, self.merges)

    # ------------------------------------------------------------------ encoding
    def _encode_ordinary(self, text: str) -> list[int]:
        return list(self._hf.encode(text, add_special_tokens=False).ids)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
        allow_special: AllowSpecial = False,
        errors: str = "strict",
    ) -> list[list[int]]:
        if self._allowed_special(allow_special):
            return super().encode_batch(texts, add_bos=add_bos, add_eos=add_eos, allow_special=allow_special, errors=errors)
        cleaned = [self.normalizer(ensure_encodable(t, errors)) for t in texts]
        encoded = self._hf.encode_batch(cleaned, add_special_tokens=False) if cleaned else []
        bos = self.add_bos if add_bos is None else add_bos
        eos = self.add_eos if add_eos is None else add_eos
        results = []
        for text, enc in zip(cleaned, encoded, strict=True):
            ids = list(enc.ids) if text else []
            if bos:
                ids.insert(0, self.bos_id)
            if eos:
                ids.append(self.eos_id)
            results.append(ids)
        return results

    # ------------------------------------------------------------------ vocabulary
    def _ordinary_token_bytes(self, token_id: int) -> bytes:
        return self._id_to_bytes[token_id]

    def _ordinary_token_string(self, token_id: int) -> str:
        return self._id_to_string[token_id]

    def _ordinary_string_to_id(self, token: str) -> int | None:
        token_id = self._vocab.get(token)
        if token_id is None or token_id < self.num_special_tokens:
            return None
        return token_id

    def _fingerprint_payload(self) -> dict[str, Any]:
        digest = hashlib.sha256()
        for left, right in self.merges:
            digest.update(left.encode("utf-8") + b"\x00" + right.encode("utf-8") + b"\x01")
        return {"pretokenizer": DEFAULT_PATTERN, "merges_sha256": digest.hexdigest(), "num_merges": len(self.merges)}

    # ------------------------------------------------------------------ persistence
    def metadata(self) -> dict[str, Any]:
        data = super().metadata()
        data["num_merges"] = self.num_merges
        data["pretokenizer_pattern"] = DEFAULT_PATTERN
        data["provenance"] = self.provenance
        return data

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        hf_path = path / HF_TOKENIZER_FILENAME
        self._hf.save(str(hf_path))
        meta = self.metadata()
        meta["tokenizer_json_sha256"] = sha256_file(hf_path)
        meta["saved_at"] = utc_now_iso()
        (path / METADATA_FILENAME).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_directory(cls, directory: str | Path) -> BPETokenizer:
        """Load a saved tokenizer, verifying integrity and the canonical ID layout."""
        path = Path(directory)
        meta_path, hf_path = path / METADATA_FILENAME, path / HF_TOKENIZER_FILENAME
        if not meta_path.is_file() or not hf_path.is_file():
            raise TokenizerError(f"{path} does not contain {METADATA_FILENAME} and {HF_TOKENIZER_FILENAME}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("type") != cls.type_name:
            raise TokenizerError(f"{meta_path} describes a {meta.get('type')!r} tokenizer, not bpe")
        expected_sha = meta.get("tokenizer_json_sha256")
        if expected_sha and sha256_file(hf_path) != expected_sha:
            raise TokenizerError(f"integrity check failed: {hf_path} does not match its recorded SHA-256")
        raw = json.loads(hf_path.read_text(encoding="utf-8"))
        model = raw.get("model") or {}
        if model.get("type") != "BPE":
            raise TokenizerError(f"{hf_path} does not contain a BPE model")
        if meta.get("pretokenizer_pattern", DEFAULT_PATTERN) != DEFAULT_PATTERN:
            raise TokenizerError("tokenizer was built with a different pre-tokenizer pattern")
        manifest = SpecialTokenManifest.from_dict(meta["special_tokens"])
        merges = parse_merges(model.get("merges"))
        tokenizer = cls(
            merges,
            name=meta.get("name", path.name),
            manifest=manifest,
            normalization=meta.get("normalization", "none"),
            add_bos=bool(meta.get("add_bos", True)),
            add_eos=bool(meta.get("add_eos", False)),
            trained=bool(meta.get("trained", False)),
            provenance=meta.get("provenance") or {},
        )
        if dict(model.get("vocab") or {}) != tokenizer._vocab:
            raise TokenizerError(f"{hf_path} vocabulary does not follow the canonical ID layout")
        if meta.get("fingerprint") and meta["fingerprint"] != tokenizer.fingerprint():
            raise TokenizerError(f"{path}: tokenizer fingerprint mismatch")
        return tokenizer

    @classmethod
    def byte_level_equivalent(cls, **kwargs: Any) -> BPETokenizer:
        """A BPE tokenizer with zero merges (identical IDs to :class:`ByteLevelTokenizer`)."""
        kwargs.setdefault("name", "bpe_zero_merges")
        kwargs.setdefault("manifest", DEFAULT_MANIFEST)
        return cls([], **kwargs)

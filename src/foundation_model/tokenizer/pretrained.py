"""Tokenizers published with pretrained models (a Hugging Face ``tokenizer.json``).

The file is read as **data**: the vocabulary, merges, normalizer and pre-tokenizer are
parsed by HF ``tokenizers`` and nothing in it is executed.  Supported: byte-level BPE
vocabularies (GPT-2 / Qwen style), which is what the Qwen2 family uses.

ID layout of such a vocabulary (Qwen2.5 numbers)::

    0      .. 151642   ordinary BPE tokens
    151643 .. 151664   "added" tokens: <|endoftext|>, <|im_start|>, <|im_end|>, ...
    151665 .. 151935   unused rows of the model's (padded) embedding matrix

Special-token injection is impossible by construction: ordinary text is encoded by a
second ``tokenizers`` pipeline built from the same file **without** its added tokens, so
no string a user types can become ``<|im_start|>`` or any other added token.  (HF's own
``encode_special_tokens`` flag is not enough: it neutralizes only the tokens marked
special and still recognizes added tokens such as ``<tool_call>``.)  Added tokens enter a
sequence only by ID, through ``allow_special`` or a chat template.

Generation can never sample the unused rows or the tokens the profile blocks (for Qwen:
``<|im_start|>`` and the vision / bounding-box tokens a text model has no use for).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

from foundation_model.core.errors import TokenizerError
from foundation_model.core.metadata import utc_now_iso
from foundation_model.tokenizer.decoder import token_string_to_bytes
from foundation_model.tokenizer.interface import (
    METADATA_FILENAME,
    METADATA_FORMAT_VERSION,
    AllowSpecial,
    BaseTokenizer,
)
from foundation_model.tokenizer.normalizer import ensure_encodable
from foundation_model.tokenizer.special_tokens import DEFAULT_MANIFEST, SpecialTokenManifest

__all__ = ["PRETRAINED_TOKENIZER_FILE", "AddedToken", "PretrainedBPETokenizer", "TokenizerProfile"]

PRETRAINED_TOKENIZER_FILE = "tokenizer.json"
_NORMALIZERS = {None: "none", "NFC": "NFC", "NFKC": "NFKC"}


@dataclass(frozen=True)
class AddedToken:
    id: int
    content: str
    special: bool


@dataclass(frozen=True)
class TokenizerProfile:
    """How a pretrained vocabulary's added tokens are used (not stored in ``tokenizer.json``)."""

    eos_token: str
    pad_token: str
    bos_token: str | None = None
    chat_format: str = "chatml"
    turn_start: str | None = "<|im_start|>"
    turn_end: str | None = "<|im_end|>"
    blocked_tokens: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"eos_token": self.eos_token, "pad_token": self.pad_token, "bos_token": self.bos_token,
                "chat_format": self.chat_format, "turn_start": self.turn_start, "turn_end": self.turn_end,
                "blocked_tokens": list(self.blocked_tokens)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenizerProfile:
        try:
            return cls(eos_token=str(data["eos_token"]), pad_token=str(data["pad_token"]),
                       bos_token=None if data.get("bos_token") is None else str(data["bos_token"]),
                       chat_format=str(data.get("chat_format", "chatml")),
                       turn_start=data.get("turn_start"), turn_end=data.get("turn_end"),
                       blocked_tokens=tuple(str(t) for t in data.get("blocked_tokens", ())))
        except (KeyError, TypeError) as exc:
            raise TokenizerError(f"invalid tokenizer profile: {exc}") from exc


class _NoManifest:
    """Stands in for the project's special-token manifest, which a pretrained vocabulary lacks.

    Any use is a bug (the project's IDs 0..63 are ordinary tokens here), so it fails loudly.
    """

    def __getattr__(self, name: str) -> Any:
        raise TokenizerError(f"a pretrained tokenizer has no project special-token manifest (used: {name})")

    def __len__(self) -> int:
        raise TokenizerError("a pretrained tokenizer has no project special-token manifest")


def _parse_tokenizer_json(raw: bytes) -> tuple[dict[str, Any], dict[str, int], list[AddedToken], str]:
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TokenizerError(f"tokenizer.json is not UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("model"), dict):
        raise TokenizerError("tokenizer.json has no 'model' object")
    model = data["model"]
    if model.get("type") != "BPE":
        raise TokenizerError(f"only BPE vocabularies are supported, got {model.get('type')!r}")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise TokenizerError("tokenizer.json has an empty or invalid vocabulary")
    ids = sorted(vocab.values())
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids) or ids != list(range(len(ids))):
        raise TokenizerError("vocabulary IDs must be the integers 0..N-1, each used once")

    def has_byte_level(node: Any) -> bool:
        if not isinstance(node, dict):
            return False
        if node.get("type") == "ByteLevel":
            return True
        return any(has_byte_level(child) for child in node.get("pretokenizers", []) or [])

    if not has_byte_level(data.get("pre_tokenizer")) or not has_byte_level(data.get("decoder")):
        raise TokenizerError("only byte-level BPE tokenizers are supported (ByteLevel pre-tokenizer and decoder)")
    normalizer = data.get("normalizer")
    kind = normalizer.get("type") if isinstance(normalizer, dict) else None
    if normalizer is not None and kind not in ("NFC", "NFKC"):
        raise TokenizerError(f"unsupported normalizer {kind!r} (supported: none, NFC, NFKC)")
    form = _NORMALIZERS[kind]

    added: list[AddedToken] = []
    seen_ids: set[int] = set()
    seen_content: set[str] = set()
    for entry in data.get("added_tokens", []) or []:
        if not isinstance(entry, dict):
            raise TokenizerError("added_tokens entries must be objects")
        tid, content, special = entry.get("id"), entry.get("content"), entry.get("special")
        if not isinstance(tid, int) or isinstance(tid, bool) or not isinstance(content, str) or not content:
            raise TokenizerError(f"invalid added token {entry!r}")
        if tid in seen_ids or content in seen_content:
            raise TokenizerError(f"added token {content!r} (id {tid}) collides with another added token")
        # Some vocabularies (e.g. SmolLM2) also list their added tokens in the BPE vocabulary,
        # at the same ID.  That is allowed; any other overlap is not.
        if (tid < len(vocab) or content in vocab) and vocab.get(content) != tid:
            raise TokenizerError(f"added token {content!r} (id {tid}) collides with the vocabulary")
        seen_ids.add(tid)
        seen_content.add(content)
        added.append(AddedToken(tid, content, bool(special)))
    inside = {t.content for t in added if t.content in vocab}
    if inside:
        # Ordinary text is encoded without the added tokens; it must not be able to produce one
        # through the BPE merges either, or user text could forge a control token.
        merges = model.get("merges") or []
        for merge in merges:
            pair = merge.split(" ", 1) if isinstance(merge, str) else merge
            if isinstance(pair, (list, tuple)) and len(pair) == 2 and "".join(map(str, pair)) in inside:
                raise TokenizerError(f"a BPE merge produces the added token {''.join(map(str, pair))!r}")
    return data, vocab, sorted(added, key=lambda t: t.id), form


class PretrainedBPETokenizer(BaseTokenizer):
    """A pretrained byte-level BPE vocabulary behind this project's tokenizer interface."""

    type_name = "pretrained_bpe"

    def __init__(
        self,
        tokenizer_json: bytes,
        profile: TokenizerProfile,
        *,
        name: str,
        padded_vocab_size: int | None = None,
        source: Mapping[str, Any] | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise TokenizerError("pretrained tokenizers need the 'tokenizers' package") from exc
        data, vocab, added, form = _parse_tokenizer_json(tokenizer_json)
        super().__init__(name=name, manifest=DEFAULT_MANIFEST, normalization=form, add_bos=add_bos, add_eos=add_eos)
        self.manifest = cast(SpecialTokenManifest, _NoManifest())
        self._raw = bytes(tokenizer_json)
        self._raw_sha256 = hashlib.sha256(self._raw).hexdigest()
        self.profile = profile
        self.source = dict(source or {})
        self.chat_format = profile.chat_format
        self._vocab = vocab
        self._num_ordinary = len(vocab)
        self._added = {t.id: t for t in added}
        self._added_by_content = {t.content: t for t in added}
        self._num_special = len(added)
        natural = max([self._num_ordinary - 1, *self._added]) + 1
        self._vocab_size = natural if padded_vocab_size is None else int(padded_vocab_size)
        if self._vocab_size < natural:
            raise TokenizerError(f"padded_vocab_size {self._vocab_size} is smaller than the vocabulary ({natural})")
        for role in (profile.eos_token, profile.pad_token, profile.bos_token, profile.turn_start, profile.turn_end,
                     *profile.blocked_tokens):
            if role is not None and role not in self._added_by_content:
                raise TokenizerError(f"profile names {role!r}, which is not an added token of this vocabulary")
        self._full = Tokenizer.from_str(self._raw.decode("utf-8"))
        plain = dict(data)
        plain["added_tokens"] = []
        self._plain = Tokenizer.from_str(json.dumps(plain))  # cannot produce any added token
        self._special_regex_cache2: dict[frozenset[str], re.Pattern[str]] = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_file(cls, path: str | Path, profile: TokenizerProfile, **kwargs: Any) -> PretrainedBPETokenizer:
        return cls(Path(path).read_bytes(), profile, **kwargs)

    @classmethod
    def from_directory(cls, directory: str | Path) -> PretrainedBPETokenizer:
        root = Path(directory)
        try:
            meta = json.loads((root / METADATA_FILENAME).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"cannot read {root / METADATA_FILENAME}: {exc}") from exc
        if meta.get("type") != cls.type_name:
            raise TokenizerError(f"{root} holds a {meta.get('type')!r} tokenizer, not {cls.type_name!r}")
        raw = (root / PRETRAINED_TOKENIZER_FILE).read_bytes()
        expected = meta.get("tokenizer_json_sha256")
        if expected != hashlib.sha256(raw).hexdigest():
            raise TokenizerError(f"{root / PRETRAINED_TOKENIZER_FILE} does not match the SHA-256 recorded in its metadata")
        tokenizer = cls(raw, TokenizerProfile.from_dict(meta.get("profile", {})), name=str(meta.get("name", "pretrained")),
                        padded_vocab_size=meta.get("vocab_size"), source=meta.get("source"),
                        add_bos=bool(meta.get("add_bos", False)), add_eos=bool(meta.get("add_eos", False)))
        if meta.get("fingerprint") and tokenizer.fingerprint() != meta["fingerprint"]:
            raise TokenizerError(f"tokenizer at {root} does not reproduce its recorded fingerprint")
        return tokenizer

    # ------------------------------------------------------------------ sizes and roles
    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def num_ordinary_tokens(self) -> int:
        return self._num_ordinary

    @property
    def is_trained(self) -> bool | None:
        return True

    @property
    def added_tokens(self) -> list[AddedToken]:
        return list(self._added.values())

    def _role_id(self, content: str | None, fallback: str) -> int:
        return self._added_by_content[content or fallback].id

    @property
    def bos_id(self) -> int:
        return self._role_id(self.profile.bos_token, self.profile.eos_token)

    @property
    def eos_id(self) -> int:
        return self._role_id(self.profile.eos_token, self.profile.eos_token)

    @property
    def pad_id(self) -> int:
        return self._role_id(self.profile.pad_token, self.profile.eos_token)

    @property
    def unk_id(self) -> int:
        # Byte-level BPE needs no unknown token; report the pad token for interface completeness.
        return self.pad_id

    def special_id(self, name: str) -> int:
        """ID of an added token by content (``<|im_end|>``), bare name (``im_end``) or role."""
        roles = {"eos": self.eos_id, "pad": self.pad_id, "bos": self.bos_id}
        if name in roles:
            return roles[name]
        for content in (name, f"<|{name}|>"):
            if content in self._added_by_content:
                return self._added_by_content[content].id
        raise TokenizerError(f"tokenizer {self.name!r} has no special token {name!r}")

    def is_special(self, token_id: int) -> bool:
        added = self._added.get(token_id)  # first: some vocabularies keep added tokens inside the vocab
        if added is not None:
            return added.special
        if 0 <= token_id < self._num_ordinary:
            return False
        return 0 <= token_id < self._vocab_size  # unused padded rows

    def special_content(self, token_id: int) -> str:
        added = self._added.get(token_id)
        return added.content if added is not None else ""  # unused padded rows decode to nothing

    def non_generatable_ids(self) -> frozenset[int]:
        blocked = {self._added_by_content[c].id for c in self.profile.blocked_tokens}
        used = set(self._added)
        blocked.update(i for i in range(self._num_ordinary, self._vocab_size) if i not in used)
        return frozenset(blocked)

    def contains_special_text(self, text: str) -> list[str]:
        return [content for content in self._added_by_content if content in text]

    # ------------------------------------------------------------------ encoding
    def _allowed_added(self, allow_special: AllowSpecial) -> frozenset[str]:
        if allow_special is True:
            return frozenset(self._added_by_content)
        if not allow_special:
            return frozenset()
        contents = set()
        for item in cast(Iterable[str], allow_special):
            contents.add(self.id_to_token(self.special_id(item)))
        return frozenset(contents)

    def _split_regex(self, allowed: frozenset[str]) -> re.Pattern[str]:
        pattern = self._special_regex_cache2.get(allowed)
        if pattern is None:
            alternatives = "|".join(re.escape(c) for c in sorted(allowed, key=len, reverse=True))
            pattern = re.compile(f"({alternatives})")
            self._special_regex_cache2[allowed] = pattern
        return pattern

    def _encode_ordinary(self, text: str) -> list[int]:
        return list(self._plain.encode(text, add_special_tokens=False).ids) if text else []

    def encode(
        self,
        text: str,
        *,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
        allow_special: AllowSpecial = False,
        errors: str = "strict",
    ) -> list[int]:
        text = ensure_encodable(text, errors)
        ids: list[int] = []
        if self.add_bos if add_bos is None else add_bos:
            ids.append(self.bos_id)
        allowed = self._allowed_added(allow_special)
        if allowed:
            for index, part in enumerate(self._split_regex(allowed).split(text)):
                if index % 2:
                    ids.append(self._added_by_content[part].id)
                elif part:
                    ids.extend(self._encode_ordinary(part))
        else:
            ids.extend(self._encode_ordinary(text))
        if self.add_eos if add_eos is None else add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool | None = None,
        add_eos: bool | None = None,
        allow_special: AllowSpecial = False,
        errors: str = "strict",
    ) -> list[list[int]]:
        plain_only = not allow_special and not (self.add_bos if add_bos is None else add_bos) \
            and not (self.add_eos if add_eos is None else add_eos)
        if not plain_only:
            return super().encode_batch(texts, add_bos=add_bos, add_eos=add_eos, allow_special=allow_special, errors=errors)
        cleaned = [ensure_encodable(t, errors) for t in texts]
        return [list(e.ids) for e in self._plain.encode_batch(cleaned, add_special_tokens=False)]

    # ------------------------------------------------------------------ decoding
    @cached_property
    def _token_strings(self) -> list[str]:
        strings = [""] * self._num_ordinary
        for token, index in self._vocab.items():
            strings[index] = token
        return strings

    @cached_property
    def _token_bytes(self) -> list[bytes]:
        return [token_string_to_bytes(s) for s in self._token_strings]

    def _ordinary_token_bytes(self, token_id: int) -> bytes:
        if token_id < self._num_ordinary:
            return self._token_bytes[token_id]
        added = self._added.get(token_id)
        return added.content.encode("utf-8") if added is not None else b""

    def _ordinary_token_string(self, token_id: int) -> str:
        if token_id < self._num_ordinary:
            return self._token_strings[token_id]
        added = self._added.get(token_id)
        return added.content if added is not None else ""

    def _ordinary_string_to_id(self, token: str) -> int | None:
        if token in self._vocab:
            return self._vocab[token]
        added = self._added_by_content.get(token)
        return added.id if added is not None and not added.special else None

    def decode(self, ids: Any, *, skip_special: bool = False) -> str:
        values = self.validate_ids(ids)
        parts: list[str] = []
        buffer = bytearray()
        for token_id in values:
            if self.is_special(token_id):
                if buffer:
                    parts.append(buffer.decode("utf-8", errors="replace"))
                    buffer.clear()
                if not skip_special:
                    parts.append(self.special_content(token_id))
            else:
                buffer += self._ordinary_token_bytes(token_id)
        if buffer:
            parts.append(buffer.decode("utf-8", errors="replace"))
        return "".join(parts)

    def id_to_token(self, token_id: int) -> str:
        self.validate_ids([token_id])
        if self.is_special(token_id):
            return self.special_content(token_id)
        return self._ordinary_token_string(token_id)

    def token_to_id(self, token: str) -> int | None:
        added = self._added_by_content.get(token)
        if added is not None:
            return added.id
        return self._vocab.get(token)

    def reference_encode(self, text: str) -> list[int]:
        """Encoding by the unmodified ``tokenizer.json`` pipeline (recognizes added tokens; tests only)."""
        return list(self._full.encode(text, add_special_tokens=False).ids)

    # ------------------------------------------------------------------ identity and persistence
    def _fingerprint_payload(self) -> dict[str, Any]:
        return {"tokenizer_json_sha256": self._raw_sha256, "profile": self.profile.to_dict()}

    def fingerprint(self) -> str:
        payload = {
            "type": self.type_name,
            "vocab_size": self.vocab_size,
            "normalization": self.normalizer.form,
            "added_tokens": [[t.id, t.content, t.special] for t in self._added.values()],
            "impl": self._fingerprint_payload(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def metadata(self) -> dict[str, Any]:
        return {
            "format_version": METADATA_FORMAT_VERSION,
            "type": self.type_name,
            "name": self.name,
            "vocab_size": self.vocab_size,
            "num_ordinary_tokens": self._num_ordinary,
            "normalization": self.normalizer.form,
            "add_bos": self.add_bos,
            "add_eos": self.add_eos,
            "trained": True,
            "fingerprint": self.fingerprint(),
            "tokenizer_json_sha256": self._raw_sha256,
            "profile": self.profile.to_dict(),
            "added_tokens": [{"id": t.id, "content": t.content, "special": t.special} for t in self._added.values()],
            "source": self.source,
        }

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / PRETRAINED_TOKENIZER_FILE).write_bytes(self._raw)  # verbatim, so the recorded hash still holds
        meta = {**self.metadata(), "saved_at": utc_now_iso()}
        (out / METADATA_FILENAME).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

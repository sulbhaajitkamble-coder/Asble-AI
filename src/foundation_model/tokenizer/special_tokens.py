"""Special-token manifest: the single source of truth for reserved token IDs.

IDs ``0 .. 63`` are reserved for special tokens in every tokenizer of this project
(byte-level and BPE alike); ordinary tokens start at ID 64.  The layout is stable: adding
a new special token means renaming a ``<|reserved_special_N|>`` slot, never shifting IDs.

Security properties
-------------------
* By default, text that *looks like* a special token (e.g. the literal string
  ``"<|eos|>"`` inside untrusted user input) is encoded as ordinary text, so untrusted
  content cannot inject control tokens.  Only code that explicitly passes
  ``allow_special`` produces special-token IDs.
* ``generatable=False`` tokens are suppressed during generation: the model can never emit
  a user/system turn header, a tool *result*, or an untrusted-region boundary — only the
  runtime may insert those.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from foundation_model.core.errors import TokenizerError

RESERVED_SPECIAL_TOKENS = 64
SPECIAL_TOKEN_PATTERN = re.compile(r"^<\|/?[a-z][a-z0-9_]*\|>$")
MANIFEST_FORMAT_VERSION = 1


@dataclass(frozen=True)
class SpecialToken:
    """One reserved token."""

    id: int
    name: str
    content: str
    category: str
    generatable: bool
    description: str


# (name, content, category, generatable, description) for IDs 0, 1, 2, ...
_DEFINITIONS: tuple[tuple[str, str, str, bool, str], ...] = (
    ("pad", "<|pad|>", "control", False, "Padding; never attended and never generated."),
    ("bos", "<|bos|>", "control", False, "Beginning of sequence."),
    ("eos", "<|eos|>", "control", True, "End of sequence (document end / generation stop)."),
    ("unk", "<|unk|>", "control", False, "Unknown token; byte-level tokenizers never need it."),
    ("system", "<|system|>", "chat", False, "Starts a system message."),
    ("user", "<|user|>", "chat", False, "Starts a user message."),
    ("assistant", "<|assistant|>", "chat", False, "Starts an assistant message."),
    ("tool", "<|tool|>", "chat", False, "Starts a tool (function) message."),
    ("end_of_message", "<|end_of_message|>", "chat", True, "Ends any message."),
    ("end_of_turn", "<|end_of_turn|>", "chat", True, "Ends the assistant's turn (chat stop token)."),
    ("tool_call", "<|tool_call|>", "tool", True, "Opens a structured tool-call request emitted by the model."),
    ("tool_call_end", "<|/tool_call|>", "tool", True, "Closes a tool-call request."),
    ("tool_result", "<|tool_result|>", "tool", False, "Opens a tool result (inserted by the runtime only)."),
    ("tool_result_end", "<|/tool_result|>", "tool", False, "Closes a tool result."),
    ("reasoning", "<|reasoning|>", "reasoning", True, "Opens a reasoning-channel segment."),
    ("reasoning_end", "<|/reasoning|>", "reasoning", True, "Closes a reasoning-channel segment."),
    ("channel", "<|channel|>", "reasoning", True, "Separates channel metadata (e.g. channel name) from content."),
    ("untrusted", "<|untrusted|>", "boundary", False, "Opens a region of untrusted content (retrieved text, tool output)."),
    ("untrusted_end", "<|/untrusted|>", "boundary", False, "Closes an untrusted region."),
    ("image", "<|image|>", "multimodal", False, "Image placeholder (interface only; text-only model)."),
    ("audio", "<|audio|>", "multimodal", False, "Audio placeholder (interface only; text-only model)."),
    ("video_frame", "<|video_frame|>", "multimodal", False, "Video-frame placeholder (interface only)."),
    ("image_start", "<|image_start|>", "multimodal", False, "Opens an image embedding span (interface only)."),
    ("image_end", "<|image_end|>", "multimodal", False, "Closes an image embedding span (interface only)."),
    ("audio_start", "<|audio_start|>", "multimodal", False, "Opens an audio embedding span (interface only)."),
    ("audio_end", "<|audio_end|>", "multimodal", False, "Closes an audio embedding span (interface only)."),
    ("video_start", "<|video_start|>", "multimodal", False, "Opens a video span (interface only)."),
    ("video_end", "<|video_end|>", "multimodal", False, "Closes a video span (interface only)."),
    ("fim_prefix", "<|fim_prefix|>", "fim", False, "Fill-in-the-middle: prefix marker."),
    ("fim_middle", "<|fim_middle|>", "fim", False, "Fill-in-the-middle: middle marker (generation follows)."),
    ("fim_suffix", "<|fim_suffix|>", "fim", False, "Fill-in-the-middle: suffix marker."),
)


def _default_tokens() -> tuple[SpecialToken, ...]:
    tokens = [
        SpecialToken(id=i, name=name, content=content, category=cat, generatable=gen, description=desc)
        for i, (name, content, cat, gen, desc) in enumerate(_DEFINITIONS)
    ]
    for i in range(len(tokens), RESERVED_SPECIAL_TOKENS):
        tokens.append(
            SpecialToken(
                id=i,
                name=f"reserved_special_{i}",
                content=f"<|reserved_special_{i}|>",
                category="reserved",
                generatable=False,
                description="Reserved for future use.",
            )
        )
    return tuple(tokens)


class SpecialTokenManifest:
    """Validated, immutable collection of special tokens with ID ``0 .. N-1``."""

    def __init__(self, tokens: Iterable[SpecialToken]) -> None:
        self._tokens: tuple[SpecialToken, ...] = tuple(sorted(tokens, key=lambda t: t.id))
        self.validate()
        self._by_name = {t.name: t for t in self._tokens}
        self._by_content = {t.content: t for t in self._tokens}

    # ------------------------------------------------------------------ construction
    @classmethod
    def default(cls) -> SpecialTokenManifest:
        return cls(_default_tokens())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpecialTokenManifest:
        if data.get("format_version") != MANIFEST_FORMAT_VERSION:
            raise TokenizerError(f"unsupported special-token manifest version {data.get('format_version')!r}")
        try:
            tokens = [SpecialToken(**entry) for entry in data["tokens"]]
        except (KeyError, TypeError) as exc:
            raise TokenizerError(f"malformed special-token manifest: {exc}") from exc
        return cls(tokens)

    @classmethod
    def load(cls, path: str | Path) -> SpecialTokenManifest:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"cannot read special-token manifest {path}: {exc}") from exc
        return cls.from_dict(data)

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        if not self._tokens:
            raise TokenizerError("special-token manifest is empty")
        ids = [t.id for t in self._tokens]
        if ids != list(range(len(ids))):
            raise TokenizerError("special-token IDs must be contiguous and start at 0 (no gaps or duplicates)")
        for attr in ("name", "content"):
            values = [getattr(t, attr) for t in self._tokens]
            duplicates = sorted({v for v in values if values.count(v) > 1})
            if duplicates:
                raise TokenizerError(f"duplicate special-token {attr}s: {duplicates}")
        for token in self._tokens:
            if not SPECIAL_TOKEN_PATTERN.match(token.content):
                raise TokenizerError(f"special token {token.content!r} must look like <|name|> or <|/name|>")
        for required in ("pad", "bos", "eos", "unk"):
            if not any(t.name == required for t in self._tokens):
                raise TokenizerError(f"special-token manifest lacks required token {required!r}")

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self._tokens)

    def __iter__(self) -> Iterator[SpecialToken]:
        return iter(self._tokens)

    def __contains__(self, content: object) -> bool:
        return content in self._by_content

    @property
    def tokens(self) -> tuple[SpecialToken, ...]:
        return self._tokens

    def by_name(self, name: str) -> SpecialToken:
        try:
            return self._by_name[name]
        except KeyError:
            raise TokenizerError(f"unknown special token name {name!r}") from None

    def by_content(self, content: str) -> SpecialToken | None:
        return self._by_content.get(content)

    def id(self, name: str) -> int:
        return self.by_name(name).id

    def content(self, name: str) -> str:
        return self.by_name(name).content

    @property
    def pad_id(self) -> int:
        return self.id("pad")

    @property
    def bos_id(self) -> int:
        return self.id("bos")

    @property
    def eos_id(self) -> int:
        return self.id("eos")

    @property
    def unk_id(self) -> int:
        return self.id("unk")

    def contents(self) -> list[str]:
        return [t.content for t in self._tokens]

    def generatable_ids(self) -> frozenset[int]:
        return frozenset(t.id for t in self._tokens if t.generatable)

    def non_generatable_ids(self) -> frozenset[int]:
        return frozenset(t.id for t in self._tokens if not t.generatable)

    def resolve(self, names_or_contents: Iterable[str]) -> frozenset[int]:
        """Map token names (``eos``) or contents (``<|eos|>``) to IDs."""
        result = set()
        for item in names_or_contents:
            token = self._by_content.get(item) or self._by_name.get(item)
            if token is None:
                raise TokenizerError(f"unknown special token {item!r}")
            result.add(token.id)
        return frozenset(result)

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": MANIFEST_FORMAT_VERSION,
            "reserved_ids": len(self._tokens),
            "tokens": [asdict(t) for t in self._tokens],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def fingerprint(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_markdown(self) -> str:
        """A Markdown table of the manifest (used to generate docs/TOKENIZER.md)."""
        lines = ["| ID | Token | Category | Generatable | Description |", "|---:|---|---|:---:|---|"]
        for t in self._tokens:
            if t.category == "reserved":
                continue
            lines.append(f"| {t.id} | `{t.content}` | {t.category} | {'yes' if t.generatable else 'no'} | {t.description} |")
        first_reserved = next((t.id for t in self._tokens if t.category == "reserved"), None)
        if first_reserved is not None:
            lines.append(
                f"| {first_reserved}–{len(self._tokens) - 1} | `<|reserved_special_N|>` | reserved | no | Reserved for future use. |"
            )
        return "\n".join(lines)


DEFAULT_MANIFEST = SpecialTokenManifest.default()

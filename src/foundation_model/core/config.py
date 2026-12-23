"""Typed, validated, YAML-backed configuration.

Design goals
------------
* Every architectural dimension is explicit and configurable (no hidden constants).
* Unknown YAML keys are rejected with "did you mean ...?" hints so a typo can never silently
  fall back to a default value.
* Configs can inherit with ``extends: other.yaml`` and be overridden with ``a.b.c=value``
  strings (e.g. from the command line).
* This module never imports ``torch``: configurations, parameter counts and memory estimates
  can be inspected on machines without PyTorch and *before* any weights are allocated.
"""

from __future__ import annotations

import copy
import difflib
import enum
import hashlib
import json
import math
import os
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from foundation_model.core.errors import ConfigError

T = TypeVar("T")

# --------------------------------------------------------------------------------------
# Generic strict dataclass <-> dict machinery
# --------------------------------------------------------------------------------------

_HINTS_CACHE: dict[type, dict[str, Any]] = {}


def _type_hints(cls: type) -> dict[str, Any]:
    if cls not in _HINTS_CACHE:
        _HINTS_CACHE[cls] = get_type_hints(cls)
    return _HINTS_CACHE[cls]


def _describe(tp: Any) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _join(path: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else key


def _is_union(origin: Any) -> bool:
    return origin is Union or (hasattr(types, "UnionType") and origin is types.UnionType)


def coerce_value(value: Any, tp: Any, path: str) -> Any:
    """Validate ``value`` against annotation ``tp``.

    Coercion is deliberately conservative: ``int`` -> ``float`` and numeric strings -> ``float``
    (PyYAML parses ``1e-5`` as a string), lists -> tuples where a tuple is declared.  Booleans
    are never accepted as integers and integers are never accepted as booleans.
    """
    if tp is Any:
        return value
    origin = get_origin(tp)
    args = get_args(tp)

    if _is_union(origin):
        if value is None:
            if type(None) in args:
                return None
            raise ConfigError(f"{path}: value must not be null")
        errors: list[str] = []
        for candidate in (a for a in args if a is not type(None)):
            try:
                return coerce_value(value, candidate, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"{path}: {value!r} matches none of the allowed types: {'; '.join(errors)}")

    if value is None:
        raise ConfigError(f"{path}: value must not be null (expected {_describe(tp)})")

    if origin is Literal:
        for allowed in args:
            if value == allowed and type(value) is type(allowed):
                return allowed
        raise ConfigError(f"{path}: {value!r} is not one of {list(args)}")

    if isinstance(tp, type) and is_dataclass(tp):
        if isinstance(value, tp):
            return value
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path}: expected a mapping for {tp.__name__}, got {type(value).__name__}")
        return from_dict(tp, value, path)

    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        if isinstance(value, tp):
            return value
        try:
            return tp(value)
        except ValueError as exc:
            raise ConfigError(f"{path}: {value!r} is not one of {[m.value for m in tp]}") from exc

    if origin is list:
        (elem_tp,) = args or (Any,)
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        return [coerce_value(v, elem_tp, _join(path, i)) for i, v in enumerate(value)]

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list/tuple, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(coerce_value(v, args[0], _join(path, i)) for i, v in enumerate(value))
        if args and len(args) != len(value):
            raise ConfigError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(coerce_value(v, a, _join(path, i)) for i, (v, a) in enumerate(zip(value, args, strict=True)))

    if origin is dict:
        key_tp, val_tp = args or (Any, Any)
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return {
            coerce_value(k, key_tp, path): coerce_value(v, val_tp, _join(path, str(k)))
            for k, v in value.items()
        }

    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{path}: expected a boolean (true/false), got {value!r}")
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool):
            raise ConfigError(f"{path}: expected a number, got a boolean")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError as exc:
                raise ConfigError(f"{path}: expected a number, got {value!r}") from exc
        raise ConfigError(f"{path}: expected a number, got {type(value).__name__}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{path}: expected a string, got {type(value).__name__}")
    raise ConfigError(f"{path}: unsupported annotation {_describe(tp)}")


def from_dict(cls: type[T], data: Mapping[str, Any], path: str = "") -> T:
    """Build dataclass ``cls`` from a mapping, rejecting unknown keys."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path or cls.__name__}: expected a mapping, got {type(data).__name__}")
    hints = _type_hints(cls)
    init_fields = [f.name for f in fields(cls) if f.init]  # type: ignore[arg-type]
    unknown = [k for k in data if k not in init_fields]
    if unknown:
        parts = []
        for key in unknown:
            close = difflib.get_close_matches(str(key), init_fields, n=1)
            parts.append(f"'{key}'" + (f" (did you mean '{close[0]}'?)" if close else ""))
        raise ConfigError(
            f"{path or cls.__name__}: unknown key(s) {', '.join(parts)}; allowed keys: {init_fields}"
        )
    kwargs = {name: coerce_value(data[name], hints[name], _join(path, name)) for name in init_fields if name in data}
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ConfigError(f"{path or cls.__name__}: {exc}") from exc


#: Field metadata key: a field marked ``field(default=None, metadata={OMIT_IF_NONE: True})`` is left
#: out of :func:`to_plain` (and so of :func:`stable_hash`) while its value is ``None``.  Optional
#: sections added to an existing config class use it, so configurations written before the
#: section existed keep their hash, and the approval records that name that hash stay valid.
OMIT_IF_NONE = "omit_if_none"


def to_plain(obj: Any) -> Any:
    """Convert dataclasses/enums/tuples into YAML/JSON-friendly builtins."""
    if is_dataclass(obj) and not isinstance(obj, type):
        plain: dict[str, Any] = {}
        for f in fields(obj):
            value = getattr(obj, f.name)
            if value is None and f.metadata.get(OMIT_IF_NONE):
                continue
            plain[f.name] = to_plain(value)
        return plain
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, Mapping):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    return obj


def stable_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON form of ``obj`` (dataclass or plain data)."""
    canonical = json.dumps(to_plain(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# YAML loading with inheritance and overrides
# --------------------------------------------------------------------------------------


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Load a YAML mapping, resolving ``extends:`` chains relative to the file."""
    resolved = Path(path).expanduser().resolve()
    if resolved in _seen:
        raise ConfigError(f"Circular 'extends' chain involving {resolved}")
    if not resolved.is_file():
        raise ConfigError(f"Config file not found: {resolved}")
    try:
        data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {resolved}: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{resolved}: top level must be a mapping")
    parent = data.pop("extends", None)
    if parent is not None:
        if not isinstance(parent, str):
            raise ConfigError(f"{resolved}: 'extends' must be a relative file path string")
        base = load_yaml(resolved.parent / parent, _seen | {resolved})
        data = deep_merge(base, data)
    return data


def apply_overrides(data: dict[str, Any], overrides: Sequence[str] | None) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides; values are parsed as YAML scalars."""
    result = copy.deepcopy(data)
    for item in overrides or ():
        if "=" not in item:
            raise ConfigError(f"Override {item!r} must have the form key.path=value")
        key, raw = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ConfigError(f"Override {item!r} has an empty key")
        try:
            value = yaml.safe_load(raw) if raw.strip() else ""
        except yaml.YAMLError as exc:
            raise ConfigError(f"Override {item!r}: cannot parse value: {exc}") from exc
        cursor = result
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if nxt is None:
                nxt = {}
                cursor[part] = nxt
            if not isinstance(nxt, dict):
                raise ConfigError(f"Override {item!r}: '{part}' is not a mapping")
            cursor = nxt
        cursor[parts[-1]] = value
    return result


def find_config_dir() -> Path:
    """Locate the repository ``configs/`` directory.

    Resolution order: ``$FM_CONFIG_DIR``; the nearest ancestor of the current working
    directory containing ``configs/model``; the source checkout containing this package.
    """
    env_dir = os.environ.get("FM_CONFIG_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if candidate.is_dir():
            return candidate
        raise ConfigError(f"FM_CONFIG_DIR={env_dir!r} is not a directory")
    for start in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            candidate = directory / "configs"
            if (candidate / "model").is_dir():
                return candidate
    raise ConfigError("Could not locate the 'configs/' directory; set FM_CONFIG_DIR")


def resolve_config_path(name_or_path: str | Path, kind: str) -> Path:
    """Resolve a profile name (``debug``) or a path to a YAML file of the given kind."""
    candidate = Path(name_or_path).expanduser()
    if candidate.suffix in {".yaml", ".yml"} or candidate.exists():
        return candidate.resolve()
    profile = find_config_dir() / kind / f"{name_or_path}.yaml"
    if not profile.is_file():
        available = sorted(p.stem for p in (find_config_dir() / kind).glob("*.yaml"))
        raise ConfigError(f"Unknown {kind} profile {name_or_path!r}; available: {available}")
    return profile


# --------------------------------------------------------------------------------------
# Model configuration
# --------------------------------------------------------------------------------------

NormType = Literal["rmsnorm", "layernorm"]
FFNType = Literal["swiglu", "geglu", "reglu", "mlp"]
AttentionBackendName = Literal["auto", "sdpa", "math"]
AttentionKind = Literal["global", "local"]
DTypeName = Literal["float32", "bfloat16", "float16"]

GATED_FFN_TYPES: frozenset[str] = frozenset({"swiglu", "geglu", "reglu"})


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass
class RoPEScalingConfig:
    """Long-context extension of rotary position embeddings.

    ``type`` selects the method:

    * ``none``   – standard RoPE.
    * ``linear`` – position interpolation (positions divided by ``factor``).
    * ``ntk``    – NTK-aware base scaling ``theta' = theta * factor ** (d / (d - 2))``.
    * ``yarn``   – YaRN per-frequency interpolation ramp plus attention temperature.
    * ``llama3`` – wavelength-dependent frequency smoothing (Llama 3.1 style).

    These are *interfaces for long-context extension*: enabling one does not by itself make
    a model good at long contexts — that requires (future) training and evaluation.
    """

    type: Literal["none", "linear", "ntk", "yarn", "llama3"] = "none"
    factor: float = 1.0
    original_max_seq_len: int | None = None
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    attention_factor: float | None = None
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0

    def validate(self, path: str = "rope.scaling") -> None:
        if self.type == "none":
            return
        _check(self.factor >= 1.0, f"{path}.factor must be >= 1.0 for '{self.type}' scaling")
        if self.type in ("yarn", "llama3"):
            _check(
                self.original_max_seq_len is not None and self.original_max_seq_len > 0,
                f"{path}.original_max_seq_len is required for '{self.type}' scaling",
            )
        if self.type == "yarn":
            _check(self.beta_fast > self.beta_slow > 0, f"{path}: require beta_fast > beta_slow > 0")
        if self.type == "llama3":
            _check(
                self.high_freq_factor > self.low_freq_factor > 0,
                f"{path}: require high_freq_factor > low_freq_factor > 0",
            )
        if self.attention_factor is not None:
            _check(self.attention_factor > 0, f"{path}.attention_factor must be > 0")


@dataclass
class RoPEConfig:
    """Rotary position embedding settings."""

    theta: float = 10_000.0
    rotary_fraction: float = 1.0
    interleaved: bool = False
    scaling: RoPEScalingConfig = field(default_factory=RoPEScalingConfig)


@dataclass
class AttentionConfig:
    """Self-attention settings.

    ``num_kv_heads``: ``None`` or equal to ``num_heads`` -> multi-head attention; ``1`` ->
    multi-query attention; any other divisor of ``num_heads`` -> grouped-query attention.

    ``pattern``: ``global`` (full causal), ``local`` (sliding window on every layer) or
    ``alternating`` (layer ``i`` is global when ``(i + 1) % global_every == 0``).
    ``layer_types`` overrides the pattern with an explicit per-layer list.
    """

    num_heads: int = 8
    num_kv_heads: int | None = None
    head_dim: int | None = None
    backend: AttentionBackendName = "auto"
    dropout: float = 0.0
    bias: bool = False
    qk_norm: bool = False
    softcap: float | None = None
    scale: float | None = None
    pattern: Literal["global", "local", "alternating"] = "global"
    sliding_window: int | None = None
    global_every: int = 2
    layer_types: list[AttentionKind] | None = None


@dataclass
class FeedForwardConfig:
    """Position-wise feed-forward settings.

    ``swiglu``/``geglu``/``reglu`` are gated (three projections, two fused); ``mlp`` is the
    conventional two-layer MLP with ``activation``.  When ``intermediate_size`` is omitted it
    is ``multiplier * hidden_size`` rounded up to ``multiple_of`` (default multiplier 8/3 for
    gated FFNs, 4 for ``mlp``).
    """

    type: FFNType = "swiglu"
    intermediate_size: int | None = None
    multiplier: float | None = None
    multiple_of: int = 64
    activation: Literal["gelu", "gelu_tanh", "silu", "relu"] = "gelu"
    bias: bool = False
    dropout: float = 0.0


@dataclass
class MoEConfig:
    """Optional sparse mixture-of-experts feed-forward layers (disabled by default)."""

    enabled: bool = False
    num_experts: int = 8
    top_k: int = 2
    expert_intermediate_size: int | None = None
    num_shared_experts: int = 0
    capacity_factor: float | None = 1.25
    eval_capacity_factor: float | None = None
    min_capacity: int = 4
    scoring: Literal["softmax", "sigmoid"] = "softmax"
    normalize_top_k: bool = True
    router_bias: bool = False
    router_jitter: float = 0.0
    balancing: Literal["aux_loss", "aux_free", "none"] = "aux_loss"
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.001
    aux_free_update_rate: float = 0.001
    layer_interval: int = 1
    first_dense_layers: int = 0


@dataclass
class NormConfig:
    """Normalization settings.  ``placement='sandwich'`` adds post-sublayer norms."""

    type: NormType = "rmsnorm"
    eps: float = 1e-6
    placement: Literal["pre", "sandwich"] = "pre"
    bias: bool = False


@dataclass
class InitConfig:
    """Weight initialization settings.

    ``residual_scaling='depth'`` divides the std of residual output projections by
    ``sqrt(2 * num_layers)`` (GPT-2 / Megatron style) to keep the residual stream's variance
    roughly depth independent at initialization.
    """

    method: Literal["normal", "small_init"] = "normal"
    std: float = 0.02
    embedding_std: float | None = None
    residual_scaling: Literal["none", "depth"] = "depth"
    truncation: float = 3.0


@dataclass
class OutputConfig:
    """Language-model head settings."""

    tie_word_embeddings: bool = True
    logit_scale: float = 1.0
    final_logit_softcap: float | None = None


@dataclass
class ModelConfig:
    """Complete, self-describing architecture specification of the decoder-only Transformer."""

    name: str = "unnamed"
    description: str = ""
    vocab_size: int = 32_000
    hidden_size: int = 512
    num_layers: int = 8
    max_seq_len: int = 2048
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    rope: RoPEConfig = field(default_factory=RoPEConfig)
    ffn: FeedForwardConfig = field(default_factory=FeedForwardConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    norm: NormConfig = field(default_factory=NormConfig)
    init: InitConfig = field(default_factory=InitConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    embedding_multiplier: float = 1.0
    embedding_dropout: float = 0.0
    residual_dropout: float = 0.0
    padding_idx: int | None = None
    dtype: DTypeName = "float32"
    gradient_checkpointing: bool = False
    validate_inputs: bool = True

    # ---------------------------------------------------------------- derived values
    @property
    def num_heads(self) -> int:
        return self.attention.num_heads

    @property
    def num_kv_heads(self) -> int:
        return self.attention.num_kv_heads or self.attention.num_heads

    @property
    def head_dim(self) -> int:
        if self.attention.head_dim is not None:
            return self.attention.head_dim
        return self.hidden_size // self.attention.num_heads

    @property
    def kv_groups(self) -> int:
        """Number of query heads sharing each key/value head."""
        return self.num_heads // self.num_kv_heads

    @property
    def attention_variant(self) -> str:
        if self.num_kv_heads == self.num_heads:
            return "mha"
        if self.num_kv_heads == 1:
            return "mqa"
        return "gqa"

    @property
    def rotary_dim(self) -> int:
        dim = round(self.head_dim * self.rope.rotary_fraction)
        return dim - (dim % 2)

    @property
    def intermediate_size(self) -> int:
        return self._resolve_ffn_size(self.ffn.intermediate_size)

    @property
    def expert_intermediate_size(self) -> int:
        return self._resolve_ffn_size(self.moe.expert_intermediate_size)

    def _resolve_ffn_size(self, explicit: int | None) -> int:
        if explicit is not None:
            return explicit
        multiplier = self.ffn.multiplier
        if multiplier is None:
            multiplier = 8.0 / 3.0 if self.ffn.type in GATED_FFN_TYPES else 4.0
        raw = math.ceil(multiplier * self.hidden_size)
        step = self.ffn.multiple_of
        return step * math.ceil(raw / step)

    def layer_attention_types(self) -> list[str]:
        """Per-layer attention kind (``global`` or ``local``)."""
        if self.attention.layer_types is not None:
            return list(self.attention.layer_types)
        pattern = self.attention.pattern
        if pattern == "global":
            return ["global"] * self.num_layers
        if pattern == "local":
            return ["local"] * self.num_layers
        every = self.attention.global_every
        return ["global" if (i + 1) % every == 0 else "local" for i in range(self.num_layers)]

    def moe_layer_flags(self) -> list[bool]:
        """Per-layer flag: ``True`` when the layer uses a mixture-of-experts FFN."""
        if not self.moe.enabled:
            return [False] * self.num_layers
        first, interval = self.moe.first_dense_layers, self.moe.layer_interval
        return [i >= first and (i - first) % interval == 0 for i in range(self.num_layers)]

    @property
    def uses_moe(self) -> bool:
        return any(self.moe_layer_flags())

    # ---------------------------------------------------------------- validation
    def validate(self) -> ModelConfig:
        """Check internal consistency.  Returns ``self`` for chaining."""
        att, ffn, moe = self.attention, self.ffn, self.moe
        _check(bool(self.name.strip()), "name must be a non-empty string")
        for attr in ("vocab_size", "hidden_size", "num_layers", "max_seq_len"):
            _check(getattr(self, attr) >= 1, f"{attr} must be >= 1")
        _check(att.num_heads >= 1, "attention.num_heads must be >= 1")
        if att.num_kv_heads is not None:
            _check(1 <= att.num_kv_heads <= att.num_heads, "attention.num_kv_heads must be in [1, num_heads]")
            _check(att.num_heads % att.num_kv_heads == 0, "attention.num_heads must be divisible by num_kv_heads")
        if att.head_dim is None:
            _check(
                self.hidden_size % att.num_heads == 0,
                f"hidden_size ({self.hidden_size}) must be divisible by attention.num_heads ({att.num_heads}) "
                "unless attention.head_dim is set explicitly",
            )
        _check(self.head_dim >= 2, "head_dim must be >= 2")
        _check(0.0 < self.rope.rotary_fraction <= 1.0, "rope.rotary_fraction must be in (0, 1]")
        _check(self.rotary_dim >= 2, "rotary dimension (head_dim * rotary_fraction) must be >= 2")
        _check(self.rope.theta > 0, "rope.theta must be > 0")
        self.rope.scaling.validate()
        for name, value in (
            ("attention.dropout", att.dropout),
            ("ffn.dropout", ffn.dropout),
            ("embedding_dropout", self.embedding_dropout),
            ("residual_dropout", self.residual_dropout),
        ):
            _check(0.0 <= value < 1.0, f"{name} must be in [0, 1)")
        if att.softcap is not None:
            _check(att.softcap > 0, "attention.softcap must be > 0")
        if att.scale is not None:
            _check(att.scale > 0, "attention.scale must be > 0")
        _check(att.global_every >= 1, "attention.global_every must be >= 1")
        if att.layer_types is not None:
            _check(
                len(att.layer_types) == self.num_layers,
                f"attention.layer_types has {len(att.layer_types)} entries but num_layers={self.num_layers}",
            )
        kinds = self.layer_attention_types()
        if "local" in kinds:
            _check(
                att.sliding_window is not None and att.sliding_window >= 1,
                "attention.sliding_window (>= 1) is required when any layer uses local attention",
            )
        if att.pattern == "alternating" and att.layer_types is None:
            _check("global" in kinds, "alternating pattern produced no global layers; lower global_every")
        _check(ffn.multiple_of >= 1, "ffn.multiple_of must be >= 1")
        if ffn.multiplier is not None:
            _check(ffn.multiplier > 0, "ffn.multiplier must be > 0")
        _check(self.intermediate_size >= 1, "ffn intermediate size must be >= 1")
        if moe.enabled:
            _check(moe.num_experts >= 1, "moe.num_experts must be >= 1")
            _check(1 <= moe.top_k <= moe.num_experts, "moe.top_k must be in [1, num_experts]")
            _check(moe.layer_interval >= 1, "moe.layer_interval must be >= 1")
            _check(0 <= moe.first_dense_layers < self.num_layers, "moe.first_dense_layers must be < num_layers")
            _check(moe.num_shared_experts >= 0, "moe.num_shared_experts must be >= 0")
            _check(moe.min_capacity >= 1, "moe.min_capacity must be >= 1")
            for name, factor in (("capacity_factor", moe.capacity_factor), ("eval_capacity_factor", moe.eval_capacity_factor)):
                if factor is not None:
                    _check(factor > 0, f"moe.{name} must be > 0")
            _check(0.0 <= moe.router_jitter < 1.0, "moe.router_jitter must be in [0, 1)")
            _check(moe.aux_loss_coef >= 0 and moe.z_loss_coef >= 0, "moe loss coefficients must be >= 0")
            _check(moe.aux_free_update_rate >= 0, "moe.aux_free_update_rate must be >= 0")
            _check(self.expert_intermediate_size >= 1, "moe expert intermediate size must be >= 1")
        _check(self.norm.eps > 0, "norm.eps must be > 0")
        _check(self.init.std > 0, "init.std must be > 0")
        if self.init.embedding_std is not None:
            _check(self.init.embedding_std > 0, "init.embedding_std must be > 0")
        _check(self.init.truncation >= 0, "init.truncation must be >= 0 (0 disables truncation)")
        _check(self.output.logit_scale > 0, "output.logit_scale must be > 0")
        if self.output.final_logit_softcap is not None:
            _check(self.output.final_logit_softcap > 0, "output.final_logit_softcap must be > 0")
        _check(self.embedding_multiplier > 0, "embedding_multiplier must be > 0")
        if self.padding_idx is not None:
            _check(0 <= self.padding_idx < self.vocab_size, "padding_idx must be in [0, vocab_size)")
        return self

    # ---------------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    def sha256(self) -> str:
        return stable_hash(self)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        return from_dict(cls, data).validate()

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: Sequence[str] | None = None) -> ModelConfig:
        data = apply_overrides(load_yaml(path), overrides)
        if "model" in data and isinstance(data["model"], Mapping) and len(data) == 1:
            data = dict(data["model"])
        return cls.from_dict(data)


def load_model_config(name_or_path: str | Path, overrides: Sequence[str] | None = None) -> ModelConfig:
    """Load a model profile by name (``debug``, ``research``, ``scalable``, ...) or path."""
    return ModelConfig.from_yaml(resolve_config_path(name_or_path, "model"), overrides)

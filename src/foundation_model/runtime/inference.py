"""The inference runtime: one loaded model + tokenizer behind a thread-safe facade.

``InferenceRuntime`` is what the CLI and the HTTP API talk to.  It reports, at all times,
whether a model is loaded, whether its weights are trained, and which configuration is
active, and it attaches the untrained-weights warning to every output of a model that has
not been trained.

Backends: :class:`InferenceBackend` is the protocol a generation backend implements.
:class:`LocalTorchBackend` (this project's own engine) is the only implementation; other
engines (e.g. an external high-throughput server) would plug in here — INTERFACE ONLY.
"""

from __future__ import annotations

import contextlib
import copy
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from foundation_model.conversation.chatml import chat_template_for
from foundation_model.conversation.context_manager import ContextManager, FitReport
from foundation_model.conversation.messages import Message
from foundation_model.conversation.templates import ParsedAssistantOutput
from foundation_model.core.errors import CheckpointError, ModelNotLoadedError, ResourceLimitError
from foundation_model.core.identity import served_model_id
from foundation_model.core.metadata import WeightsStatus
from foundation_model.generation.config import GenerationConfig
from foundation_model.generation.streaming import StreamChunk
from foundation_model.tokenizer.interface import BaseTokenizer


@runtime_checkable
class InferenceBackend(Protocol):
    """What the runtime needs from a generation backend."""

    def generate_batch(self, prompts: Sequence[Sequence[int]], config: Any) -> list[Any]: ...

    def stream(self, prompt_ids: Sequence[int], config: Any, **options: Any) -> Iterator[StreamChunk]: ...

    def describe(self) -> dict[str, Any]: ...


class LocalTorchBackend:
    """Runs this project's :class:`~foundation_model.generation.engine.GenerationEngine`."""

    def __init__(self, model: Any, tokenizer: BaseTokenizer, *, cache: str = "dynamic", max_batch_size: int = 16) -> None:
        from foundation_model.generation.engine import EngineOptions, GenerationEngine

        self.model = model
        self.engine = GenerationEngine(model, tokenizer, EngineOptions(cache=cache, max_batch_size=max_batch_size))

    def generate_batch(self, prompts: Sequence[Sequence[int]], config: Any) -> list[Any]:
        return self.engine.generate_batch(prompts, config)

    def stream(self, prompt_ids: Sequence[int], config: Any, **options: Any) -> Iterator[StreamChunk]:
        """``options``: the engine's ``prompt_cache``, ``prefill_chunk`` and ``on_prefill``."""
        return self.engine.stream(prompt_ids, config, **options)

    def describe(self) -> dict[str, Any]:
        info = dict(self.model.describe())
        info["backend"] = "local-torch"
        info["cache"] = self.engine.options.cache
        return info


@dataclass
class ChatResult:
    message: Message
    parsed: ParsedAssistantOutput
    generation: Any  # GenerationResult
    fit: FitReport
    warning: str | None = None


@dataclass
class RuntimeStatus:
    model_loaded: bool
    model_name: str | None = None
    weights_status: str | None = None
    weights_trained: bool = False
    warning: str | None = None
    config_sha256: str | None = None
    checkpoint: str | None = None
    tokenizer: dict[str, Any] | None = None
    model: dict[str, Any] = field(default_factory=dict)
    adapter: dict[str, Any] | None = None  # a LoRA adapter applied on top of the checkpoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_loaded": self.model_loaded,
            "model_name": self.model_name,
            "weights_status": self.weights_status,
            "weights_trained": self.weights_trained,
            "warning": self.warning,
            "config_sha256": self.config_sha256,
            "checkpoint": self.checkpoint,
            "tokenizer": self.tokenizer,
            "model": self.model,
            "adapter": self.adapter,
        }


NOT_LOADED_MESSAGE = "No model is loaded. Start the server with a local checkpoint or an explicit random-weights development model."


class InferenceRuntime:
    """Thread-safe facade over one model, its tokenizer and a backend."""

    def __init__(
        self,
        *,
        tokenizer: BaseTokenizer,
        backend: InferenceBackend | None = None,
        model_name: str | None = None,
        checkpoint: str | None = None,
        weights_status: WeightsStatus = WeightsStatus.UNKNOWN,
        max_seq_len: int | None = None,
        config_sha256: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.backend = backend
        self.model_name = model_name
        self.checkpoint = checkpoint
        self.weights_status = weights_status
        self.max_seq_len = max_seq_len
        self.config_sha256 = config_sha256
        self.adapter: dict[str, Any] | None = None
        self.chat_settings: dict[str, Any] = {}  # recorded by the importer: thinking mode, sampling, ...
        self.quantization: dict[str, Any] | None = None
        self.template = chat_template_for(tokenizer)
        self.lock = threading.Lock()
        self.lock_timeout_seconds = 300.0

    @contextlib.contextmanager
    def _model_lock(self) -> Iterator[None]:
        """Serialize model calls; give up (instead of hanging) if the model stays busy."""
        if not self.lock.acquire(timeout=self.lock_timeout_seconds):
            raise ResourceLimitError("the model is busy; try again later")
        try:
            yield
        finally:
            self.lock.release()

    # ------------------------------------------------------------------ construction
    @classmethod
    def without_model(cls, tokenizer: BaseTokenizer) -> InferenceRuntime:
        """A runtime that can tokenize but refuses generation (no model loaded)."""
        return cls(tokenizer=tokenizer)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str = "cpu", dtype: str | None = None,
                        adapter: str | Path | None = None, merge_adapter: bool = False,
                        allow_large_allocation: bool = False, **backend_kw: Any) -> InferenceRuntime:
        """Load a checkpoint, optionally with a LoRA ``adapter`` trained on that checkpoint, or on
        another precision of the same imported model (an int8 or int4 copy of its bf16 base, say).

        The adapter is applied exactly (unmerged) unless ``merge_adapter`` folds it into the
        weights, which is slightly faster but rounds the result to the weights' precision; it
        cannot be merged into quantized weights.
        """
        from foundation_model.runtime.model_loader import load_checkpoint
        from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

        loaded = load_checkpoint(path, device=device, dtype=dtype, allow_large_allocation=allow_large_allocation)
        tokenizer = loaded.tokenizer or load_tokenizer("byte_level")
        adapter_info: dict[str, Any] | None = None
        if adapter is not None:
            if merge_adapter and isinstance(loaded.metadata.extras, dict) and loaded.metadata.extras.get("quantization"):
                raise CheckpointError("an adapter cannot be merged into quantized weights; apply it unmerged")
            from foundation_model.adapters.lora import apply_adapter, load_adapter

            file = load_adapter(adapter)
            attached = apply_adapter(loaded.model, loaded.metadata, file, merge=merge_adapter)  # checks the base
            adapter_info = {"path": str(file.path), "name": file.config.get("name"), "trained": file.trained,
                            "merged": merge_adapter, "num_parameters": file.config.get("num_parameters"),
                            "lora": file.config.get("lora"), "training": file.config.get("training"),
                            "base_match": attached.base_match}
        runtime = cls._from_model(loaded.model, tokenizer, checkpoint=str(loaded.path), **backend_kw)
        extras = loaded.metadata.extras if isinstance(loaded.metadata.extras, dict) else {}
        chat = extras.get("chat")
        if isinstance(chat, dict):
            try:
                runtime.apply_chat_settings(chat)
            except ValueError as exc:
                raise CheckpointError(f"{path}: unusable chat settings: {exc}") from exc
        if isinstance(extras.get("quantization"), dict):
            runtime.quantization = dict(extras["quantization"])
        if adapter_info is not None:
            runtime.adapter = adapter_info
            runtime.model_name = f"{runtime.model_name}+{adapter_info['name']}"
        return runtime

    @classmethod
    def random_init(
        cls,
        model_config: str = "debug",
        tokenizer: str = "byte_level",
        *,
        seed: int = 0,
        device: str = "cpu",
        allow_large_allocation: bool = False,
        **backend_kw: Any,
    ) -> InferenceRuntime:
        """A **random-weights** model for software development and testing only.

        Every output is labelled ``random_init`` with an explicit warning.
        """
        import torch

        from foundation_model.architecture.model.language_model import FoundationLM
        from foundation_model.core.config import load_model_config
        from foundation_model.tokenizer.tokenizer_registry import load_tokenizer

        config = load_model_config(model_config)
        tok = load_tokenizer(tokenizer)
        with torch.device(device):
            model = FoundationLM(config, seed=seed, allow_large_allocation=allow_large_allocation)
        return cls._from_model(model, tok, checkpoint=None, **backend_kw)

    @classmethod
    def _from_model(cls, model: Any, tokenizer: BaseTokenizer, *, checkpoint: str | None, **backend_kw: Any) -> InferenceRuntime:
        backend = LocalTorchBackend(model, tokenizer, **backend_kw)
        return cls(
            tokenizer=tokenizer,
            backend=backend,
            model_name=served_model_id(model.config.name),  # e.g. asble-small
            checkpoint=checkpoint,
            weights_status=model.weights_status,
            max_seq_len=model.config.max_seq_len,
            config_sha256=model.config.sha256(),
        )

    # ------------------------------------------------------------------ status
    def apply_chat_settings(self, settings: dict[str, Any]) -> None:
        """Use a model's recorded chat settings: its thinking mode and the system prompt its
        publisher's template uses when a conversation has none (ValueError if unusable)."""
        default_system = settings.get("default_system")
        self.template = chat_template_for(self.tokenizer, thinking=str(settings.get("thinking", "none")),
                                          default_system=default_system if isinstance(default_system, str) else None)
        self.chat_settings = dict(settings)

    @property
    def model_loaded(self) -> bool:
        return self.backend is not None

    def status(self) -> RuntimeStatus:
        if self.backend is None:
            return RuntimeStatus(model_loaded=False, tokenizer=self.tokenizer.describe(), warning=NOT_LOADED_MESSAGE)
        return RuntimeStatus(
            model_loaded=True,
            model_name=self.model_name,
            weights_status=self.weights_status.value,
            weights_trained=self.weights_status.is_trained,
            warning=self.weights_status.warning,
            config_sha256=self.config_sha256,
            checkpoint=self.checkpoint,
            tokenizer=self.tokenizer.describe(),
            model=self.backend.describe(),
            adapter=self.adapter,
        )

    def _require_backend(self) -> InferenceBackend:
        if self.backend is None:
            raise ModelNotLoadedError(NOT_LOADED_MESSAGE)
        return self.backend

    # ------------------------------------------------------------------ tokens
    def tokenize(self, text: str, *, add_bos: bool | None = None, add_eos: bool | None = None) -> list[int]:
        return self.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)

    def detokenize(self, ids: Sequence[int], *, skip_special: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special=skip_special)

    # ------------------------------------------------------------------ completions
    def complete(self, prompts: Sequence[str], config: GenerationConfig) -> list[Any]:
        backend = self._require_backend()
        encoded = [self.tokenizer.encode(p) for p in prompts]
        with self._model_lock():
            return backend.generate_batch(encoded, config)

    def stream_completion(self, prompt: str, config: GenerationConfig) -> Iterator[StreamChunk]:
        backend = self._require_backend()
        ids = self.tokenizer.encode(prompt)
        with self._model_lock():
            yield from backend.stream(ids, config)

    def stream_token_ids(self, prompt_ids: Sequence[int], config: GenerationConfig) -> Iterator[StreamChunk]:
        """Stream a completion of an already-tokenized prompt."""
        backend = self._require_backend()
        ids = self.tokenizer.validate_ids(list(prompt_ids))
        with self._model_lock():
            yield from backend.stream(ids, config)

    # ------------------------------------------------------------------ chat
    def _chat_config(self, config: GenerationConfig) -> GenerationConfig:
        stops = sorted(set(config.stop_token_ids) | set(self.template.stop_token_ids))
        # special tokens must stay visible to the parser (tool calls / reasoning markers)
        return config.updated(stop_token_ids=stops, skip_special_tokens=False)

    def _template_for(self, think: bool | None) -> Any:
        """The chat template, with reasoning turned on or off for one request (a copy, so a request that
        runs at the same time is not affected) when ``think`` is given and the model can switch it."""
        if think is None or getattr(self.template, "thinking", "none") != "hybrid":
            return self.template
        template: Any = copy.copy(self.template)  # a hybrid template (chatml) has set_thinking
        template.set_thinking(think)
        return template

    def prepare_chat(self, messages: Sequence[Message], config: GenerationConfig, *,
                     tools: Sequence[Mapping[str, Any]] | None = None,
                     think: bool | None = None) -> tuple[list[int], FitReport, GenerationConfig]:
        """The prompt for ``messages`` fitted to the context window; ``tools`` are described to the model
        (in its own chat format; a format without tools refuses them).  ``think`` turns a hybrid model's
        reasoning on or off for this prompt only."""
        chat_config = self._chat_config(config)
        limit = self.max_seq_len or 2048
        manager = ContextManager(self._template_for(think), limit, tools=tools)
        _kept, rendered, report = manager.fit(messages, reserve_for_generation=min(chat_config.max_new_tokens, limit // 2))
        return rendered.input_ids, report, chat_config

    def chat(self, messages: Sequence[Message], config: GenerationConfig, *, think: bool | None = None) -> ChatResult:
        backend = self._require_backend()
        ids, report, chat_config = self.prepare_chat(messages, config, think=think)
        with self._model_lock():
            result = backend.generate_batch([ids], chat_config)[0]
        parsed = self._template_for(think).parse_assistant_output(result.token_ids)
        message = Message("assistant", parsed.content, tool_calls=parsed.tool_calls)
        return ChatResult(message=message, parsed=parsed, generation=result, fit=report, warning=result.warning)

    def stream_chat(self, messages: Sequence[Message], config: GenerationConfig, *,
                    think: bool | None = None) -> Iterator[StreamChunk]:
        """Stream visible assistant text (special tokens are not displayed)."""
        backend = self._require_backend()
        ids, _report, chat_config = self.prepare_chat(messages, config, think=think)
        chat_config = chat_config.updated(skip_special_tokens=True)
        with self._model_lock():
            yield from backend.stream(ids, chat_config)

    def stream_prepared(self, prompt_ids: Sequence[int], chat_config: GenerationConfig, **options: Any) -> Iterator[StreamChunk]:
        """Stream a reply to a prompt from :meth:`prepare_chat`, with the engine's options
        (``prompt_cache`` to reuse the previous turn, ``prefill_chunk`` / ``on_prefill``)."""
        backend = self._require_backend()
        ids = self.tokenizer.validate_ids(list(prompt_ids))
        with self._model_lock():
            yield from backend.stream(ids, chat_config.updated(skip_special_tokens=True), **options)

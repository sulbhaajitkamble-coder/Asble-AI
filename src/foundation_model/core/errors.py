"""Exception hierarchy shared by every subsystem.

Keeping exceptions in one torch-free module lets the API layer, the CLI and the tests map
failures to precise HTTP codes / exit codes without importing heavy dependencies.
"""

from __future__ import annotations


class FoundationModelError(Exception):
    """Base class for all project-specific errors."""


class ConfigError(FoundationModelError, ValueError):
    """A configuration file or object is malformed or internally inconsistent."""


class ShapeError(FoundationModelError, ValueError):
    """A tensor has an unexpected shape, rank or dtype."""


class ContextLengthError(FoundationModelError, ValueError):
    """A request exceeds the model's maximum supported sequence length."""


class TokenizerError(FoundationModelError):
    """Tokenizer construction, serialization or decoding failure."""


class TokenizerInputError(TokenizerError, ValueError):
    """Input text or token ids cannot be processed (e.g. lone surrogates, invalid ids)."""


class CheckpointError(FoundationModelError):
    """A checkpoint is missing, corrupted, incompatible or not a local path."""


class ModelNotLoadedError(FoundationModelError):
    """An inference request was made while no model is loaded."""


class GenerationError(FoundationModelError):
    """Autoregressive generation failed."""


class GenerationMemoryError(GenerationError, MemoryError):
    """Generation ran out of device memory.  Callers should reduce batch size or length."""


class ResourceLimitError(FoundationModelError):
    """An operation would exceed a configured resource limit (memory, size, budget)."""


class LargeModelRefusedError(ResourceLimitError):
    """A model above the large-model threshold was not loaded, because the caller did not ask for it.

    The command-line tools that can load such a model on purpose take :data:`ALLOW_LARGE_MODEL_OPTION`."""


#: The option with which a command-line tool loads a model above the large-model threshold on purpose.
ALLOW_LARGE_MODEL_OPTION = "--allow-large-model"
ALLOW_LARGE_MODEL_HELP = ("load a model above 2 billion parameters, which is refused unless asked for "
                          "(in bfloat16 it needs about 2 GB of memory per billion parameters)")


def large_model_hint(exc: BaseException) -> str:
    """The error text for a command-line user, naming the option when the large-model guard refused."""
    if isinstance(exc, LargeModelRefusedError):
        return f"{exc} To load it on purpose, run the same command with {ALLOW_LARGE_MODEL_OPTION}."
    return str(exc)


class UnsafeOperationError(FoundationModelError, PermissionError):
    """An operation was refused because it violates a safety rule (e.g. remote download)."""


class ToolError(FoundationModelError):
    """Base class for tool-system failures."""


class ToolNotFoundError(ToolError, KeyError):
    """The requested tool is not registered."""

    def __str__(self) -> str:  # KeyError would wrap the message in quotes
        return str(self.args[0]) if self.args else ""


class ToolPermissionError(ToolError, PermissionError):
    """The tool is not allow-listed, is blocked, or approval was denied."""


class ToolValidationError(ToolError, ValueError):
    """Tool arguments failed JSON-schema validation."""


class ToolTimeoutError(ToolError, TimeoutError):
    """A tool exceeded its execution timeout."""


class ToolCallParseError(ToolError, ValueError):
    """Model output could not be parsed into a structured tool call."""


class DatasetError(FoundationModelError):
    """Dataset manifest or record failure."""


class TrainingLockedError(FoundationModelError, PermissionError):
    """Raised whenever a training-class operation is attempted without full approval.

    The message always begins with the canonical lock banner so that log scrapers and
    humans can recognise it immediately.
    """

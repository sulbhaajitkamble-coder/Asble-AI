"""The model's name: **Asble**.

"Asble" names this project's model family. A served model is identified as
``asble-<profile>`` (for example ``asble-small``), so every size carries the name and the
sizes stay distinguishable in API responses, status output and evaluation reports.

The name implies nothing about capability. Whether a model's weights are trained is recorded
separately, in its ``weights_status``, and a random-weight Asble model is labelled untrained
wherever it is shown.

The code package (``foundation_model``), the ``fm`` command and the profile names
(``debug``, ``small``, ...) are deliberately not renamed: run configurations, approval records
and checkpoints refer to them, and renaming them would invalidate those references.
"""

from __future__ import annotations

__all__ = ["MODEL_FAMILY", "display_name", "matches_served_model", "served_model_id", "system_prompt"]

MODEL_FAMILY = "Asble"
_SLUG = MODEL_FAMILY.lower()


def served_model_id(profile: str) -> str:
    """The API model id for a model profile: ``"small"`` becomes ``"asble-small"``.

    Idempotent: an id that already carries the family name is returned in lower case.
    """
    name = profile.strip()
    if not name:
        raise ValueError("model profile name must not be empty")
    lowered = name.lower()
    if lowered == _SLUG or lowered.startswith(_SLUG + "-"):
        return lowered
    return f"{_SLUG}-{name}"


def display_name(profile: str) -> str:
    """Human-readable name of a profile, e.g. ``"Asble (small)"``."""
    return f"{MODEL_FAMILY} ({profile.strip()})"


def matches_served_model(requested: str, served_id: str) -> bool:
    """Whether an API request names the served model: its exact id, or the family name alone.

    Matching ignores case and surrounding whitespace, so ``"Asble"``, ``"asble"`` and
    ``"asble-small"`` all select a server that serves ``asble-small``; any other name does not.
    """
    wanted = requested.strip().lower()
    return wanted in (served_id.strip().lower(), _SLUG)


def system_prompt(base_model: str | None = None, trained_by: str | None = None) -> str:
    """The default system prompt: the assistant's name and, truthfully, where its weights come from.

    For a model whose weights were imported (for example an open-weight Qwen model), the prompt
    names that model and its publisher, so the assistant does not claim to have been built from
    scratch by this project.
    """
    origin = ""
    if base_model:
        origin = f" Your weights come from the open model {base_model}"
        origin += f", trained by {trained_by}." if trained_by else "."
    return (f"You are {MODEL_FAMILY}, a helpful AI assistant running on your owner's own computer.{origin} "
            "Answer accurately and concisely. If you are not sure about something, say so instead of guessing.")

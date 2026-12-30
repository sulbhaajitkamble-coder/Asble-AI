"""Product profiles: ASBLE AI LIGHT, PRO and MAX, plus profiles the user defines.

A profile names the model to use and how: precision, adapter, context, answer length, reasoning,
the installed models it may fall back to, models for particular tasks, and external models it
may use (only if the owner turned external routing on).  A profile is configuration: naming a
model does not make it installed, trained or capable, and :func:`profile_report` says which.

Model references:

* a catalog name or alias (``qwen2.5-1.5b``, ``medium``): a model run by Asble's engine where the
  profile is used (on the server for remote clients);
* ``path:/abs/dir``: a converted checkpoint directory;
* ``hf:ORG/MODEL`` or ``hf:ORG/MODEL:PROVIDER``: a Hugging Face Inference Providers model (external);
* ``endpoint:NAME`` or ``endpoint:NAME/MODEL``: a dedicated OpenAI-compatible endpoint (external).

The built-in choices fit a 2-core, 8 GiB server without a GPU (docs/VPS_AUDIT.md):

* **light**: Qwen3-0.6B, reasoning off: the fastest answers in the least memory;
* **pro**: Qwen2.5-1.5B-Instruct with the Run 2 LoRA adapter (this project's fine-tune); code
  questions go to Qwen2.5-Coder-1.5B when that is installed;
* **max**: Qwen3-4B-Instruct-2507, the largest model that fits (int8 on 8 GiB); external models
  only if the owner adds them and turns external routing on.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import CatalogModel, find
from foundation_model.app.store import Store
from foundation_model.app.system import Machine, fit, memory_needed
from foundation_model.services.paths import Home, PlatformError, as_dict, read_json, write_json

__all__ = ["BUILTIN", "Profile", "ProfileStore", "describe_ref", "parse_ref", "profile_report"]

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")


@dataclass(frozen=True)
class Profile:
    name: str
    title: str
    description: str
    model: str
    precision: str = "auto"
    adapter: bool = True
    context: int = 8192
    max_new_tokens: int = 1024
    think: bool | None = None
    fallbacks: tuple[str, ...] = ()
    task_models: dict[str, str] = field(default_factory=dict)
    external: tuple[str, ...] = ()
    builtin: bool = False

    @property
    def api_id(self) -> str:
        """The id clients pass as ``model`` to use this profile: ``asble-pro``."""
        return f"asble-{self.name}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fallbacks"], data["external"] = list(self.fallbacks), list(self.external)
        return data


BUILTIN: dict[str, Profile] = {
    "light": Profile(
        name="light", title="ASBLE AI LIGHT", builtin=True, model="qwen3-0.6b", think=False, max_new_tokens=768,
        description="Fast, low-memory, CPU-friendly: short answers from a small model."),
    "pro": Profile(
        name="pro", title="ASBLE AI PRO", builtin=True, model="qwen2.5-1.5b", precision="bf16", adapter=True,
        fallbacks=("qwen3-0.6b",), task_models={"code": "qwen2.5-coder-1.5b"},
        description="Balanced: everyday chat, writing, documents and code, with this project's fine-tune."),
    "max": Profile(
        name="max", title="ASBLE AI MAX", builtin=True, model="qwen3-4b", max_new_tokens=2048,
        fallbacks=("qwen2.5-1.5b",),
        description="The most capable model this server can hold; hosted models only if you add and allow them."),
}


# ---------------------------------------------------------------------------------- references
def parse_ref(ref: str) -> tuple[str, str]:
    """``(kind, value)`` with kind ``catalog``, ``path``, ``hf`` or ``endpoint``."""
    ref = ref.strip()
    for kind in ("path", "hf", "endpoint"):
        if ref.startswith(kind + ":"):
            value = ref[len(kind) + 1:].strip()
            if not value:
                raise PlatformError(f"{ref!r}: nothing after '{kind}:'")
            if kind == "hf" and not re.match(r"^[\w.-]+/[\w.-]+(:[\w.-]+)?$", value):
                raise PlatformError(f"{ref!r}: expected hf:ORG/MODEL or hf:ORG/MODEL:PROVIDER")
            if kind == "path" and not Path(value).is_absolute():
                raise PlatformError(f"{ref!r}: give an absolute directory")
            return kind, value
    if find(ref) is None:
        raise PlatformError(f"{ref!r} is not a catalog model (asble models lists them), path:DIR, hf:ORG/MODEL "
                            "or endpoint:NAME")
    return "catalog", find(ref).name  # type: ignore[union-attr]


def is_external(ref: str) -> bool:
    return ref.startswith(("hf:", "endpoint:"))


def describe_ref(ref: str) -> str:
    kind, value = parse_ref(ref)
    if kind == "catalog":
        entry = find(value)
        return f"{entry.title} ({value})" if entry else value
    if kind == "path":
        return f"checkpoint {value}"
    if kind == "hf":
        return f"{value} through Hugging Face Inference Providers (external)"
    return f"dedicated endpoint {value} (external)"


# ---------------------------------------------------------------------------------- the store
_EDITABLE = {f.name for f in fields(Profile)} - {"name", "builtin"}


def _from_dict(name: str, data: dict[str, Any], base: Profile | None) -> Profile:
    unknown = set(data) - _EDITABLE
    if unknown:
        raise PlatformError(f"profile {name}: unknown settings {', '.join(sorted(unknown))}")
    values: dict[str, Any] = dict(data)
    for key in ("fallbacks", "external"):
        if key in values:
            values[key] = tuple(values[key])
    if base is not None:
        return replace(base, **values)
    required = {"model"} - set(values)
    if required:
        raise PlatformError(f"profile {name}: 'model' is required")
    values.setdefault("title", name.upper())
    values.setdefault("description", "")
    return Profile(name=name, **values)


def validate(profile: Profile) -> Profile:
    parse_ref(profile.model)
    for ref in (*profile.fallbacks, *profile.task_models.values()):
        kind, _ = parse_ref(ref)
        if kind not in ("catalog", "path"):
            raise PlatformError(f"profile {profile.name}: fallbacks and task models must be models on the server, not {ref!r}")
    for ref in profile.external:
        if not is_external(ref):
            raise PlatformError(f"profile {profile.name}: external entries are hf:... or endpoint:..., not {ref!r}")
        parse_ref(ref)
    if profile.precision not in ("auto", "bf16", "int8", "int4"):
        raise PlatformError("precision is auto, bf16, int8 or int4")
    if not 256 <= profile.context <= 262_144:
        raise PlatformError("context must be 256..262144 tokens")
    if not 1 <= profile.max_new_tokens <= 32_768:
        raise PlatformError("max_new_tokens must be 1..32768")
    unknown_tasks = set(profile.task_models) - {"code", "reasoning", "chat"}
    if unknown_tasks:
        raise PlatformError(f"task_models keys are code, reasoning or chat, not {', '.join(sorted(unknown_tasks))}")
    return profile


class ProfileStore:
    """Built-in profiles, the changes made to them, user-defined profiles and the selected one."""

    def __init__(self, home: Home) -> None:
        self.home = home

    def _data(self) -> dict[str, Any]:
        data = read_json(self.home.profiles_path, {})
        if not isinstance(data, dict):
            raise PlatformError(f"{self.home.profiles_path} is not a profile file")
        return data

    def all(self) -> dict[str, Profile]:
        data = self._data()
        overrides = as_dict(data.get("profiles"))
        out: dict[str, Profile] = {}
        for name, base in BUILTIN.items():
            out[name] = _from_dict(name, overrides.get(name) or {}, base)
        for name, values in overrides.items():
            if name not in BUILTIN and isinstance(values, dict):
                out[name] = _from_dict(name, values, None)
        return out

    def get(self, name: str) -> Profile:
        key = name.strip().lower().removeprefix("asble-")
        profiles = self.all()
        if key not in profiles:
            raise PlatformError(f"no profile {name!r}; profiles: {', '.join(profiles)}")
        return profiles[key]

    def selected_name(self) -> str:
        chosen = self._data().get("selected")
        return chosen if isinstance(chosen, str) and chosen in self.all() else "pro"

    def selected(self) -> Profile:
        return self.get(self.selected_name())

    def use(self, name: str) -> Profile:
        profile = self.get(name)
        data = self._data()
        data["selected"] = profile.name
        write_json(self.home.profiles_path, data)
        return profile

    def configure(self, name: str, *, reset: Sequence[str] = (), **changes: Any) -> Profile:
        """Change settings of a profile (built-in or user-defined); ``None`` values are ignored.

        ``reset`` names settings to take back to their defaults: a built-in profile's own value, or
        the general default for a profile you created.
        """
        changes = {k: v for k, v in changes.items() if v is not None}
        unknown = (set(changes) | set(reset)) - _EDITABLE
        if unknown:
            raise PlatformError(f"unknown settings {', '.join(sorted(unknown))}")
        if "model" in reset:
            raise PlatformError("a profile always runs a model; choose another with --model")
        current = self.get(name)
        data = self._data()
        stored = dict((data.get("profiles") or {}).get(current.name) or {})
        for key in reset:
            stored.pop(key, None)
        if reset:
            current = _from_dict(current.name, stored, BUILTIN.get(current.name))
        updated = validate(_from_dict(current.name, changes, current))
        for key in changes:
            value = getattr(updated, key)
            stored[key] = list(value) if isinstance(value, tuple) else value
        data.setdefault("profiles", {})[current.name] = stored
        write_json(self.home.profiles_path, data)
        return updated

    def create(self, name: str, model: str, **settings: Any) -> Profile:
        if not _NAME.match(name):
            raise PlatformError("a profile name is lower-case letters, digits and '-', starting with a letter (at most 32)")
        if name in self.all():
            raise PlatformError(f"profile {name!r} exists; use `asble profile configure {name}`")
        values = {k: v for k, v in settings.items() if v is not None}
        profile = validate(_from_dict(name, {"model": model, **values}, None))
        data = self._data()
        stored = {k: (list(v) if isinstance(v, tuple) else v) for k, v in profile.to_dict().items()
                  if k in _EDITABLE}
        data.setdefault("profiles", {})[name] = stored
        write_json(self.home.profiles_path, data)
        return profile

    def delete(self, name: str) -> None:
        """Delete a user-defined profile, or undo the changes made to a built-in one."""
        profile = self.get(name)
        data = self._data()
        (data.get("profiles") or {}).pop(profile.name, None)
        if data.get("selected") == profile.name and not profile.builtin:
            data.pop("selected", None)
        write_json(self.home.profiles_path, data)


# ---------------------------------------------------------------------------------- reporting
def _entry_for(ref: str) -> CatalogModel | None:
    kind, value = parse_ref(ref)
    return find(value) if kind == "catalog" else None


def profile_report(profile: Profile, store: Store, host: Machine | None, *, location: str) -> dict[str, Any]:
    """What a profile actually runs, from the catalog and the installed copy.

    ``location`` is where its local models run when it is used from here: ``"VPS-hosted"`` or
    ``"server-hosted"`` on the machine that runs the server (as the server labels itself), ``"local"`` otherwise.  Every field is a fact from the catalog or the
    model's own records; nothing is estimated except the memory, which says so.
    """
    kind, value = parse_ref(profile.model)
    report: dict[str, Any] = {"profile": profile.name, "title": profile.title, "api_id": profile.api_id,
                              "description": profile.description, "model_ref": profile.model,
                              "context_limit": profile.context, "max_new_tokens": profile.max_new_tokens,
                              "fallbacks": list(profile.fallbacks), "task_models": dict(profile.task_models),
                              "external": list(profile.external)}
    if kind in ("hf", "endpoint"):
        report.update(actual_model=value, publisher="see the provider's model card", inference="external",
                      weight_origin="hosted by the provider; not on this server",
                      training_status="trained by its publisher; not by Asble", runtime="the provider's",
                      installed=False, billable="yes (assume so unless the provider says otherwise)")
        return report
    entry = _entry_for(profile.model)
    installed = store.get(value) if kind == "catalog" else None
    precision = installed.precision if installed else (profile.precision if profile.precision != "auto" else None)
    if precision is None and entry and host:
        from foundation_model.app.system import choose_precision

        precision = choose_precision(entry, host, profile.context)
    report.update(
        actual_model=entry.title if entry else value, model=value, publisher=entry.publisher if entry else None,
        installed=installed is not None, inference=location, runtime="Asble engine (PyTorch, CPU)",
        parameters=entry.parameters if entry else None, license=entry.license if entry else None,
        precision=precision, quantization=("none (bf16)" if precision == "bf16" else f"{precision} weight-only")
        if precision else "unknown until installed")
    if entry is not None:
        report["weight_origin"] = f"huggingface.co/{entry.repo} at revision {entry.revision[:12]}, verified by SHA-256"
        status = f"trained by {entry.trained_by}; not by Asble"
        if profile.adapter and entry.adapter is not None:
            status += f"; LoRA adapter trained by {entry.adapter.trained_by} ({entry.adapter.report})"
            report["adapter"] = {"title": entry.adapter.title, "trained_by": entry.adapter.trained_by,
                                 "applies_to": "every copy of this model (int8 and int4 copies run it on approximated "
                                               "weights; it was measured on bf16)", "report": entry.adapter.report}
        report["training_status"] = status
        report["context_max"] = entry.context
        if precision in entry.weights_bytes:
            needed = memory_needed(entry, precision, profile.context)
            report["memory_needed_bytes"] = needed
            report["disk_bytes"] = entry.weights_bytes[precision]
            report["fits_memory_now"] = fit(entry, precision, host, profile.context) if host else "unknown"
    if not report["installed"]:
        report["next_step"] = f"asble pull {value}" if kind == "catalog" else "convert the checkpoint first"
    return report

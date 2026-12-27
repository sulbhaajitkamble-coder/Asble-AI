"""The Asble model router: transparent rules that decide where a request runs.

This is a rule-based router, not an AI.  It walks an ordered list of steps (``order`` in
``router.json``) and takes the first candidate that passes every check.  Every decision carries
the reasons for it, including why earlier candidates were passed over:

``selected``   the model the request named (a catalog name, ``path:``, ``hf:`` or ``endpoint:``);
``task``       the profile's model for the kind of question, if its rules match (see
               :func:`classify`): only when the request named no model;
``profile``    the profile's own model;
``fallback``   the other models the profile allows, in order;
``external``   the profile's external models, only if external routing is on.

A model on this server is eligible when it is installed and fits in free memory.  An external
model is eligible only when **all** of these hold: the kill switch is off, external routing is on,
the provider is configured, enabled and allowed, a token is set, the request consented (unless
the owner turned per-request consent off), the price is known (or unknown prices are allowed),
and the estimated cost fits the per-request limit and the month's remaining budget, and the
provider's own monthly budget when it has one (a provider with its own budget and no price is
refused: its cost could not be checked); and the provider is not passed over for having just failed
to answer (:mod:`.provider_health`).  A private
request (``private``, from a conversation marked private) never goes to an external model, whatever
the policy and the consent say: it is answered on this server or not at all.

A model the request named explicitly is never replaced by another one unless the owner set
``fallback_from_selected``.  When the profile's own model is not usable and a fallback is used,
the decision says so (``fallback: true``), and clients show it.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from foundation_model.app.catalog import find
from foundation_model.app.store import InstalledModel, Store, describe_checkpoint
from foundation_model.services.backoff import wait_words
from foundation_model.services.paths import Home, PlatformError, read_json, write_json
from foundation_model.services.profiles import Profile, ProfileStore, parse_ref
from foundation_model.services.provider_health import ProviderHealth
from foundation_model.services.providers import ProviderConfig, ProviderStore, estimate_cost, price_note

__all__ = ["DEFAULT_ORDER", "NOT_STORED_REASON", "PRIVATE_REASON", "RouteDecision", "Router", "RouterPolicy",
           "RouterStore", "classify", "kill_switch_active"]

DEFAULT_ORDER = ("selected", "task", "profile", "fallback", "external")
_STEPS = set(DEFAULT_ORDER)

# why a private request passes over an external model: the client's private flag, or do_not_store
PRIVATE_REASON = "this conversation is private: it is never sent outside this server"
NOT_STORED_REASON = ("this request is not to be stored (do_not_store), and a request sent outside is recorded "
                     "for the budget: it is answered on this server only")

_CODE_RULES = (
    ("a fenced code block", re.compile(r"```")),
    ("a programming keyword", re.compile(
        r"\b(def|class|import|function|const|lambda|struct|#include|SELECT|INSERT INTO|CREATE TABLE|console\.log|"
        r"printf|traceback|stack ?trace|exception|segfault|compiler?|regex|refactor|unit tests?|pytest|debug|"
        r"python|javascript|typescript|rust|golang|java|kotlin|c\+\+|c#|bash|powershell|sql|html|css|dockerfile)\b",
        re.IGNORECASE)),
)
_REASONING_RULES = (
    ("a reasoning keyword", re.compile(
        r"\b(prove|proof|step by step|solve|calculate|how many|probability|equation|derive|puzzle|logic)\b",
        re.IGNORECASE)),
)


def classify(text: str) -> tuple[str, str]:
    """``(task, the rule that matched)``: task ``code``, ``reasoning`` or ``chat``.  Keyword rules
    only; they can be wrong, which is why the decision names the rule."""
    for label, pattern in _CODE_RULES:
        match = pattern.search(text)
        if match:
            return "code", f"{label} ({match.group(0)!r})"
    for label, pattern in _REASONING_RULES:
        match = pattern.search(text)
        if match:
            return "reasoning", f"{label} ({match.group(0)!r})"
    return "chat", "no code or reasoning rule matched"


def kill_switch_active(home: Home) -> bool:
    return home.kill_switch_path.exists() or os.environ.get("ASBLE_EXTERNAL_DISABLED", "") not in ("", "0")


@dataclass
class RouterPolicy:
    external_enabled: bool = False
    confirm_each_request: bool = True
    monthly_budget_usd: float = 0.0
    max_cost_per_request_usd: float = 0.05
    max_tokens_per_request: int = 1024
    allow_unknown_cost: bool = False
    fallback_from_selected: bool = False
    order: list[str] = field(default_factory=lambda: list(DEFAULT_ORDER))
    allowed_providers: list[str] = field(default_factory=list)  # empty: every configured provider

    def validate(self) -> RouterPolicy:
        bad = [s for s in self.order if s not in _STEPS]
        if bad or len(set(self.order)) != len(self.order) or not self.order:
            raise PlatformError(f"order lists each of {', '.join(DEFAULT_ORDER)} at most once")
        if self.monthly_budget_usd < 0 or self.max_cost_per_request_usd < 0:
            raise PlatformError("budgets cannot be negative")
        if not 1 <= self.max_tokens_per_request <= 100_000:
            raise PlatformError("max_tokens_per_request must be 1..100000")
        return self


_POLICY_FIELDS = {f.name for f in fields(RouterPolicy)}


class RouterStore:
    def __init__(self, home: Home) -> None:
        self.home = home

    def policy(self) -> RouterPolicy:
        data = read_json(self.home.router_path, {})
        if not isinstance(data, dict):
            raise PlatformError(f"{self.home.router_path} is not a router policy")
        unknown = set(data) - _POLICY_FIELDS
        if unknown:
            raise PlatformError(f"{self.home.router_path}: unknown settings {', '.join(sorted(unknown))}")
        return RouterPolicy(**data).validate()

    def update(self, **changes: Any) -> RouterPolicy:
        changes = {k: v for k, v in changes.items() if v is not None}
        unknown = set(changes) - _POLICY_FIELDS
        if unknown:
            raise PlatformError(f"unknown settings {', '.join(sorted(unknown))}")
        policy = self.policy()
        for key, value in changes.items():
            setattr(policy, key, value)
        policy.validate()
        write_json(self.home.router_path, asdict(policy))
        return policy

    def set_kill_switch(self, on: bool) -> None:
        path = self.home.kill_switch_path
        if on:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("External routing is switched off. Delete this file or run: asble router on\n",
                            encoding="utf-8")
        elif path.exists():
            path.unlink()


@dataclass
class RouteDecision:
    ok: bool
    profile: str
    reasons: list[str]
    location: str = ""  # "server" (this machine) or "external"
    ref: str = ""
    model: str = ""
    provider: str | None = None
    billable: bool = False
    estimated_cost_usd: float | None = None
    fallback: bool = False
    step: str = ""
    adapter: bool = False
    task: str = "chat"
    error: str | None = None
    status: int = 200
    installed: InstalledModel | None = None
    provider_config: ProviderConfig | None = None

    def public(self, *, here: str = "server") -> dict[str, Any]:
        data = {k: v for k, v in asdict(self).items() if k not in ("installed", "provider_config")}
        data["location"] = here if self.location == "server" else self.location
        return data


@dataclass
class _Candidate:
    step: str
    ref: str
    adapter: bool


def _approx_tokens(messages: Sequence[Any]) -> int:
    chars = 0
    for message in messages:
        content = getattr(message, "content", None) if not isinstance(message, dict) else message.get("content")
        chars += len(content) if isinstance(content, str) else len(str(content or ""))
    return chars // 3 + 16 * len(messages)  # a deliberately high guess: about 3 characters a token


class Router:
    def __init__(self, home: Home, *, memory_check: Callable[[InstalledModel, int], tuple[int, int]] | None = None,
                 spent_usd: Callable[[], float] | None = None, headroom: float = 0.9,
                 health: ProviderHealth | None = None,
                 spent_by_provider: Callable[[str], float] | None = None) -> None:
        self.home = home
        self.store: Store = home.store
        self.profiles = ProfileStore(home)
        self.policies = RouterStore(home)
        self.providers = ProviderStore(home)
        self.memory_check = memory_check
        self.spent_usd = spent_usd or (lambda: 0.0)
        self.spent_by_provider = spent_by_provider or (lambda name: 0.0)  # this month, for a provider's own budget
        self.headroom = headroom
        self.health = health or ProviderHealth()  # the server shares one with its requests

    # ------------------------------------------------------------------ the request's profile and model
    def resolve_requested(self, requested: str | None) -> tuple[Profile, str | None]:
        """``(profile, the model the request selected or None)`` from the request's ``model``."""
        value = (requested or "").strip()
        if not value or value.lower() in ("asble", "default"):
            return self.profiles.selected(), None
        key = value.lower().removeprefix("asble-")
        if key in self.profiles.all():
            return self.profiles.get(key), None
        if value.lower().startswith("asble-"):
            raise PlatformError(f"no profile {value!r}; profiles: "
                                f"{', '.join('asble-' + n for n in self.profiles.all())}")
        parse_ref(value)  # raises with suggestions for unknown names
        return self.profiles.selected(), value

    # ------------------------------------------------------------------ checks
    def _adapter_for(self, installed: InstalledModel) -> bool:
        """True when a LoRA adapter trained on these weights (or another precision of them) is installed."""
        from foundation_model.app.chat import ChatOptions, pick_adapter

        return pick_adapter(self.store, installed, ChatOptions()) is not None

    def _local(self, ref: str, context: int) -> tuple[InstalledModel | None, str]:
        kind, value = parse_ref(ref)
        if kind == "path":
            installed = describe_checkpoint(Path(value))
            if installed is None:
                return None, f"{value} is not a readable checkpoint"
        else:
            installed = self.store.get(value)
            if installed is None:
                return None, f"{value} is not installed on this server (asble pull {value})"
        if self.memory_check is not None:
            needed, available = self.memory_check(installed, context)
            if available > 0 and needed > available * self.headroom:
                return None, (f"{installed.name} needs about {needed / 1024**3:.1f} GiB with a {context}-token context; "
                              f"{available / 1024**3:.1f} GiB is free")
        return installed, f"{installed.name} is installed ({installed.precision}) and fits in memory"

    def _external(self, ref: str, policy: RouterPolicy, *, consent: bool, prompt_tokens: int,
                  max_tokens: int) -> tuple[dict[str, Any] | None, str]:
        kind, value = parse_ref(ref)
        if kill_switch_active(self.home):
            return None, "external routing is switched off by the kill switch (asble router on clears it)"
        if not policy.external_enabled:
            return None, "external routing is off (the default; asble router external on)"
        if kind == "hf":
            name, model = "hf", value
        else:
            name, _, model = value.partition("/")
        try:
            config = self.providers.get(name)
        except PlatformError as exc:
            return None, str(exc)
        model = model or (config.default_model or "")
        if not model:
            return None, f"provider {name} has no model named and no default_model"
        if not config.enabled:
            return None, f"provider {name} is disabled"
        if policy.allowed_providers and name not in policy.allowed_providers:
            return None, f"provider {name} is not in allowed_providers"
        if self.providers.token(config) is None:
            return None, f"no token is set for provider {name} (asble providers token {name})"
        if policy.confirm_each_request and not consent:
            return None, "the request did not allow sending the conversation to an external provider"
        tokens = min(max_tokens, policy.max_tokens_per_request)
        cost = estimate_cost(config, prompt_tokens, tokens)
        if cost is None and not policy.allow_unknown_cost:
            return None, f"the price of provider {name} is not configured (asble providers add {name} --price-in ... " \
                         "--price-out ...), and unknown costs are not allowed"
        if cost is not None:
            if cost > policy.max_cost_per_request_usd:
                return None, f"estimated cost ${cost:.4f} is over the per-request limit ${policy.max_cost_per_request_usd:.4f}"
            spent = self.spent_usd()
            if spent + cost > policy.monthly_budget_usd:
                return None, (f"the monthly budget would be exceeded (spent ${spent:.4f} of "
                              f"${policy.monthly_budget_usd:.2f}; this request: about ${cost:.4f})")
        over = self._over_own_budget(config, cost)
        if over:
            return None, over
        down = self.health.down(name)
        if down is not None:
            last = "the last request" if down.failures == 1 else f"the last {down.failures} requests"
            return None, (f"provider {name} is passed over for {wait_words(down.wait)}: {last} found it down "
                          f"({down.reason})")
        prices = price_note(config)
        return {"provider": name, "model": model, "config": config, "cost": cost,
                "billable": config.billable, "max_tokens": tokens}, \
            (f"{name} is configured and allowed; estimated cost {'unknown' if cost is None else f'${cost:.4f}'}"
             + (f" ({prices})" if prices else ""))

    def _over_own_budget(self, config: ProviderConfig, cost: float | None) -> str | None:
        """Why a request of about ``cost`` dollars does not fit the provider's own monthly budget, or None."""
        if config.monthly_budget_usd is None:
            return None
        try:  # the settings file may have been edited by hand: a limit that is not a number refuses
            budget = float(config.monthly_budget_usd)
        except (TypeError, ValueError):
            budget = math.nan
        if not math.isfinite(budget) or budget < 0:
            return (f"provider {config.name}'s own monthly budget in its settings is not a number of dollars; set it "
                    f"again with: asble providers add {config.name} --monthly-budget USD")
        if cost is None:
            return (f"provider {config.name} has its own monthly budget (${budget:.2f}), but its price is not "
                    "configured, so the cost cannot be checked against it")
        spent = self.spent_by_provider(config.name)
        if spent + cost > budget:
            return (f"provider {config.name}'s own monthly budget would be exceeded (spent ${spent:.4f} of "
                    f"${budget:.2f}; this request: about ${cost:.4f})")
        return None

    def may_send_again(self, decision: RouteDecision) -> str | None:
        """Why an external request the provider refused for a moment may not be sent once more, or None.

        The rules of the first time, read again now: the kill switch, external routing, the provider
        being enabled and allowed, and the month's budget with what has been spent since."""
        if decision.location != "external" or not decision.provider:
            return "it is not an external request"
        if kill_switch_active(self.home):
            return "the kill switch is on"
        policy = self.policies.policy()
        if not policy.external_enabled:
            return "external routing has been turned off"
        if policy.allowed_providers and decision.provider not in policy.allowed_providers:
            return f"provider {decision.provider} is no longer in allowed_providers"
        try:
            config = self.providers.get(decision.provider)
        except PlatformError as exc:
            return str(exc)
        if not config.enabled:
            return f"provider {decision.provider} has been disabled"
        cost = decision.estimated_cost_usd
        if cost is None:
            if config.monthly_budget_usd is not None:
                return self._over_own_budget(config, None)
            return None if policy.allow_unknown_cost or not decision.billable else "unknown costs are not allowed"
        spent = self.spent_usd()
        if spent + cost > policy.monthly_budget_usd:
            return (f"the monthly budget would be exceeded (spent ${spent:.4f} of ${policy.monthly_budget_usd:.2f}; "
                    f"this request: about ${cost:.4f})")
        return self._over_own_budget(config, cost)

    # ------------------------------------------------------------------ deciding
    def decide(self, requested: str | None, messages: Sequence[Any], *, consent_external: bool = False,
               max_tokens: int = 1024, adapter: bool | None = None, context: int | None = None,
               private: bool = False, private_reason: str = PRIVATE_REASON) -> RouteDecision:
        """``private_reason`` says why a private request passes over an external model."""
        try:
            profile, selected = self.resolve_requested(requested)
        except PlatformError as exc:
            return RouteDecision(ok=False, profile="", reasons=[str(exc)], error=str(exc), status=404)
        policy = self.policies.policy()
        context = context or profile.context
        last_user = next((getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
                          for m in reversed(messages)
                          if (getattr(m, "role", None) if not isinstance(m, dict) else m.get("role")) == "user"), "")
        task, rule = classify(str(last_user or ""))
        candidates: list[_Candidate] = []
        for step in policy.order:
            if step == "selected" and selected:
                candidates.append(_Candidate("selected", selected, adapter if adapter is not None else True))
            elif selected and not policy.fallback_from_selected:
                continue
            elif step == "task" and not selected and task in profile.task_models:
                candidates.append(_Candidate("task", profile.task_models[task], profile.adapter))
            elif step == "profile":
                candidates.append(_Candidate("profile", profile.model, profile.adapter if adapter is None else adapter))
            elif step == "fallback":
                candidates += [_Candidate("fallback", ref, profile.adapter) for ref in profile.fallbacks]
            elif step == "external":
                candidates += [_Candidate("external", ref, False) for ref in profile.external]
        if selected:
            named = f"the request named {selected}"
        elif requested:
            named = f"the request named this profile ({profile.api_id})"
        else:
            named = "the request named no model, so the selected profile is used"
        reasons = [f"profile {profile.name} ({profile.title}); {named}"]

        if profile.task_models and not selected:
            reasons.append(f"task rule: {task} ({rule})")
        prompt_tokens = _approx_tokens(messages)
        first = True
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.ref in seen:
                continue
            seen.add(candidate.ref)
            kind, _value = parse_ref(candidate.ref)
            if kind in ("catalog", "path"):
                installed, why = self._local(candidate.ref, context)
                if installed is None:
                    reasons.append(f"{candidate.step}: {why}")
                    first = False
                    continue
                reasons.append(f"{candidate.step}: {why}")
                if not first:
                    reasons.append("this is not the first choice: the ones above could not be used")
                use_adapter = bool(candidate.adapter and self._adapter_for(installed))
                return RouteDecision(ok=True, profile=profile.name, reasons=reasons, location="server",
                                     ref=candidate.ref, model=installed.name, step=candidate.step,
                                     fallback=not first, adapter=use_adapter, task=task, installed=installed)
            if private:
                reasons.append(f"{candidate.step}: {candidate.ref} runs at an external provider, and "
                               f"{private_reason}")
                first = False
                continue
            external, why = self._external(candidate.ref, policy, consent=consent_external,
                                           prompt_tokens=prompt_tokens, max_tokens=max_tokens)
            reasons.append(f"{candidate.step}: {why}")
            if external is None:
                first = False
                continue
            if not first:
                reasons.append("this is not the first choice: the ones above could not be used")
            return RouteDecision(ok=True, profile=profile.name, reasons=reasons, location="external",
                                 ref=candidate.ref, model=external["model"], provider=external["provider"],
                                 billable=bool(external["billable"]), estimated_cost_usd=external["cost"],
                                 fallback=not first, step=candidate.step, task=task,
                                 provider_config=external["config"])
        status = 503
        if selected and not policy.fallback_from_selected:
            reasons.append("the request named this model, so no other model was tried")
            status = 404 if find(selected) is None and not selected.startswith(("path:", "hf:", "endpoint:")) else 503
        message = "no model could take this request: " + "; ".join(reasons[1:] or ["no candidates"])
        return RouteDecision(ok=False, profile=profile.name, reasons=reasons, error=message, status=status, task=task)

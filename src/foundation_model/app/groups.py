"""The ``asble`` command groups, A to T, in one registry.

``asble help`` lists them with their status; ``asble help GROUP`` and ``asble GROUP --help`` show
a group's commands.  Read commands take ``--json``.  An unknown command gets suggestions, and
``asble completion bash|zsh|powershell`` prints a completion script built from this registry.

The groups marked NOT IMPLEMENTED are listed so the map is complete; they have no commands, and
saying so is the point (docs/IMPLEMENTATION_STATUS.md tracks them).
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import getpass
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foundation_model.services.paths import Home, PlatformError, as_dict

__all__ = ["GROUPS", "completion_script", "dispatch", "group_help", "group_names", "overview", "suggest"]

IMPLEMENTED, PARTIAL, INTERFACE, NOT_IMPLEMENTED, EXPERIMENTAL = (
    "IMPLEMENTED", "PARTIALLY IMPLEMENTED", "INTERFACE ONLY", "NOT IMPLEMENTED", "EXPERIMENTAL")


@dataclass
class Group:
    letter: str
    name: str
    title: str
    status: str
    summary: str
    aliases: tuple[str, ...] = ()
    build: Callable[[argparse.ArgumentParser, Group], None] | None = None
    existing: tuple[str, ...] = ()  # top-level commands this group stands for (A and D)
    commands: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------- output helpers
def _json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _size(count: Any) -> str:
    if not isinstance(count, (int, float)) or count < 0:
        return "unknown"
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if count >= scale:
            return f"{count / scale:.1f} {unit}"
    return f"{int(count)} B"


def _num(value: Any, places: int = 4) -> str:
    """A measured number for a table, rounded for reading (``--json`` keeps every digit)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "" if value is None else str(value)
    return str(value) if isinstance(value, int) else f"{value:.{places}f}"


def _table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:

    text = [[str(h) for h in headers]] + [["" if v is None else str(v) for v in row] for row in rows]
    widths = [max(len(r[i]) for r in text) for i in range(len(headers))]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in text]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _home(args: argparse.Namespace) -> Home:
    return Home(args.home) if getattr(args, "home", None) else Home()


def record_change(home: Home, action: str, *, warn: Callable[[str], Any] | None = None, **fields: Any) -> None:
    """Record a change just made with a command in the server's audit log (an ``admin_command`` event) when
    this home runs a server.  ``fields`` are names and counts, never a value that could be a secret.  When
    it cannot be recorded, say so (``warn``, else on stderr): the change itself stands."""
    from foundation_model.services.audit import admin_command

    note = admin_command(home, action, **fields)
    if note is None:
        return
    if warn is not None:
        warn(note)
    else:
        print(f"asble: {note}", file=sys.stderr)


def _soft(stream: Any, args: argparse.Namespace) -> tuple[str, str]:
    """The codes around secondary text on a terminal (the route, the reasoning, a footer): dim, or italic in
    the high-contrast theme, where nothing is dim; none when ``stream`` is not a terminal."""
    if not getattr(stream, "isatty", lambda: False)():
        return "", ""
    from foundation_model.app.render import HIGH_CONTRAST, resolve_theme

    theme, _warnings = resolve_theme(None, _home(args).store.load_settings())
    return ("\033[3m" if theme == HIGH_CONTRAST else "\033[2m"), "\033[0m"


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


def _pairs(values: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise PlatformError(f"{item!r}: write NAME=VALUE")
        out[key.strip()] = _parse_value(value.strip())
    return out


def _read_secret_input(prompt: str, from_stdin: bool) -> str:
    if from_stdin:
        value = sys.stdin.readline().strip()
    else:
        if not sys.stdin.isatty():
            raise PlatformError("no terminal to type the secret in; pipe it with --key-stdin / --stdin")
        value = getpass.getpass(prompt).strip()
    if not value:
        raise PlatformError("nothing was entered")
    return value


def _sub(parser: argparse.ArgumentParser, group: Group) -> Any:
    return parser.add_subparsers(dest="command", metavar="COMMAND", required=True)


def _cmd(sub: Any, group: Group, name: str, help_text: str, func: Callable[[argparse.Namespace], int], *,
         json_output: bool = False, aliases: Sequence[str] = ()) -> argparse.ArgumentParser:
    parser = sub.add_parser(name, help=help_text, description=help_text, aliases=list(aliases))
    parser.set_defaults(func=func)
    parser.add_argument("--home", help="ASBLE_HOME to use (default: $ASBLE_HOME, /opt/asble if writable, else "
                                       "~/.local/share/asble)")
    if json_output:
        parser.add_argument("--json", action="store_true", help="machine-readable output")
    group.commands.append(name)
    return parser


# ======================================================================================== B SERVER
def _server_start(args: argparse.Namespace) -> int:
    from foundation_model.services.serverctl import run_server

    overrides = {k: v for k, v in {"host": args.host, "port": args.port, "threads": args.threads,
                                   "preload": False if args.no_preload else None}.items() if v is not None}
    return run_server(_home(args), overrides=overrides, log_level=args.log_level)


def _server_url(home: Home) -> str:
    from foundation_model.services.api import load_settings

    settings = load_settings(home)
    host = "127.0.0.1" if settings.host in ("0.0.0.0", "::") else settings.host
    host = f"[{host}]" if ":" in host else host
    return f"http://{host}:{settings.port}"


def _server_status(args: argparse.Namespace) -> int:
    from foundation_model.services.api import load_settings
    from foundation_model.services.keys import KeyStore
    from foundation_model.services.profiles import ProfileStore
    from foundation_model.services.router import RouterStore, kill_switch_active
    from foundation_model.services.serverctl import health
    from foundation_model.services.usage import UsageLedger

    home = _home(args)
    settings = load_settings(home)
    url = _server_url(home)
    try:
        running: dict[str, Any] | str = health(url, timeout=3)
    except PlatformError as exc:
        running = f"not answering ({exc})"
    policy = RouterStore(home).policy()
    usage = UsageLedger(home.usage_dir).summary()
    data: dict[str, Any] = {"url": url, "running": running, "home": str(home.root), "bind": f"{settings.host}:{settings.port}",
            "selected_profile": ProfileStore(home).selected_name(),
            "installed_models": [m.name for m in home.store.installed()],
            "active_keys": len(KeyStore(home.keys_path).active()),
            "external_routing": "off (kill switch)" if kill_switch_active(home) else
            ("on" if policy.external_enabled else "off"),
            "usage_this_month": {k: usage.get(k) for k in ("requests", "prompt_tokens", "completion_tokens", "cost_usd")}}
    if args.json:
        _json(data)
        return 0
    state = "running" if isinstance(running, dict) else running
    print(f"Asble server   {url}  ({state})")
    print(f"home           {data['home']}")
    print(f"profile        {data['selected_profile']}")
    print(f"models         {', '.join(data['installed_models']) or 'none installed (asble pull medium)'}")
    print(f"API keys       {data['active_keys']} active")
    print(f"external       {data['external_routing']}")
    u = data["usage_this_month"]
    print(f"this month     {u['requests']} requests, {u['prompt_tokens']} tokens read, {u['completion_tokens']} written"
          f", ${u['cost_usd'] or 0:.4f} external cost")
    return 0


def _server_health(args: argparse.Namespace) -> int:
    from foundation_model.services.serverctl import health, ready

    if args.wait_ready is not None and not 0 <= args.wait_ready <= 86400:
        raise PlatformError("--wait-ready takes a number of seconds from 0 to 86400")
    url = args.url or _server_url(_home(args))
    data = health(url, timeout=args.timeout)
    is_ready = ready(url, timeout=args.timeout)
    if args.wait_ready is not None and is_ready is False:
        deadline = time.monotonic() + args.wait_ready
        while is_ready is False and time.monotonic() < deadline:
            time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
            is_ready = ready(url, timeout=args.timeout)
    data = {**data, "ready": is_ready}
    if args.json:
        _json(data)
    else:
        state = {True: "a model is loaded", False: "no model loaded yet",
                 None: "readiness unknown (the server is older than /ready)"}[is_ready]
        print(f"{url}: {data['status']} (Asble server {data.get('version')}); {state}")
    if args.wait_ready is not None and is_ready is False:
        print(f"no model was loaded within {args.wait_ready:g} s; see `asble server logs`", file=sys.stderr)
        return 1
    return 0


def _server_config(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from foundation_model.services.api import PlatformSettings, load_settings, save_settings

    home = _home(args)
    if args.set or args.unset:
        current = asdict(load_settings(home))
        for name in args.unset or []:
            if name not in current:
                raise PlatformError(f"no setting {name!r}")
            current[name] = getattr(PlatformSettings(), name)
        changes = _pairs(args.set or [])
        current.update(changes)
        save_settings(home, PlatformSettings(**current))
        record_change(home, "server config", settings=sorted({*changes, *(args.unset or [])}))
        print("saved; restart the server to use it (sudo systemctl restart asble-server)")
    data = asdict(load_settings(home))
    if args.json or not (args.set or args.unset):
        _json(data)
    return 0


def _show_new_key(record: Any, token: str, output: str | None, verb: str) -> None:
    ends = f", until {record.expires_at}" if record.expires_at else ""
    if output:
        from foundation_model.services.paths import write_secret

        write_secret(Path(output).expanduser(), token)
        print(f"{verb} key {record.name} ({', '.join(record.scopes)}{ends}); it was written to {output} (mode 600) "
              "and is not shown")
    else:
        print(f"{verb} key {record.name} ({', '.join(record.scopes)}{ends}). Copy it now: it is shown only this once.\n")
        print(f"  {token}\n")
        print("Only its SHA-256 is kept on this server. Lost keys cannot be shown again: revoke and create a new one.")


def _keys_create(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog
    from foundation_model.services.keys import KeyStore, parse_expiry

    home = _home(args)
    keys = KeyStore(home.keys_path, audit=AuditLog(home.audit_dir).event)
    expires_at = parse_expiry(args.expires) if args.expires else None
    record, token = keys.create(args.name, args.scope, note=args.note or "", expires_at=expires_at)
    _show_new_key(record, token, args.output, "created")
    return 0


def _keys_rotate(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog
    from foundation_model.services.keys import KeyStore, parse_expiry

    home = _home(args)
    keys = KeyStore(home.keys_path, audit=AuditLog(home.audit_dir).event)
    new, token, old = keys.rotate(args.name, expires_at=parse_expiry(args.expires) if args.expires else None)
    _show_new_key(new, token, args.output, "new")
    print(f"The old key {old.name} ({old.hint}…, id {old.id}) was revoked: requests with it are refused from now on. "
          "On each client that used it, run asble remote add NAME URL again and paste the new key.")
    return 0


def _keys_list(args: argparse.Namespace) -> int:
    from foundation_model.services.keys import KeyStore, utc_seconds
    from foundation_model.services.usage import UsageLedger

    home = _home(args)
    records = KeyStore(home.keys_path).records()
    used = UsageLedger(home.usage_dir).last_use(records, utc_seconds)
    last = {kid: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when)) for kid, when in used.items()}
    if args.json:
        _json([{**r.public(), "last_used": last.get(r.id)} for r in records])
        return 0
    rows = [[r.name, r.id, ",".join(r.scopes), r.hint + "…", r.created_at, r.expires_at or "-",
             r.state if r.state != "revoked" else f"revoked {r.revoked_at}", last.get(r.id, "no record"), r.note]
            for r in records]
    print(_table(rows, ["name", "id", "scopes", "starts", "created", "ends", "state", "last used", "note"]) if rows
          else "no keys yet: asble server keys create NAME --scope admin")
    return 0


def _keys_revoke(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog
    from foundation_model.services.keys import KeyStore

    home = _home(args)
    record = KeyStore(home.keys_path, audit=AuditLog(home.audit_dir).event).revoke(args.name)
    print(f"revoked {record.name}; requests with it are refused from now on (no restart needed)")
    return 0


def _print_usage(summary: dict[str, Any]) -> None:
    """A month's usage as ``asble server usage`` and ``asble remote usage`` show it: the totals, what was
    spent on external providers against the monthly budget (this month only), then each group."""
    print(f"{summary.get('month')}: {summary.get('requests', 0)} requests, {summary.get('prompt_tokens', 0)} tokens "
          f"read, {summary.get('completion_tokens', 0)} written, ${float(summary.get('cost_usd') or 0):.4f} spent on "
          "external providers")
    if summary.get("estimated_requests"):  # what the router expected before sending, next to what was charged
        print(f"estimated before sending: ${float(summary.get('estimated_cost_usd') or 0):.4f} for the "
              f"{summary['estimated_requests']} external requests that recorded an estimate")
    budget = as_dict(summary.get("external_budget"))
    if budget:
        limit, spent = float(budget.get("monthly_budget_usd") or 0), float(budget.get("spent_usd") or 0)
        print(f"the server's external budget this month: ${spent:.4f} spent of ${limit:.2f}, "
              f"${max(limit - spent, 0.0):.4f} left" if limit > 0 else
              f"the server's external budget this month: none set (${spent:.4f} spent), so no request with a price "
              "is sent to a provider")
    for title, key in (("by provider", "by_provider"), ("by model", "by_model"), ("by key", "by_key"),
                       ("by location", "by_location")):
        groups = as_dict(summary.get(key))
        guessed = any("estimated_cost_usd" in as_dict(v) for v in groups.values())
        rows = [[name, v.get("requests", 0), v.get("prompt_tokens", 0), v.get("completion_tokens", 0),
                 f"${float(v.get('cost_usd') or 0):.4f}",
                 *([f"${float(v['estimated_cost_usd']):.4f}" if "estimated_cost_usd" in v else "-"] if guessed else [])]
                for name, v in groups.items()]
        if rows:
            print(f"\n{title}\n" + _table(rows, ["", "requests", "read", "written", "cost",
                                                   *(["estimated"] if guessed else [])]))


_SPARKS = " ▁▂▃▄▅▆▇█"  # the marks of the usage chart: none, then eight heights
_ASCII_SPARKS = " _-~=+*#@"  # the same where the terminal cannot show them (a day without tokens is ".")


def _sparkline(values: Sequence[int], peak: int) -> str:
    """One mark per value, scaled to ``peak`` (the smallest use still shows); a day without tokens is a dot."""
    marks, dot = _SPARKS, "·"
    try:
        (marks + dot).encode(sys.stdout.encoding or "utf-8")
    except (UnicodeEncodeError, LookupError):
        marks, dot = _ASCII_SPARKS, "."
    top = len(marks) - 1
    return "".join(dot if not value or not peak else marks[max(1, min(top, round(value / peak * top)))]
                   for value in values)


def _print_daily(chart: dict[str, Any]) -> None:
    days, total = list(chart["days"]), list(chart["total_tokens"])
    peak = max(total, default=0)
    print(f"Tokens read and written per day, {days[0]} to {days[-1]} (UTC), one mark per day, oldest first"
          + (f", scaled to the busiest day ({peak:,} tokens on {days[total.index(peak)]})" if peak else "") + ":")
    rows = [[name, chart["requests_by_key"].get(name, 0), f"{sum(values):,}", _sparkline(values, peak)]
            for name, values in chart["tokens_by_key"].items()]
    if len(rows) != 1:
        rows.append(["all keys", sum(chart["requests_by_key"].values()), f"{sum(total):,}", _sparkline(total, peak)])
    print(_table(rows, ["key", "requests", "tokens", "per day"]))
    print("A dot is a day without tokens. Every key's marks share one scale, so they can be compared.")


def _server_usage(args: argparse.Namespace) -> int:
    from foundation_model.services.router import RouterStore
    from foundation_model.services.usage import MAX_CHART_DAYS, UsageLedger, month_of

    home = _home(args)
    ledger = UsageLedger(home.usage_dir)
    if args.days is not None:
        if args.month:
            raise PlatformError("--days counts back from today and --month names a month: use one at a time")
        if not 1 <= args.days <= MAX_CHART_DAYS:
            raise PlatformError(f"--days is 1 to {MAX_CHART_DAYS}")
        chart = ledger.daily(args.days)
        if args.json:
            _json(chart)
        else:
            _print_daily(chart)
        return 0
    summary = ledger.summary(args.month)
    if summary["month"] == month_of():  # the budget is for this month; an earlier one is shown without it
        try:
            limit: Any = RouterStore(home).policy().monthly_budget_usd
        except PlatformError as exc:
            limit = None
            print(f"(the spending policy could not be read, so the budget is not shown: {exc})", file=sys.stderr)
        if limit is not None:
            summary["external_budget"] = {"monthly_budget_usd": limit, "spent_usd": round(ledger.spent_usd(), 6)}
    if args.json:
        _json(summary)
        return 0
    _print_usage(summary)
    return 0


def _print_events(events: list[dict[str, Any]], args: argparse.Namespace) -> int:
    if args.json:
        _json(events)
        return 0
    if not events and (args.kind or args.since or args.key):
        print("no event matches")
    for event in events:
        rest = " ".join(f"{k}={v}" for k, v in event.items() if k not in ("ts", "event"))
        print(f"{event.get('ts')}  {event.get('event'):<20} {rest}")
    return 0


def _server_logs(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog, parse_since

    since = parse_since(args.since) if args.since else None
    events = AuditLog(_home(args).audit_dir).search(kinds=args.kind, since=since, key_name=args.key, limit=args.lines)
    return _print_events(events, args)


def _chain_text(check: Any, where: str, *, exported: bool) -> str:
    """What ``asble server logs verify`` found, in sentences."""
    if not check.events:
        return f"There is no audit event in {where} to check."
    lines: list[str] = []
    place = ", ".join(check.files) + ("" if exported else f" ({where})")
    span = f", {check.first_ts} to {check.last_ts}" if check.first_ts and check.last_ts else ""
    missing = check.noted is not None and not check.noted["found"]
    if check.breaks:
        count = sum(1 for b in check.breaks if b["line"] is not None)
        lines.append(f"The chain is BROKEN in {count}{'+' if len(check.breaks) > count else ''} place"
                     f"{'s' if count != 1 else ''}: lines of {where} were changed, removed or added.")
        for item in check.breaks:
            if item["line"] is None:
                lines.append(f"  ... {item['reason']}")
            else:
                what = ", ".join(str(item[k]) for k in ("ts", "event") if item.get(k) is not None)
                lines.append(f"  {item['file']} line {item['line']}{f' ({what})' if what else ''}: {item['reason']}")
    elif missing:
        lines.append(f"The {check.events} lines here follow one another{span}, in {place}, but the line you noted is "
                     "NOT among them (see below).")
    else:
        lines.append(f"The chain is intact: {check.events} lines{span}, in {place}.")
    if check.start == "log_start":
        lines.append("The oldest line is the log's first.")
    elif check.start == "after_missing" and exported:
        lines.append("The first line follows the line before the period, which is not in this file: its hash is the "
                     "\"follows\" value the export printed, the newest line's hash of the export before it.")
    elif check.start == "after_missing":
        lines.append("The oldest line follows one that is no longer here: rotation keeps five older files and "
                     "retention (audit_retention_days) removes old events, so once either has run this is expected. "
                     "Lines before it cannot be checked.")
    if check.unchained:
        lines.append(f"The first {check.unchained} lines were written before the chain began (by an earlier version): "
                     "they cannot be checked, except the last of them, which the chain covers.")
    shown = [d for d in check.damaged if d.get("line") is not None]
    if shown:
        total = len(shown) + sum(d.get("more", 0) for d in check.damaged)
        places = ", ".join(f"{d['file']} line {d['line']}" for d in shown[:5])
        lines.append(f"{total} line{'s are' if total != 1 else ' is'} not a complete event (cut short by a crash, or "
                     f"damaged): {places}{' ...' if total > 5 else ''}.")
    if check.noted is not None:
        if check.noted["found"] and check.ok:
            lines.append(f"The line you noted is still there ({check.noted['file']} line {check.noted['line']}), so "
                         "every line up to it is as it was when you noted its hash.")
        elif check.noted["found"]:
            lines.append(f"The line you noted is still there ({check.noted['file']} line {check.noted['line']}).")
        else:
            lines.append(f"The line you noted ({check.noted['hash']}) is NOT here: the lines up to it were changed, "
                         "or the log was cut short, or rotation or retention has removed it since"
                         f"{f' (the oldest line here is from {check.first_ts})' if check.first_ts else ''}.")
    if check.head:
        lines.append(f"Newest line's hash: {check.head}")
        if check.ok and not exported:
            lines.append("Keep it somewhere else (a password manager, a note off the server). Later, "
                         f"asble server logs verify --head {check.head} shows whether any line up to this one was "
                         "changed or removed; the chain alone cannot see a log rewritten whole or cut short.")
    return "\n".join(lines)


def _server_logs_verify(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog, check_chain

    if args.file:
        path = Path(args.file).expanduser()
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise PlatformError(f"cannot read {path}: {exc}") from exc
        check, where = check_chain([(path.name, data)], head=args.head), str(path)
    else:
        log = AuditLog(_home(args).audit_dir)
        check, where = log.verify(head=args.head), str(log.directory)
    if args.json:
        _json({"where": where, **check.to_dict()})
    else:
        print(_chain_text(check, where, exported=bool(args.file)))
    return 0 if check.ok else 1


def _server_logs_export(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog, parse_since, parse_until

    since = parse_since(args.since) if args.since else None
    until = parse_until(args.until) if args.until else None
    if since is not None and until is not None and until < since:
        raise PlatformError("--until is before --since")
    home = _home(args)
    result = AuditLog(home.audit_dir).export(Path(args.file).expanduser(), since=since, until=until)
    record_change(home, "server logs export", events=result["events"])
    if args.json:
        _json(result)
        return 0
    print(f"wrote {result['events']} events, {result['first_ts']} to {result['last_ts']}, to {result['path']} "
          "(readable by you only)")
    print("It holds what the log holds: event kinds, times, key names and ids, client addresses, paths and model "
          "names; never a key, a prompt or an answer.")
    print(f"Check it with: asble server logs verify {result['path']}")
    if result["follows"]:
        print(f"Its first line follows the line with the hash {result['follows']} (the newest line of the period "
              "before).")
    print(f"Its newest line's hash: {result['head']}")
    return 0


def _add_event_filters(command: argparse.ArgumentParser) -> None:
    command.add_argument("--kind", action="append", metavar="EVENT",
                         help="only this kind of event, such as auth_failed (repeat for more)")
    command.add_argument("--since", metavar="WHEN", help="only events from then on: 30m, 12h, 1d or 2w back, or a UTC "
                         "date (2026-12-24) or time (2026-12-24T18:00:00Z)")
    command.add_argument("--key", metavar="NAME", help="only events naming this API key")


def _server_unit(args: argparse.Namespace) -> int:
    from foundation_model.services.serverctl import systemd_unit

    print(systemd_unit(launcher=args.launcher, home=_home(args).root, user=args.user, memory_max=args.memory_max), end="")
    return 0


def build_server(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    start = _cmd(sub, group, "start", "Run the server in the foreground (systemd runs exactly this).", _server_start)
    start.add_argument("--host", help="address to listen on (default 127.0.0.1; others need allow_public_bind)")
    start.add_argument("--port", type=int)
    start.add_argument("--threads", type=int, help="CPU threads for the model (default: all)")
    start.add_argument("--no-preload", action="store_true", help="load the model at the first request, not at start")
    start.add_argument("--log-level", default="warning", choices=["critical", "error", "warning", "info", "debug"])
    _cmd(sub, group, "status", "Is the server running, and what it has: models, keys, routing, usage.",
         _server_status, json_output=True)
    health = _cmd(sub, group, "health", "Ask a server's /health (default: this machine's).", _server_health,
                  json_output=True)
    health.add_argument("--url")
    health.add_argument("--timeout", type=float, default=5.0)
    health.add_argument("--wait-ready", type=float, metavar="SECONDS",
                        help="wait up to SECONDS for a model to be loaded (/ready); exit 1 if none is")
    config = _cmd(sub, group, "config", "Show or change server settings (server/server.json).", _server_config,
                  json_output=True)
    config.add_argument("--set", action="append", metavar="NAME=VALUE", help="e.g. port=8010, requests_per_minute=60")
    config.add_argument("--unset", action="append", metavar="NAME", help="back to the default")
    keys = _cmd(sub, group, "keys", "API keys: create, list, rotate, revoke.", lambda a: 0)
    key_sub = keys.add_subparsers(dest="keys_command", metavar="create|list|rotate|revoke", required=True)
    expires_help = ("end date, after which the key is refused: 12h, 30d or 2w from now, a UTC date (2027-01-31) or "
                    "time (2027-01-31T18:00:00Z)")
    create = key_sub.add_parser("create", help="create a key (shown once)")
    create.add_argument("name")
    create.add_argument("--scope", action="append", choices=["chat", "admin", "metrics"],
                        help="chat (default): use models; admin: also load models, change profiles, read audit log; "
                             "metrics: only read the server's metrics (for Prometheus)")
    create.add_argument("--note")
    create.add_argument("--expires", metavar="WHEN", help=expires_help)
    create.add_argument("--output", help="write the key to this file (mode 600) instead of showing it")
    create.add_argument("--home")
    create.set_defaults(func=lambda a: _keys_create(_default_scope(a)))
    listing = key_sub.add_parser("list", help="list keys with their state and last use (never the keys themselves)")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--home")
    listing.set_defaults(func=_keys_list)
    rotate = key_sub.add_parser("rotate", help="replace a key and revoke the old one in one step (the new key is "
                                "shown once)")
    rotate.add_argument("name")
    rotate.add_argument("--expires", metavar="WHEN", help=expires_help + "; default: the old key's end date, if any")
    rotate.add_argument("--output", help="write the new key to this file (mode 600) instead of showing it")
    rotate.add_argument("--home")
    rotate.set_defaults(func=_keys_rotate)
    revoke = key_sub.add_parser("revoke", help="revoke a key by name or id")
    revoke.add_argument("name")
    revoke.add_argument("--home")
    revoke.set_defaults(func=_keys_revoke)
    usage = _cmd(sub, group, "usage", "Requests, tokens and spending this month, by provider, model, key and "
                 "location.", _server_usage, json_output=True)
    usage.add_argument("--month", help="YYYY-MM (default: this month)")
    usage.add_argument("--days", type=int, help="a chart of the tokens each key used per day, the last N days "
                                                "(30 for a month)")
    logs = _cmd(sub, group, "logs", "The audit log: keys refused, models loaded, settings changed (verify: check "
                "that no line was changed; export: a period to a file).", _server_logs, json_output=True)
    logs.add_argument("-n", "--lines", type=int, default=40, help="at most this many events, the newest (default 40)")
    _add_event_filters(logs)
    log_sub = logs.add_subparsers(dest="logs_command", metavar="verify|export")
    verify = log_sub.add_parser("verify", help="check that no line was changed, removed or added: each line carries "
                                "the hash of the line before it", description="Check the audit log's chain: each line "
                                "carries the SHA-256 of the line before it, so a line changed, removed or added breaks "
                                "it at the next line. Exit 1 when it is broken.")
    verify.add_argument("file", nargs="?", help="a file written by asble server logs export, instead of the log")
    verify.add_argument("--head", metavar="HASH", help="also check that the line with this hash (a newest line's hash "
                        "that verify printed before) is still there: then no line up to it was changed")
    # SUPPRESS: an option given before the command word (asble server logs --home H verify) is kept
    verify.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="machine-readable output")
    verify.add_argument("--home", default=argparse.SUPPRESS, help="ASBLE_HOME to use")
    verify.set_defaults(func=_server_logs_verify)
    export = log_sub.add_parser("export", help="write the events of a period to a file (mode 600), line for line, "
                                "for an auditor", description="Write the audit events of a period to FILE, which must "
                                "not exist, line for line as in the log, so that asble server logs verify FILE can "
                                "check them. It holds no key, prompt or answer.")
    export.add_argument("file", help="the file to write (never replaced)")
    export.add_argument("--since", metavar="WHEN", default=argparse.SUPPRESS, help="from then on (default: the oldest event): 30m, 12h, 1d or 2w "
                        "back, a UTC date (2026-12-01) or time (2026-12-01T00:00:00Z)")
    export.add_argument("--until", metavar="WHEN", help="up to then, included (default: the newest event); a date "
                        "includes that whole day")
    export.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="machine-readable output")
    export.add_argument("--home", default=argparse.SUPPRESS, help="ASBLE_HOME to use")
    export.set_defaults(func=_server_logs_export)
    unit = _cmd(sub, group, "unit", "Print the systemd unit (the VPS installer writes it).", _server_unit)
    unit.add_argument("--launcher", default="/usr/local/bin/asble")
    unit.add_argument("--user", default="asble")
    unit.add_argument("--memory-max", default="6G")


def _default_scope(args: argparse.Namespace) -> argparse.Namespace:
    args.scope = args.scope or ["chat"]
    return args


# ======================================================================================== F PROFILES
def _profile_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", help="catalog name, path:DIR, hf:ORG/MODEL[:PROVIDER] or endpoint:NAME[/MODEL]")
    parser.add_argument("--title")
    parser.add_argument("--description")
    parser.add_argument("--precision", choices=["auto", "bf16", "int8", "int4"])
    parser.add_argument("--adapter", choices=["on", "off"], help="apply the model's LoRA adapter when installed")
    parser.add_argument("--context", type=int, help="conversation length in tokens")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--think", choices=["on", "off", "auto"])
    parser.add_argument("--fallbacks", help="comma-separated models on the server, tried in order")
    parser.add_argument("--external", help="comma-separated hf:/endpoint: models (used only if external routing is on)")
    parser.add_argument("--task", action="append", metavar="TASK=MODEL",
                        help="a model for code, reasoning or chat questions (TASK= removes it)")


def _profile_changes(args: argparse.Namespace, current: Any = None) -> tuple[dict[str, Any], list[str]]:
    """``(changes, settings to reset)``; ``--think auto`` resets the stored choice."""
    changes: dict[str, Any] = {"model": args.model, "title": args.title, "description": args.description,
                               "precision": args.precision, "context": args.context,
                               "max_new_tokens": args.max_new_tokens}
    reset: list[str] = []
    if args.adapter:
        changes["adapter"] = args.adapter == "on"
    if args.think == "auto":
        reset.append("think")
    elif args.think:
        changes["think"] = args.think == "on"
    if args.fallbacks is not None:
        changes["fallbacks"] = [x.strip() for x in args.fallbacks.split(",") if x.strip()]
    if args.external is not None:
        changes["external"] = [x.strip() for x in args.external.split(",") if x.strip()]
    if args.task:
        tasks = dict(current.task_models) if current is not None else {}
        for item in args.task:
            task, _, model = item.partition("=")
            if model.strip():
                tasks[task.strip()] = model.strip()
            else:
                tasks.pop(task.strip(), None)
        changes["task_models"] = tasks
    return {k: v for k, v in changes.items() if v is not None}, reset


def _profile_list(args: argparse.Namespace) -> int:
    from foundation_model.app import benchmarks
    from foundation_model.services.profiles import ProfileStore

    home = _home(args)
    profiles = ProfileStore(home)
    selected = profiles.selected_name()
    installed = {m.name for m in home.store.installed()}
    saved = benchmarks.load(home.root)
    measured = {}
    for p in profiles.all().values():
        found = benchmarks.newest(saved, p.model, p.precision)
        measured[p.name] = benchmarks.summary(found) if found is not None else None
    data = [{**p.to_dict(), "selected": p.name == selected, "measured": measured[p.name]}
            for p in profiles.all().values()]
    if args.json:
        _json(data)
        return 0
    rows = []
    for p in profiles.all().values():
        kind = "external" if p.model.startswith(("hf:", "endpoint:")) else (
            "installed" if p.model in installed or p.model.startswith("path:") else "not installed")
        rows.append([("* " if p.name == selected else "  ") + p.name, p.title, p.model, kind,
                     ", ".join(p.fallbacks) or "-", _measured_speed(measured[p.name])])
    print(_table(rows, ["profile", "title", "model", "here", "fallbacks", "read/write tokens/s"]))
    print("\n* selected.  asble profile show NAME: what it runs.  asble profile use NAME: select it.")
    if any(measured.values()):
        print("Speeds: the newest asble bench --save result for the profile's model kept in this home, with its "
              "precision, threads, machine and date; other programs running at the time slow a measurement down.")
    else:
        print("Speeds: none measured yet; asble bench --save NAME measures a model here and keeps the result.")
    return 0


def _measured_speed(entry: dict[str, Any] | None) -> str:
    """``"484 / 8.6 (bf16, 4 threads, vps, 2026-12-26)"``, or ``-`` when nothing was measured."""
    if not entry:
        return "-"
    reading, writing = entry.get("reading_tokens_per_second"), entry.get("writing_tokens_per_second")
    if not isinstance(reading, (int, float)) or not isinstance(writing, (int, float)):
        return "-"
    how = [str(entry.get("precision") or "?")]
    if entry.get("adapter"):
        how.append(f"adapter {entry['adapter']}")
    threads = entry.get("threads")
    if isinstance(threads, int):
        how.append(f"{threads} thread{'' if threads == 1 else 's'}")
    how += [str(entry.get("machine_name") or "?"), str(entry.get("time") or "?")[:10]]
    return f"{reading:,.0f} / {writing:,.1f} ({', '.join(how)})"


def _profile_show(args: argparse.Namespace) -> int:
    from foundation_model.app.system import machine
    from foundation_model.services.profiles import ProfileStore, profile_report

    home = _home(args)
    store = ProfileStore(home)
    profile = store.get(args.name) if args.name else store.selected()
    if home.keys_path.exists():  # this machine runs the Asble server: say what the server calls itself
        from foundation_model.services.api import load_settings

        hosted = "VPS-hosted" if load_settings(home).location_label == "vps" else "server-hosted"
        where = f"{hosted}: on this machine, which runs the Asble server"
    else:
        where = "local: on this computer (asble remote shows what your server runs)"
    report = profile_report(profile, home.store, machine(), location=where)
    if args.json:
        _json(report)
        return 0
    order = ["title", "api_id", "description", "actual_model", "publisher", "installed", "inference", "runtime",
             "parameters", "precision", "quantization", "context_limit", "context_max", "license", "weight_origin",
             "training_status", "memory_needed_bytes", "fits_memory_now", "fallbacks", "task_models", "external",
             "next_step"]
    for key in order:
        if key in report and report[key] not in (None, [], {}):
            value = report[key]
            label = key.replace("_", " ")
            if key == "memory_needed_bytes":
                value, label = f"about {_size(value)} (estimate)", "memory needed"
            elif key == "parameters" and isinstance(value, int):
                value = f"{value / 1e9:.2f} billion"
            elif isinstance(value, (list, tuple)):
                value = ", ".join(map(str, value))
            elif isinstance(value, dict):
                value = ", ".join(f"{k}: {v}" for k, v in value.items())
            print(f"{label:<18} {value}")
    return 0


def _profile_use(args: argparse.Namespace) -> int:
    from foundation_model.services.profiles import ProfileStore

    home = _home(args)
    profile = ProfileStore(home).use(args.name)
    record_change(home, "profile use", profile=profile.name)
    print(f"selected {profile.title} ({profile.api_id}); a running server uses it for requests that name no model")
    return 0


def _profile_configure(args: argparse.Namespace) -> int:
    from foundation_model.services.profiles import ProfileStore

    home = _home(args)
    store = ProfileStore(home)
    changes, reset = _profile_changes(args, store.get(args.name))
    if not changes and not reset:
        raise PlatformError("nothing to change; see asble profile configure --help")
    profile = store.configure(args.name, reset=reset, **changes)
    record_change(home, "profile configure", profile=profile.name, settings=sorted({*changes, *reset}))
    print(f"saved {profile.name}: " + ", ".join(f"{k}={getattr(profile, k)!r}" for k in [*changes, *reset]))
    return 0


def _profile_create(args: argparse.Namespace) -> int:
    from foundation_model.services.profiles import ProfileStore

    if not args.model:
        raise PlatformError("--model is required")
    changes, _reset = _profile_changes(args)
    model = changes.pop("model")
    home = _home(args)
    profile = ProfileStore(home).create(args.name, model, **changes)
    record_change(home, "profile create", profile=profile.name, model=profile.model)
    print(f"created profile {profile.name} ({profile.api_id}) running {profile.model}")
    return 0


def _profile_delete(args: argparse.Namespace) -> int:
    from foundation_model.services.profiles import BUILTIN, ProfileStore

    home = _home(args)
    ProfileStore(home).delete(args.name)
    record_change(home, "profile delete", profile=args.name, builtin=args.name in BUILTIN)
    print(f"{args.name}: back to its defaults" if args.name in BUILTIN else f"deleted profile {args.name}")
    return 0


def build_profile(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "list", "The profiles: LIGHT, PRO, MAX and your own.", _profile_list, json_output=True)
    show = _cmd(sub, group, "show", "What a profile runs: model, publisher, licence, memory, training.",
                _profile_show, json_output=True)
    show.add_argument("name", nargs="?")
    use = _cmd(sub, group, "use", "Select the profile used when a request names no model.", _profile_use)
    use.add_argument("name")
    configure = _cmd(sub, group, "configure", "Change a profile's settings.", _profile_configure)
    configure.add_argument("name")
    _profile_options(configure)
    create = _cmd(sub, group, "create", "Create your own profile.", _profile_create)
    create.add_argument("name")
    _profile_options(create)
    delete = _cmd(sub, group, "delete", "Delete your profile, or undo changes to a built-in one.", _profile_delete)
    delete.add_argument("name")


# ======================================================================================== G ROUTER
def _router_show(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from foundation_model.services.providers import ProviderStore
    from foundation_model.services.router import RouterStore, kill_switch_active
    from foundation_model.services.usage import UsageLedger

    home = _home(args)
    ledger = UsageLedger(home.usage_dir)
    data: dict[str, Any] = {"policy": asdict(RouterStore(home).policy()), "kill_switch": kill_switch_active(home),
            "spent_usd_this_month": round(ledger.spent_usd(), 6),
            "provider_budgets": [{"provider": c.name, "monthly_budget_usd": c.monthly_budget_usd,
                                  "spent_usd_this_month": round(ledger.spent_by_provider(c.name), 6)}
                                 for c in ProviderStore(home).all().values() if c.monthly_budget_usd is not None],
            "note": "rule-based routing: the order below is tried step by step, and every answer says why"}
    if args.json:
        _json(data)
        return 0
    policy = data["policy"]
    print("Router (rules, not AI): " + " → ".join(policy["order"]))
    state = "OFF (kill switch)" if data["kill_switch"] else ("on" if policy["external_enabled"] else "off (default)")
    print(f"external routing     {state}")
    print(f"consent per request  {'required' if policy['confirm_each_request'] else 'not required'}")
    print(f"monthly budget       ${policy['monthly_budget_usd']:.2f} (spent ${data['spent_usd_this_month']:.4f})")
    for own in data["provider_budgets"]:
        print(f"  {own['provider']:<18} its own {_dollars(own['monthly_budget_usd'])} a month "
              f"(spent ${own['spent_usd_this_month']:.4f})")
    print(f"per request          at most ${policy['max_cost_per_request_usd']:.4f} and "
          f"{policy['max_tokens_per_request']} tokens")
    print(f"unknown prices       {'allowed' if policy['allow_unknown_cost'] else 'refused'}")
    print(f"named model missing  {'fall back' if policy['fallback_from_selected'] else 'error (no silent switch)'}")
    return 0


def _router_explain(args: argparse.Namespace) -> int:
    from foundation_model.services.manager import ModelManager
    from foundation_model.services.router import Router
    from foundation_model.services.usage import UsageLedger

    home = _home(args)
    manager = ModelManager(home.store)
    ledger = UsageLedger(home.usage_dir)
    decision = Router(home, memory_check=manager.memory_check, spent_usd=ledger.spent_usd,
                      spent_by_provider=ledger.spent_by_provider).decide(
        args.model, [{"role": "user", "content": " ".join(args.text)}],
        consent_external=args.allow_external and not args.private, private=args.private)
    data = decision.public(here="this computer")
    if args.json:
        _json(data)
        return 0
    verdict = f"→ {data['model']} ({data['location']})" if decision.ok else "→ no model could take it"
    print(f"{verdict}   [nothing was generated or sent]")
    for reason in decision.reasons:
        print(f"  · {reason}")
    return 0 if decision.ok else 1


def _router_set(args: argparse.Namespace) -> int:
    from foundation_model.services.router import RouterStore

    changes = _pairs(args.pairs)
    if "order" in changes and isinstance(changes["order"], str):
        changes["order"] = [x.strip() for x in changes["order"].split(",")]
    home = _home(args)
    policy = RouterStore(home).update(**changes)
    record_change(home, "router set", settings=sorted(changes))
    print("saved: " + ", ".join(f"{k}={getattr(policy, k)!r}" for k in changes))
    return 0


def _router_external(args: argparse.Namespace) -> int:
    from foundation_model.services.providers import ProviderStore, data_use_notice
    from foundation_model.services.router import RouterStore

    on = args.state == "on"
    home = _home(args)
    if on:  # what each provider says it does with what it is sent, before anything can be sent
        enabled = [c for c in ProviderStore(home).all().values() if c.enabled]
        print("Conversations routed outside this server go to these providers. What each says it does with them:")
        for config in enabled:
            print("\n".join(data_use_notice(config)))
        if not enabled:
            print("  none is enabled: nothing can be sent until one is (asble providers add)")
        print("These are the providers' own statements, which Asble cannot check. Private conversations are never "
              "routed outside this server.\n")
    policy = RouterStore(home).update(external_enabled=on)
    record_change(home, "router external", state=args.state)
    if on:
        print("external routing is on. Requests still need: a provider with a token, a price within budget "
              f"(monthly ${policy.monthly_budget_usd:.2f}), and"
              + (" the request's own consent (asble.allow_external)." if policy.confirm_each_request else
                 " nothing else (per-request consent is off).")
              + " To turn it off again: asble router external off")
    else:
        print("external routing is off: every answer is written on this server")
    return 0


def _router_kill(args: argparse.Namespace) -> int:
    from foundation_model.services.router import RouterStore

    home = _home(args)
    RouterStore(home).set_kill_switch(args.state == "on")
    record_change(home, "router kill-switch", state=args.state)
    print("kill switch ON: nothing is sent to external providers, whatever the settings" if args.state == "on" else
          "kill switch off: the router policy decides again")
    return 0


def build_router(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "show", "The routing policy, budget and kill switch.", _router_show, json_output=True)
    explain = _cmd(sub, group, "explain", "Where a question would go, and why (generates nothing).", _router_explain,
                   json_output=True)
    explain.add_argument("text", nargs="+")
    explain.add_argument("--model", help="a profile (asble-max) or model, as a request would name it")
    explain.add_argument("--allow-external", action="store_true", help="as if the request allowed external providers")
    explain.add_argument("--private", action="store_true", help="as if the question were from a private conversation")
    setter = _cmd(sub, group, "set", "Change policy settings (monthly_budget_usd=5, order=selected,profile,...).",
                  _router_set)
    setter.add_argument("pairs", nargs="+", metavar="NAME=VALUE")
    external = _cmd(sub, group, "external", "Turn external routing on or off (off by default).", _router_external)
    external.add_argument("state", choices=["on", "off"])
    kill = _cmd(sub, group, "kill-switch", "Emergency stop for everything external.", _router_kill)
    kill.add_argument("state", choices=["on", "off"])


# ======================================================================================== H PROVIDERS
def _dollars(value: Any) -> str:
    """A stored amount of dollars, such as ``$2.00``, or what is wrong with it (a file edited by hand)."""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        amount = float("nan")
    return f"${amount:.2f}" if amount == amount and abs(amount) != float("inf") else "not a number"


def _providers_list(args: argparse.Namespace) -> int:
    from foundation_model.services.providers import PRICES_OLD_DAYS, ProviderStore, prices_age_days
    from foundation_model.services.usage import UsageLedger

    home = _home(args)
    store = ProviderStore(home)
    ledger = UsageLedger(home.usage_dir)
    configs = list(store.all().values())
    rows = [{**c.public(store.token(c) is not None), "spent_usd_this_month": round(ledger.spent_by_provider(c.name), 6),
             "prices_age_days": prices_age_days(c)} for c in configs]
    if args.json:
        _json(rows)
        return 0

    def price(r: dict[str, Any]) -> str:
        if not r["billable"]:
            return "free"
        if r["price_in_per_mtok"] is None or r["price_out_per_mtok"] is None:
            return "price not set"
        age = r["prices_age_days"]
        when = ("day checked not recorded" if age is None else
                f"checked {r['prices_checked']}" + (f", {age} days ago" if age > PRICES_OLD_DAYS else ""))
        return f"${r['price_in_per_mtok']}/${r['price_out_per_mtok']} per M tokens, {when}"

    table = [[r["name"], r["kind"], r["base_url"], r["token"], r["default_model"] or "-", price(r),
              (f"${r['spent_usd_this_month']:.4f} of {_dollars(r['monthly_budget_usd'])}"
               if r["monthly_budget_usd"] is not None else "-"),
              "yes" if r["enabled"] else "no", r["privacy_url"] or "not recorded"] for r in rows]
    print(_table(table, ["name", "kind", "base URL", "token", "default model", "price", "own budget this month",
                         "enabled", "data-use policy"]))
    stale = [r["name"] for r in rows if price(r).endswith(("days ago", "not recorded"))]
    if stale:
        print(f"\nPrices change, and Asble cannot read them from a provider: the prices of {', '.join(stale)} were "
              f"checked more than {PRICES_OLD_DAYS} days ago, or on a day not recorded, and budgets are checked "
              "against them. Check the provider's price page, then: asble providers add NAME --price-in USD "
              "--price-out USD (or --prices-checked today if they are unchanged).")
    print("\nNothing is sent to a provider unless external routing is on (asble router show).")
    return 0


def _providers_add(args: argparse.Namespace) -> int:
    from foundation_model.services.providers import ProviderConfig, ProviderStore, check_prices_checked

    home = _home(args)
    store = ProviderStore(home)
    existing = store.all().get(args.name)
    config = existing or ProviderConfig(name=args.name, kind=args.kind or "openai-compatible")
    if args.monthly_budget is not None and args.no_monthly_budget:
        raise PlatformError("--monthly-budget and --no-monthly-budget cannot be given together")
    for attr, value in (("base_url", args.url), ("default_model", args.model), ("token_env", args.token_env),
                        ("price_in_per_mtok", args.price_in), ("price_out_per_mtok", args.price_out),
                        ("timeout_seconds", args.timeout), ("kind", args.kind), ("privacy_url", args.privacy_url),
                        ("data_use", args.data_use), ("monthly_budget_usd", args.monthly_budget)):
        if value is not None:
            setattr(config, attr, value)
    if args.no_monthly_budget:
        config.monthly_budget_usd = None
    if args.prices_checked is not None:
        if config.price_in_per_mtok is None or config.price_out_per_mtok is None:
            raise PlatformError(f"provider {config.name} has no prices to confirm; give --price-in and --price-out")
        config.prices_checked = check_prices_checked(args.prices_checked)
    elif args.price_in is not None or args.price_out is not None:
        config.prices_checked = check_prices_checked("today")  # entered now: checked today
    if args.free:
        config.billable = False
    if args.disable:
        config.enabled = False
    if args.enable:
        config.enabled = True
    store.save(config)
    given = [name for name in ("url", "kind", "model", "price_in", "price_out", "token_env", "timeout", "privacy_url",
                               "data_use", "monthly_budget", "prices_checked") if getattr(args, name) is not None]
    given += [name for name in ("free", "enable", "disable", "no_monthly_budget") if getattr(args, name)]
    record_change(home, "providers add", provider=config.name, created=existing is None, settings=sorted(given))
    print(f"saved provider {config.name} ({config.base_url}); set its token with: asble providers token {config.name}")
    return 0


def _providers_remove(args: argparse.Namespace) -> int:
    from foundation_model.services.providers import ProviderStore

    home = _home(args)
    store = ProviderStore(home)
    store.remove(args.name)
    store.clear_token(args.name)
    record_change(home, "providers remove", provider=args.name)
    print(f"removed provider {args.name} and its stored token")
    return 0


def _providers_token(args: argparse.Namespace) -> int:
    from foundation_model.services.providers import ProviderStore

    home = _home(args)
    store = ProviderStore(home)
    if args.clear:
        removed = store.clear_token(args.name)
        if removed:
            record_change(home, "providers token", provider=args.name, result="removed")
        print("token removed" if removed else "no stored token")
        return 0
    store.set_token(args.name, _read_secret_input(f"token for {args.name} (not shown): ", args.stdin))
    record_change(home, "providers token", provider=args.name, result="saved")
    print(f"token for {args.name} saved in {store.token_path(args.name)} (mode 600); it is never printed")
    return 0


def _providers_models(args: argparse.Namespace) -> int:
    from foundation_model.services.providers import OpenAICompatibleClient, ProviderStore

    store = ProviderStore(_home(args))
    config = store.get(args.name)
    models = OpenAICompatibleClient(config, store.token(config)).models()
    if args.json:
        _json(models)
        return 0
    for model in models[: args.limit]:
        print(model.get("id"))
    print(f"\n{len(models)} models listed by {config.host} (GET /models: nothing was generated or billed)")
    return 0


def _providers_check(args: argparse.Namespace) -> int:
    """Ask the provider for its model list once, now, and say whether it answered and how fast."""
    from foundation_model.services.providers import OpenAICompatibleClient, ProviderError, ProviderStore

    store = ProviderStore(_home(args))
    config = store.get(args.name)
    started = time.monotonic()
    result: dict[str, Any] = {"provider": config.name, "host": config.host}
    try:
        models = OpenAICompatibleClient(config, store.token(config)).models()
        result.update(usable=True, down=False, models=len(models))
    except ProviderError as exc:
        result.update(usable=False, down=exc.down is not None, error=str(exc))
    result["seconds"] = round(time.monotonic() - started, 2)
    if args.json:
        _json(result)
    elif result["usable"]:
        print(f"{config.name} answered in {result['seconds']:g} s: {result['models']} models listed by {config.host}")
    elif result["down"]:
        print(f"{config.name} did not answer (after {result['seconds']:g} s): {result['error']}")
    else:
        print(f"{config.name} answered, but it cannot be used as set up: {result['error']}")
    if not args.json:
        print("Asked GET /models once: nothing was generated. A dedicated endpoint that scales to zero may start, "
              "and bill, when asked.")
    return 0 if result["usable"] else 1


def build_providers(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "list", "Configured providers (tokens are never shown).", _providers_list, json_output=True)
    add = _cmd(sub, group, "add", "Add or change a provider: an OpenAI-compatible endpoint, or hf.", _providers_add)
    add.add_argument("name")
    add.add_argument("--url", help="base URL, such as https://my-endpoint.example/v1 (https only)")
    add.add_argument("--kind", choices=["openai-compatible", "hf"])
    add.add_argument("--model", help="default model id at the provider")
    add.add_argument("--price-in", type=float, help="US dollars per million prompt tokens")
    add.add_argument("--price-out", type=float, help="US dollars per million written tokens")
    add.add_argument("--free", action="store_true", help="this provider does not bill (your own endpoint)")
    add.add_argument("--token-env", help="read the token from this environment variable")
    add.add_argument("--timeout", type=float)
    add.add_argument("--enable", action="store_true")
    add.add_argument("--disable", action="store_true")
    add.add_argument("--privacy-url", help="the provider's data-use policy (https://), shown before routing is on")
    add.add_argument("--data-use", help="one line of what that policy says (kept, used for training, ...)")
    add.add_argument("--prices-checked", metavar="DAY",
                     help="the day you read the prices on the provider's page (YYYY-MM-DD, or today); giving "
                          "--price-in or --price-out records today")
    add.add_argument("--monthly-budget", type=float, metavar="USD",
                     help="this provider's own limit a month, in US dollars, inside the router's monthly budget")
    add.add_argument("--no-monthly-budget", action="store_true",
                     help="remove this provider's own limit (the router's monthly budget still applies)")
    remove = _cmd(sub, group, "remove", "Remove a provider and its stored token.", _providers_remove)
    remove.add_argument("name")
    token = _cmd(sub, group, "token", "Store a provider's token (typed, not shown; or --stdin).", _providers_token)
    token.add_argument("name")
    token.add_argument("--stdin", action="store_true", help="read the token from standard input")
    token.add_argument("--clear", action="store_true", help="remove the stored token")
    models = _cmd(sub, group, "models", "The provider's model list (GET /models; nothing is generated).",
                  _providers_models, json_output=True)
    models.add_argument("name")
    models.add_argument("--limit", type=int, default=50)
    check = _cmd(sub, group, "check", "Whether a provider answers now (asks its model list once; nothing is "
                 "generated).", _providers_check, json_output=True)
    check.add_argument("name")


# ======================================================================================== E MODEL HUB
def _hub_client(args: argparse.Namespace) -> Any:
    from foundation_model.services.hub import HubClient

    return HubClient(_home(args), notice=lambda text: print(text, file=sys.stderr))


def _hub_print_page(page: Any, args: argparse.Namespace) -> int:
    if args.json:
        _json(page.to_dict())
        return 0
    rows = [[m["id"], f"{m['downloads']:,}" if isinstance(m["downloads"], int) else "-",
             m["likes"] if m["likes"] is not None else "-", (m["last_modified"] or "")[:10], m["license"] or "-",
             _size(m["size_bytes"]) if m["size_bytes"] is not None else "-",
             m["in_asble_catalog"] or ("gated" if m["gated"] else "")] for m in page.items]
    on_page = len(page.items) + sum(page.left_out.values())
    if rows:
        print(_table(rows, ["model", "downloads", "likes", "updated", "licence", "size", "asble"]))
    elif page.filters and on_page:
        print(f"none of the {on_page} models on this page of the Hub pass these filters")
    else:
        print("no models found")
    if page.left_out:
        reasons = ", ".join(f"{count} {reason}" for reason, count in sorted(page.left_out.items()))
        print(f"\nleft out of this page of the Hub: {reasons}")
        if page.left_out.get("too large") and "max_params" not in page.filters:
            print("(the Hub cannot filter by size; --max-params, for example 2B, makes it send only smaller models)")
    print(f"\nfrom {page.source_url}" + (" (cached)" if page.cached else ""))
    if page.next_cursor:
        again = "".join(f" {flag} {value}" for flag, value in (("--license", getattr(args, "license", None)),
                                                                 ("--max-size", getattr(args, "max_size", None)),
                                                                 ("--max-params", getattr(args, "max_params", None)))
                        if value)
        print(f"more: asble hub search --cursor '{page.next_cursor}'{again}")
    print("Size is the Hub's total of the model's safetensors files. Only models marked in the asble column can be "
          "installed (asble pull NAME); asble hub inspect ID says why.")
    return 0


def _hub_list(sort: str) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        from foundation_model.services.hub import parse_count, parse_size

        page = _hub_client(args).models(
            category=args.query, sort=args.sort or sort, limit=args.limit, cursor=args.cursor, refresh=args.refresh,
            license=args.license, max_bytes=parse_size(args.max_size) if args.max_size else None,
            max_params=parse_count(args.max_params) if args.max_params else None)
        return _hub_print_page(page, args)

    return run


def _hub_inspect(args: argparse.Namespace) -> int:
    info = _hub_client(args).inspect(args.model_id, refresh=args.refresh)
    if args.json:
        _json(info)
        return 0
    for key in ("id", "url", "author", "revision", "license", "gated", "pipeline", "architectures", "model_type",
                "parameters", "base_model", "languages", "downloads", "likes", "last_modified"):
        if info.get(key) not in (None, [], ""):
            value = info[key]
            if key == "parameters" and isinstance(value, int):
                value = f"{value / 1e9:.2f} billion"
            print(f"{key.replace('_', ' '):<14} {value}")
    print(f"{'files':<14} {len(info['files'])}, {_size(info['total_bytes'])} in all")
    compat = info["compatibility"]
    print(f"{'asble':<14} {compat['status']}: {compat['detail']}")
    print(f"\n{info['note']}")
    return 0


def _hub_providers(args: argparse.Namespace) -> int:
    data = _hub_client(args).providers(args.model_id, refresh=args.refresh)
    if args.json:
        _json(data)
        return 0
    rows = [[p["provider"], p["status"], p["task"], p["provider_model_id"]] for p in data["providers"]]
    print(_table(rows, ["provider", "status", "task", "id at provider"]) if rows else
          "the Hub lists no inference provider for this model")
    print(f"\n{data['note']}")
    return 0


def _hub_collections(args: argparse.Namespace) -> int:
    data = _hub_client(args).collections(search=args.query, limit=args.limit, refresh=args.refresh)
    if args.json:
        _json(data)
        return 0
    rows = [[c["title"], c["owner"], c["items"], c["upvotes"], c["url"]] for c in data["items"]]
    print(_table(rows, ["collection", "owner", "items", "upvotes", "url"]) if rows else "no collections found")
    return 0


def _hub_favorites(args: argparse.Namespace) -> int:
    from foundation_model.services.hub import Favorites

    favorites = Favorites(_home(args))
    if args.add:
        favorites.add(args.add, args.note or "")
        print(f"added {args.add}")
    if args.remove:
        print(f"removed {args.remove}" if favorites.remove(args.remove) else f"{args.remove} was not a favorite")
    items = favorites.all()
    if args.json:
        _json(items)
    elif not (args.add or args.remove):
        print(_table([[f["id"], f.get("note", ""), f.get("added_at", "")] for f in items], ["model", "note", "added"])
              if items else "no favorites yet: asble hub favorites --add ORG/MODEL")
    return 0


def build_hub(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    for name, sort, help_text in (("search", "trending", "Search models: coding, reasoning, chat, multilingual, or a name."),
                                  ("trending", "trending", "Trending models (a category or name narrows it)."),
                                  ("popular", "popular", "Most downloaded models."),
                                  ("recent", "recent", "Recently updated models.")):
        command = _cmd(sub, group, name, help_text, _hub_list(sort), json_output=True)
        command.add_argument("query", nargs="?", help="coding | reasoning | chat | multilingual | any name")
        command.add_argument("--sort", choices=["trending", "popular", "recent", "likes"])
        command.add_argument("--limit", type=int, default=20, help="models on the page (1-100)")
        command.add_argument("--cursor", help="the 'more' cursor of the previous page")
        command.add_argument("--refresh", action="store_true", help="ask the Hub again instead of the cache")
        command.add_argument("--license", metavar="ID", help="only models under this licence, as the Hub writes it "
                             "(apache-2.0, mit, llama3.1, ...)")
        command.add_argument("--max-size", metavar="SIZE", help="only models whose safetensors files total at most "
                             "this (4GB, 500MB), checked on each page; models without safetensors files are left out")
        command.add_argument("--max-params", metavar="COUNT", help="only models with at most this many parameters "
                             "(3B, 500M); the Hub filters by it, so pages stay full")
    inspect = _cmd(sub, group, "inspect", "One model: licence, size, files, revision, and whether Asble can run it.",
                   _hub_inspect, json_output=True)
    inspect.add_argument("model_id")
    inspect.add_argument("--refresh", action="store_true")
    providers = _cmd(sub, group, "providers", "The Inference Providers the Hub lists for a model (not prices).",
                     _hub_providers, json_output=True)
    providers.add_argument("model_id")
    providers.add_argument("--refresh", action="store_true")
    collections = _cmd(sub, group, "collections", "Curated collections on the Hub.", _hub_collections, json_output=True)
    collections.add_argument("query", nargs="?")
    collections.add_argument("--limit", type=int, default=20)
    collections.add_argument("--refresh", action="store_true")
    favorites = _cmd(sub, group, "favorites", "Your marked models (kept on this computer).", _hub_favorites,
                     json_output=True)
    favorites.add_argument("--add", metavar="ORG/MODEL")
    favorites.add_argument("--remove", metavar="ORG/MODEL")
    favorites.add_argument("--note")


# ======================================================================================== S REMOTE
def _remote_store(args: argparse.Namespace) -> Any:
    from foundation_model.services.remote import RemoteStore

    return RemoteStore(_home(args))


def _remote_add(args: argparse.Namespace) -> int:
    store = _remote_store(args)
    key = None if args.key_env else _read_secret_input(f"API key for {args.name} (not shown): ", args.key_stdin)
    config = store.add(args.name, args.url, key=key, key_env=args.key_env)
    print(f"saved {config.name} → {config.url}" + ("" if args.key_env else f"; key in {store.key_path(config.name)} "
                                                                           "(mode 600)"))
    try:
        health = store.client(config.name).health()
        print(f"the server answers: Asble server {health.get('version')}")
    except PlatformError as exc:
        print(f"saved, but the server does not answer yet: {exc}")
    return 0


def _remote_list(args: argparse.Namespace) -> int:
    store = _remote_store(args)
    selected = store.selected_name()
    rows = [{"name": c.name, "url": c.url, "where": c.where, "selected": c.name == selected,
             "key": "environment " + c.key_env if c.key_env else ("stored" if store.key_path(c.name).exists() else "none")}
            for c in store.all().values()]
    if args.json:
        _json(rows)
        return 0
    print(_table([[("* " if r["selected"] else "  ") + r["name"], r["where"], r["key"]] for r in rows],
                 ["server", "where", "key"]) if rows else "no servers: asble vps setup 203.0.113.10 sets one up over "
                                                           "SSH; asble remote add vps https://... adds one")
    return 0


def _remote_use(args: argparse.Namespace) -> int:
    print(f"using {_remote_store(args).use(args.name).name}")
    return 0


def _remote_remove(args: argparse.Namespace) -> int:
    _remote_store(args).remove(args.name)
    print(f"removed {args.name} and its stored key")
    return 0


def _remote_test(args: argparse.Namespace) -> int:
    client = _remote_store(args).client(args.server)
    started = time.monotonic()
    health = client.health()
    status = client.status()
    data = {"server": client.config.name, "url": client.config.url, "health": health,
            "round_trip_ms": int((time.monotonic() - started) * 1000), "key": status.get("key"),
            "profile": status.get("selected_profile"), "model": status.get("model"),
            "location": status.get("location"), "external_routing": status.get("external_routing")}
    if args.json:
        _json(data)
        return 0
    model = as_dict(data["model"])
    print(f"{client.config.url}: Asble server {health.get('version')}, answered in {data['round_trip_ms']} ms")
    print(f"key            {as_dict(data['key']).get('name')} ({', '.join(as_dict(data['key']).get('scopes') or [])})")
    print(f"location       {data['location']} (answers are written there, not on this computer)")
    print(f"profile        {data['profile']}")
    print(f"loaded model   {model.get('model', 'none')}" + (f" ({model.get('precision')})" if model.get("model") else "")
          + _load_text(model))
    print(f"external       {'on' if as_dict(data['external_routing']).get('enabled') else 'off'}")
    return 0


def _remote_models(args: argparse.Namespace) -> int:
    models = _remote_store(args).client(args.server).models()
    if args.json:
        _json(models)
        return 0
    installed = {m["id"]: as_dict(m.get("asble")) for m in models if as_dict(m.get("asble")).get("kind") == "model"}
    rows = []
    for m in models:
        info = as_dict(m.get("asble"))
        if info.get("kind") == "profile":
            target = installed.get(str(info.get("model")))
            state = ("selected; " if info.get("selected") else "") + (
                "available" if target else "its model is not installed on the server")
            rows.append([m["id"], "profile", str(info.get("model", "")), (target or {}).get("location", ""), state])
        else:
            state = "loaded" if info.get("loaded") else ("billable, external" if info.get("kind") == "external" else "")
            rows.append([m["id"], str(info.get("kind", "")), str(info.get("precision", "")), str(info.get("location", "")),
                         state])
    print(_table(rows, ["id", "kind", "runs / precision", "location", "state"]))
    return 0


def _admin_call(args: argparse.Namespace, call: Callable[[Any], Any]) -> Any:
    """Run an admin call; a key without the admin scope gets the way to add one, not just the refusal."""
    from foundation_model.services.remote import RemoteError

    client = _remote_store(args).client(args.server)
    try:
        return call(client)
    except RemoteError as exc:
        if exc.status != 403:
            raise
        raise RemoteError(
            f"the key for {client.config.name} may use models but not change the server. This needs a key with the "
            "admin scope. On the server: sudo asble server keys create owner --scope admin. Here: asble remote add "
            f"{client.config.name}-admin {client.config.url} --key-stdin, then add --server {client.config.name}-admin "
            "to this command. Keep that key on this computer only.", 403) from exc


def _remote_profile_use(args: argparse.Namespace) -> int:
    data = as_dict(_admin_call(args, lambda client: client.select_profile(args.name)))
    print(f"the server's default profile is now {data.get('selected')} ({data.get('title')}); requests that name "
          "no model use it")
    return 0


def _remote_profile_list(args: argparse.Namespace) -> int:
    data = _remote_store(args).client(args.server).profiles()
    if args.json:
        _json(data)
        return 0
    rows = [[("* " if p.get("profile") == data.get("selected") else "  ") + str(p.get("profile")),
             str(p.get("actual_model") or p.get("model_ref") or ""), str(p.get("precision") or ""),
             "yes" if p.get("installed") else "no", str(p.get("inference") or "")]
            for p in data.get("profiles") or [] if isinstance(p, dict)]
    print(_table(rows, ["profile", "model", "precision", "installed", "runs"]))
    print("* the server's default (asble remote profile use NAME changes it, with an admin key)")
    return 0


def _remote_load(args: argparse.Namespace) -> int:
    print(f"loading {args.model} on the server (this can take a few minutes for a big model) ...", flush=True)
    data = as_dict(_admin_call(args, lambda client: client.load(args.model, adapter=not args.no_adapter,
                                                                 context=args.context)))
    loaded = as_dict(data.get("loaded"))
    print(f"loaded {loaded.get('model', args.model)}" + (f" ({loaded['precision']})" if loaded.get("precision") else "")
          + (" with its fine-tuned adapter" if loaded.get("adapter") else "")
          + (f" in {loaded['load_seconds']} s" if loaded.get("load_seconds") is not None else ""))
    return 0


def _remote_unload(args: argparse.Namespace) -> int:
    data = as_dict(_admin_call(args, lambda client: client.unload()))
    print("the server unloaded its model; its memory is free" if data.get("unloaded") else
          "the server had no model loaded")
    return 0


def _remote_logs(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import check_kinds, parse_since

    check_kinds(args.kind)  # refused here, before anything is sent
    if args.since:
        parse_since(args.since)
    events = _admin_call(args, lambda client: client.audit(args.lines, kinds=args.kind, since=args.since,
                                                           key_name=args.key))
    return _print_events(events, args)


def _remote_usage(args: argparse.Namespace) -> int:
    summary = _remote_store(args).client(args.server).usage()
    if args.json:
        _json(summary)
        return 0
    _print_usage(summary)
    return 0


def _attachments(paths: Sequence[str] | None) -> str:
    if not paths:
        return ""
    from foundation_model.app.session import read_attachment

    parts = []
    for path in paths:
        try:
            _file, text = read_attachment(path)
        except ValueError as exc:
            raise PlatformError(str(exc)) from exc
        parts.append("\n\n" + text)
    return "".join(parts)


def _memory_message(home: Home, question: str, documents: str | list[str] | None = "all") -> dict[str, Any] | None:
    """Passages of the user's document memory for ``question``, from every document ("all") or only from the
    chosen ``documents`` (files and document ids), as an untrusted message that goes just before it: the
    server writes it as data (not instructions) and keeps its own system prompt first."""
    from foundation_model.services.memory import DocumentMemory

    if not documents:
        return None
    memory = DocumentMemory(home)
    _refresh_memory(memory)
    context = memory.context(question, documents=None if documents == "all" else documents)
    if context is None or not context.citations:
        return None
    return {"role": "user", "content": "Passages from the user's own documents:\n\n" + context.text, "untrusted": True}


def _refresh_memory(memory: Any) -> None:
    """Read again the files in memory that changed, so passages come from their current text; a line on
    stderr says which changed, or which could not be read again (they keep the text read before)."""
    from foundation_model.services.memory import refresh_notes

    try:
        notes = refresh_notes(memory.refresh())
    except PlatformError as exc:  # memory would grow past its limit: keep what it has
        notes = [f"(memory: the changed files were not read again: {exc})"]
    for note in notes:
        print(note, file=sys.stderr)


def _memory_choice(home: Home, args: argparse.Namespace) -> str | list[str] | None:
    """What ``--memory`` and ``--memory-doc`` ask for: passages from every document ("all"), only from the
    documents named (their files and ids), or none."""
    if getattr(args, "memory_doc", None):
        from foundation_model.services.memory import DocumentMemory

        return DocumentMemory(home).choose(args.memory_doc)
    return "all" if getattr(args, "memory", False) else None


def _memory_note(home: Home, choice: str | list[str] | None) -> str:
    """One line on which documents a conversation's questions take passages from."""
    if not choice:
        return ("(no passages from your document memory go with the questions: /memory all uses every document, "
                "/memory NAME only the ones named)")
    if choice == "all":
        return "(passages from every document in your memory go with each question; /memory NAME keeps to some)"
    from foundation_model.services.memory import DocumentMemory

    present, gone = DocumentMemory(home).document_names(choice)
    note = ("(passages go with each question only from: " + "; ".join(present) + ")") if present else \
        "(none of this conversation's documents is in memory any more, so no passages go with the questions)"
    if gone:
        note += f"\n(not in memory any more, so not used: {'; '.join(gone)}; asble memory list shows what is)"
    return note


def _names(text: str) -> list[str]:
    """Names typed after a chat command; quotes keep a name with spaces together."""
    import shlex

    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _footer(route_info: dict[str, Any], done: dict[str, Any], server: str, context_limit: Any) -> str:
    route = as_dict(route_info.get("route"))
    usage = as_dict(done.get("usage"))
    timing = as_dict(as_dict(done.get("asble")).get("timing"))
    writing = timing.get("writing_seconds") or 0
    written = usage.get("completion_tokens") or 0
    speed = f"{written / writing:.1f} tok/s" if writing else "-"
    runtime = f"external: {route.get('provider')}" if route.get("location") == "external" else \
        f"Asble engine · {route.get('location', '?')}"
    prompt = usage.get("prompt_tokens") or 0
    context = f"{prompt + written}/{context_limit}" if context_limit else str(prompt + written)
    profile = f" ({route.get('profile')})" if route.get("profile") else ""
    return (f"MODEL {route.get('model', '?')}{profile} | RUNTIME {runtime} | SPEED {speed} | "
            f"TOKENS {prompt}→{written} | CONTEXT {context} | SERVER {server} (remote)")


def _stream_answer(client: Any, messages: list[dict[str, Any]], args: argparse.Namespace, *,
                   show_reasoning: bool = True,
                   previous_route: dict[str, Any] | None = None) -> tuple[str, dict[str, Any], dict[str, Any]]:
    from foundation_model.services.remote import fallback_note, model_change_note, privacy_note, route_label

    soft, plain = _soft(sys.stderr, args)
    answer: list[str] = []
    route: dict[str, Any] = {}
    done: dict[str, Any] = {}
    in_reasoning = False
    unstored: dict[str, Any] = {"do_not_store": True} if getattr(args, "do_not_store", False) else {}
    stream = client.stream_chat(messages, model=args.model, think=None if args.think is None else args.think == "on",
                                allow_external=args.allow_external, max_tokens=args.max_tokens,
                                private=bool(getattr(args, "private", False)), **unstored)
    try:
        for event in stream:
            if event.kind == "route":
                route = event.data
                notes = [n for n in (privacy_note(route),  # sent outside this server: to whom
                                     model_change_note(route, previous_route),  # not the previous answer's model
                                     fallback_note(route)) if n]  # not the first choice: say so, and why
                print(soft + route_label(route, client.config.name) + "".join(f"\n  {n}" for n in notes) + plain,
                      file=sys.stderr, flush=True)
            elif event.kind == "reasoning" and show_reasoning:
                if not in_reasoning:
                    print(soft + "(reasoning) ", end="", file=sys.stderr)
                    in_reasoning = True
                print(event.text, end="", file=sys.stderr, flush=True)
            elif event.kind == "answer":
                if in_reasoning:
                    print(plain + "\n", end="", file=sys.stderr)
                    in_reasoning = False
                answer.append(event.text)
                print(event.text, end="", flush=True)
            elif event.kind == "done":
                done = event.data
            elif event.kind == "error":
                raise PlatformError(f"the server stopped the answer: {event.text}")
    except KeyboardInterrupt:
        stream.close()
        print("\n■ stopped (the server stops writing too)", file=sys.stderr)
    finally:
        if in_reasoning and plain:
            print(plain, end="", file=sys.stderr)
    print(flush=True)  # before the footer on stderr, also when stdout goes to a file or a pipe
    return "".join(answer), route, done


def _piped_input(*, wait: float | None, limit: int = 256 * 1024) -> str:
    """Text piped into the command, or "" (the rules of ``commands.stdin_text``)."""
    from foundation_model.app.commands import stdin_text

    return stdin_text(wait=wait, limit=limit) or ""


def _remote_ask(args: argparse.Namespace) -> int:
    _no_external_if_private(args)
    if args.do_not_store and args.allow_external:
        raise PlatformError("--do-not-store and --allow-external contradict each other: a question that leaves no "
                            "line in the server's usage ledger is answered on the server only")
    home = _home(args)
    client = _remote_store(args).client(args.server)
    question = " ".join(args.question)
    from foundation_model.app.commands import STDIN_WAIT_SECONDS

    piped = _piped_input(wait=None if args.stdin else STDIN_WAIT_SECONDS)
    if piped.strip():
        question = f"{question}\n\n{piped}" if question else piped
    if not question.strip():
        raise PlatformError("ask what? asble remote ask \"your question\"")
    messages = []
    memory = _memory_message(home, question, _memory_choice(home, args))
    if memory:
        messages.append(memory)
    messages.append({"role": "user", "content": question + _attachments(args.file)})
    if args.json or args.json_object:
        reply = client.chat(messages, model=args.model, think=None if args.think is None else args.think == "on",
                            allow_external=args.allow_external, max_tokens=args.max_tokens, private=args.private,
                            json_object=args.json_object, do_not_store=args.do_not_store)
        if args.json:
            _json(reply)  # its asble field says where the answer came from
            return 0
        from foundation_model.services.remote import privacy_note

        note = privacy_note(as_dict(reply.get("asble")))
        if note:  # on stderr: the output stays the JSON alone
            print(note, file=sys.stderr)
        choice = as_dict((reply.get("choices") or [{}])[0])
        print(as_dict(choice.get("message")).get("content") or "")  # only the JSON, for a program to read
        if choice.get("finish_reason") != "stop":
            raise PlatformError(f"the answer was cut off before its JSON object closed (finish reason "
                                f"{choice.get('finish_reason')}): raise --max-tokens or ask for less")
        return 0
    _answer, route, done = _stream_answer(client, messages, args, show_reasoning=not args.hide_thinking)
    if done:
        soft, plain = _soft(sys.stderr, args)
        print(soft + _footer(route or as_dict(done.get("asble")), done, client.config.name, None) + plain,
              file=sys.stderr)
        if args.do_not_store and (route or as_dict(done.get("asble"))).get("stored") is False:
            print(soft + "not recorded in the server's usage ledger" + plain, file=sys.stderr)
    return 0


def _no_external_if_private(args: argparse.Namespace) -> None:
    if args.private and args.allow_external:
        raise PlatformError("--private and --allow-external contradict each other: a private conversation is never "
                            "sent to an external provider")


def _clean_old_conversations(home: Home, store: Any, *, spare: str) -> None:
    """The automatic clean-up (asble conversations keep DAYS), when the chat starts; the conversation
    being continued is never deleted."""
    from foundation_model.services.export import counted
    from foundation_model.services.sessions import keep_days

    days = keep_days(home)
    if days is None:
        return
    removed = store.clean(days, spare=(spare,))
    if removed:
        print(f"(automatic clean-up: deleted {counted(len(removed), 'conversation')} not saved for {days} days or "
              "more, as asble conversations keep set; asble conversations keep off turns it off)")


PICK = "pick"  # asble remote chat --resume without an id: choose from a list
PICK_LIMIT = 20  # the most recent conversations the list shows


class _LeftPicker(Exception):
    """Ctrl-D or Ctrl-C while choosing a conversation: no chat is started."""


def _pick_conversation(store: Any, *, limit: int = PICK_LIMIT) -> str | None:
    """Show the saved conversations, the most recently saved first, and return the id of the one chosen
    by its number, or None for a new conversation (Enter)."""
    rows = store.recent()
    if not rows:
        print("no saved conversation yet, so a new one starts (asble remote chat saves each one)")
        return None
    shown = rows[:limit]
    print("Saved conversations, the most recently saved first" + (f" (the newest {limit} of {len(rows)}; asble "
                                                                   "conversations list shows them all)"
                                                                   if len(rows) > limit else "") + ":")
    print(_table([[i, str(r.get("updated_at") or "").replace("T", " ").rstrip("Z"), r.get("server"),
                   r.get("messages"), "private" if r.get("private") else "", r.get("title")]
                  for i, r in enumerate(shown, 1)], ["", "saved (UTC)", "server", "messages", "", "title"]))
    while True:
        try:
            answer = input(f"Open which one? Its number (1-{len(shown)}), or Enter for a new conversation: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise _LeftPicker() from None
        if not answer:
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(shown):
            return str(shown[int(answer) - 1]["id"])
        print(f"type a number from 1 to {len(shown)}, or press Enter for a new conversation")


def _remote_chat(args: argparse.Namespace) -> int:
    from foundation_model.services.sessions import ConversationStore

    _no_external_if_private(args)
    home = _home(args)
    # Which documents of the memory the questions take passages from (checked before connecting): --memory or
    # --memory-doc, else what a resumed conversation chose; /new starts again from this choice.
    start_memory = _memory_choice(home, args)
    if args.resume == PICK:
        try:
            args.resume = _pick_conversation(ConversationStore(home))
        except _LeftPicker:
            return 0
    client = _remote_store(args).client(args.server)
    status = client.status()
    context_limit = as_dict(status.get("model")).get("context")
    store = ConversationStore(home)
    if args.resume:
        conversation = store.latest() if args.resume == "last" else store.get(args.resume)
    else:
        conversation = store.new(client.config.name)
    conversation.private = args.private = bool(conversation.private or args.private)
    if start_memory is not None or not args.resume:
        changed = conversation.memory != start_memory
        conversation.memory = start_memory
        if changed and conversation.messages:
            store.save(conversation)
    print(f"Connected to {client.config.name} ({client.config.url}). Answers are written there: "
          f"{status.get('location')}, profile {status.get('selected_profile')}.")
    print("Type /help for commands; Ctrl-C stops an answer, Ctrl-D leaves. Conversations are saved on this computer.")
    _clean_old_conversations(home, store, spare=conversation.id)
    if args.resume:
        _show_resumed(conversation, client.config.name)
    if conversation.private:
        print(PRIVATE_NOTE)
    if conversation.memory:
        print(_memory_note(home, conversation.memory))
    pending = _attachments(args.file)
    requested = args.model  # what the previous answer asked for (--model, or /model)
    while True:
        try:
            text = input("\nyou> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        command = text.strip()
        if not command:
            continue
        if command in ("/exit", "/quit", "/bye"):
            break
        if command == "/help":
            print("/new  start over · /model NAME  use a profile or model (asble-light, asble-pro, asble-max, ...) · "
                  "/think on|off · /private  never send this conversation outside the server · "
                  "/file PATH  attach a text file to the next message · "
                  "/memory [all|off|NAME ...]  which of your documents (asble memory) this conversation uses · "
                  "/title [TEXT]  show or set this conversation's title · /exit")
            continue
        if command == "/title" or command.startswith("/title "):
            value = command[len("/title"):].strip()
            if value:
                from foundation_model.services.sessions import clean_title

                try:
                    conversation.title = clean_title(value)
                except PlatformError as exc:
                    print(f"(the title was not changed: {exc})")
                    continue
                if conversation.messages:
                    store.save(conversation)
            print(f"(title: {conversation.title})" if conversation.title != "Conversation" else
                  "(no title yet: the first question gives one, or /title TEXT)")
            continue
        if command == "/new":
            conversation = store.new(client.config.name)
            conversation.private = args.private = False
            conversation.memory = start_memory
            print("(new conversation)")
            if conversation.memory:
                print(_memory_note(home, conversation.memory))
            continue
        if command == "/memory" or command.startswith("/memory "):
            value = command[len("/memory"):].strip()
            if value:
                try:
                    if value == "all":
                        conversation.memory = "all"
                    elif value in ("off", "none"):
                        conversation.memory = None
                    else:
                        from foundation_model.services.memory import DocumentMemory

                        conversation.memory = DocumentMemory(home).choose(_names(value))
                except PlatformError as exc:
                    print(f"(the documents were not changed: {exc})")
                    continue
                if conversation.messages:
                    store.save(conversation)
            print(_memory_note(home, conversation.memory))
            continue
        if command.startswith("/private"):
            if command.split(maxsplit=1)[1:] == ["off"]:
                print("(a private conversation stays private: its earlier turns go with every message; "
                      "/new starts one that is not)" if conversation.private else "(this conversation is not private)")
            else:
                conversation.private = args.private = True
                if conversation.messages:
                    store.save(conversation)
                print(PRIVATE_NOTE)
            continue
        if command.startswith("/model"):
            args.model = command.split(maxsplit=1)[1].strip() if " " in command else None
            print(f"(model: {args.model or 'the server profile'})")
            continue
        if command.startswith("/think"):
            value = command.split(maxsplit=1)[1].strip() if " " in command else ""
            args.think = value if value in ("on", "off") else None
            print(f"(reasoning: {args.think or 'the profile default'})")
            continue
        if command.startswith("/file"):
            path = command.split(maxsplit=1)[1].strip() if " " in command else ""
            try:
                pending += _attachments([path])
                print(f"(attached {path} to the next message)")
            except Exception as exc:  # noqa: BLE001 - show the reason, keep chatting
                print(f"(cannot attach: {exc})")
            continue
        messages = list(conversation.messages)
        memory = _memory_message(home, command, conversation.memory)
        if memory:
            messages.append(memory)  # just before the question
        user = {"role": "user", "content": command + pending}
        pending = ""
        # The previous answer's route, unless /model changed the request since (then the change is the user's).
        previous_route = conversation.routes[-1] if conversation.routes and args.model == requested else None
        requested = args.model
        try:
            answer, route, done = _stream_answer(client, [*messages, user], args, previous_route=previous_route)
        except PlatformError as exc:
            hint = ""
            if conversation.private and getattr(exc, "status", None) == 422 and "private" in str(exc):
                hint = (" (this server is older than this program and cannot keep a conversation private: update it "
                        "with the installer, or /new for a conversation that is not private)")
            print(f"error: {exc}{hint}", file=sys.stderr)
            continue
        if answer.strip() or done:  # a finished answer is kept even if the model wrote nothing
            conversation.messages += [user, {"role": "assistant", "content": answer}]

            conversation.routes.append(as_dict(route.get("route")))
            store.save(conversation)
        if done:
            soft, plain = _soft(sys.stderr, args)
            print(soft + _footer(route, done, client.config.name, context_limit) + plain, file=sys.stderr)
    if conversation.messages:
        print(f"saved as {conversation.id} (asble conversations show {conversation.id}; "
              f"asble remote chat --resume {conversation.id} continues it)")
    return 0


PRIVATE_NOTE = ("(private: this conversation is never sent to an external provider, whatever the server's routing "
                "allows; a question that only an external model could answer is refused)")


def _show_resumed(conversation: Any, server: str) -> None:
    """Remind the user where a resumed conversation stopped."""
    turns = sum(1 for m in conversation.messages if m.get("role") == "user")
    print(f"(continuing {conversation.id}, \"{conversation.title}\": {turns} earlier question"
          f"{'' if turns == 1 else 's'}, last saved {conversation.updated_at}; they are sent again with each message)")
    if conversation.server != server:
        print(f"(it was started with server {conversation.server}; from now on the answers come from {server})")
    if isinstance(conversation.imported, dict):
        print(f"(imported from {conversation.imported.get('from')} on {conversation.imported.get('at')}: its earlier "
              "questions and answers were not written here, and the model reads them as its own)")
    last = {m.get("role"): str(m.get("content") or "") for m in conversation.messages if m.get("role") != "system"}
    for role, label in (("user", "you"), ("assistant", "answer")):
        if last.get(role):
            text = " ".join(last[role].split())
            print(f"  last {label}: {text[:300]}{'…' if len(text) > 300 else ''}")


def _chat_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--server", help="which server (default: the one selected with asble remote use)")
    parser.add_argument("--model", help="asble-light | asble-pro | asble-max | a model on the server")
    parser.add_argument("--think", choices=["on", "off"])
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--file", action="append", help="attach a text file (sent in the message)")
    parser.add_argument("--memory", action="store_true", help="add passages from your document memory (asble memory)")
    parser.add_argument("--memory-doc", action="append", metavar="NAME",
                        help="add passages only from this document of your memory: a file name, a path or an id "
                             "(asble memory list); give it again for more. A conversation keeps its documents")
    parser.add_argument("--allow-external", action="store_true",
                        help="allow this question to go to an external provider, if the server allows it")
    parser.add_argument("--private", action="store_true",
                        help="never send this conversation or question to an external provider, whatever the "
                             "server's routing allows")


def build_remote(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    add = _cmd(sub, group, "add", "Add a server: asble remote add vps https://asble.example.org", _remote_add)
    add.add_argument("name")
    add.add_argument("url", help="https://..., or http://127.0.0.1:8000 through an SSH tunnel")
    add.add_argument("--key-stdin", action="store_true", help="read the API key from standard input")
    add.add_argument("--key-env", help="read the API key from this environment variable instead of storing it")
    _cmd(sub, group, "list", "Servers you added.", _remote_list, json_output=True)
    use = _cmd(sub, group, "use", "Select the server the other commands use.", _remote_use)
    use.add_argument("name")
    remove = _cmd(sub, group, "remove", "Forget a server and its stored key.", _remote_remove)
    remove.add_argument("name")
    for name, func, help_text in (("test", _remote_test, "Check the connection, the key and what the server runs."),
                                  ("status", _remote_test, "Same as test.")):
        command = _cmd(sub, group, name, help_text, func, json_output=True)
        command.add_argument("server", nargs="?")
    models = _cmd(sub, group, "models", "Profiles and models on the server.", _remote_models, json_output=True)
    models.add_argument("server", nargs="?")
    usage = _cmd(sub, group, "usage", "Your key's usage and spending this month, by provider, model and location.",
                 _remote_usage, json_output=True)
    usage.add_argument("server", nargs="?")
    profile = _cmd(sub, group, "profile", "The server's profiles: list them, or choose its default (admin key).",
                   lambda a: 0)
    profile_sub = profile.add_subparsers(dest="profile_command", metavar="list|use", required=True)
    listing = profile_sub.add_parser("list", help="the profiles and what each runs")
    use_profile = profile_sub.add_parser("use", help="make NAME the server's default profile (admin key)")
    use_profile.add_argument("name", help="light | pro | max, or another profile on the server")
    for command, func in ((listing, _remote_profile_list), (use_profile, _remote_profile_use)):
        command.add_argument("--server", help="which server (default: the one selected with asble remote use)")
        command.add_argument("--home")
        command.set_defaults(func=func)
    listing.add_argument("--json", action="store_true")
    load = _cmd(sub, group, "load", "Load a model on the server now, so the next answer does not wait (admin key).",
                _remote_load)
    load.add_argument("model", help="a profile (asble-pro) or a model on the server")
    load.add_argument("--no-adapter", action="store_true", help="without the profile's fine-tuned adapter")
    load.add_argument("--context", type=int, help="context length to load it with (default: the profile's)")
    unload = _cmd(sub, group, "unload", "Free the server's model memory (admin key).", _remote_unload)
    logs = _cmd(sub, group, "logs", "The server's audit log: keys refused, models loaded, settings changed "
                                    "(admin key).", _remote_logs, json_output=True)
    logs.add_argument("-n", "--lines", type=int, default=40, help="at most this many events, the newest (default 40)")
    _add_event_filters(logs)
    for command in (load, unload, logs):
        command.add_argument("--server", help="which server (default: the one selected with asble remote use)")
    chat = _cmd(sub, group, "chat", "Chat with the server's models (streamed; answers are labelled REMOTE).",
                _remote_chat)
    _chat_args(chat)
    chat.add_argument("--resume", metavar="ID", nargs="?", const=PICK,
                      help="continue a saved conversation: its id, 'last' for the one saved most recently, or "
                           "nothing to choose one from a list (asble conversations list)")
    ask = _cmd(sub, group, "ask", "Ask once and print the answer (piped text is added).", _remote_ask, json_output=True)
    ask.add_argument("question", nargs="*")
    ask.add_argument("--stdin", action="store_true",
                     help="wait for piped text however long it takes (otherwise only text that starts within 2 s)")
    ask.add_argument("--hide-thinking", action="store_true")
    ask.add_argument("--do-not-store", action="store_true",
                     help="leave no line in the server's usage ledger, not even the counts: answered by a model on "
                          "the server, never sent outside (still rate limited)")
    ask.add_argument("--json-object", action="store_true",
                     help="JSON output mode: the answer can only be one JSON object, and only it is printed (for "
                          "programs). Ask for JSON in the question, with the fields you want; a cut-off answer "
                          "is an error")
    _chat_args(ask)


# ======================================================================================== R MONITORING
def _monitor(args: argparse.Namespace) -> int:
    from foundation_model.services.monitor import CpuSampler, headroom_report, snapshot

    remote = None
    if not args.local:
        store = _remote_store(args)
        if args.server or store.selected_name():
            remote = store.client(args.server)
    sampler = CpuSampler(interval=0.5)

    home = _home(args) if remote is None else None

    def read() -> dict[str, Any]:
        data = remote.metrics() if remote is not None else snapshot(sampler)
        if home is not None:
            data["headroom"] = headroom_report(home)
        data["source"] = f"remote server {remote.config.name}" if remote is not None else "this computer"
        return data

    if args.json or args.once:
        data = read()
        if args.json:
            _json(data)
        else:
            print(_monitor_text(data))
        return 0
    try:
        while True:
            text = _monitor_text(read())
            print("\033[2J\033[H" + text if sys.stdout.isatty() else text, flush=True)
            time.sleep(max(1.0, args.interval))
    except KeyboardInterrupt:
        return 0


def _swap_text(swap: dict[str, Any]) -> str:
    if not swap:
        return ""  # a server from before swap was reported
    if not swap.get("total_bytes"):
        return " · swap none"
    return f" · swap {_size(swap.get('free_bytes'))} free of {_size(swap.get('total_bytes'))}"


def _errors_text(errors: Any) -> str | None:
    """``401 Unauthorized ×3 · 503 Service Unavailable ×1``; None for a server from before they were counted."""
    from http import HTTPStatus

    if not isinstance(errors, dict):
        return None
    if not errors:
        return "none since the server started"
    parts = []
    for code, count in errors.items():
        try:
            phrase = HTTPStatus(int(code)).phrase
        except ValueError:
            phrase = ""
        parts.append(f"{code}{' ' + phrase if phrase else ''} ×{count}")
    return " · ".join(parts)


def _load_text(model: dict[str, Any]) -> str:
    """How long loading took: the loaded model's, or the last one's after an unload."""
    if model.get("model"):
        return f" · loaded in {model['load_seconds']} s" if model.get("load_seconds") is not None else ""
    last = as_dict(model.get("last_load"))
    return f" (the last load: {last.get('model')}, {last.get('seconds')} s)" if last.get("model") else ""


def _queue_text(model: dict[str, Any]) -> str | None:
    if "peak_waiting" not in model:
        return None  # a server from before the queue was shown
    state = "loading a model" if model.get("loading") else ("answering" if model.get("busy") else "idle")
    waiting = int(model.get("waiting") or 0)
    return (f"{state} · {waiting} waiting (most at once {model.get('peak_waiting')}; more than "
            f"{model.get('max_waiting')} waiting are refused as busy)")


def _latency_lines(rows: Any) -> list[str]:
    lines = []
    for row in rows if isinstance(rows, list) else []:
        row = as_dict(row)
        total, first = as_dict(row.get("total_seconds")), as_dict(row.get("first_token_seconds"))
        text = f"  {row.get('profile', ''):<8} {row.get('model', '')}: "
        if first:
            text += f"first token {first.get('median')} s, "
        text += f"whole answer {total.get('median')} s (median of {row.get('answers')}); 90% within "
        text += (f"{first.get('p90')} s and {total.get('p90')} s" if first else f"{total.get('p90')} s")
        lines.append(text)
    return lines


def _monitor_text(data: dict[str, Any]) -> str:
    cpu, memory, process = as_dict(data.get("cpu")), as_dict(data.get("memory")), as_dict(data.get("process"))
    server = as_dict(data.get("server"))
    model = as_dict(server.get("model"))
    lines = [f"Asble monitor — {data.get('source')} — {data.get('time')}",
             f"CPU      {cpu.get('percent', '?')}% of {cpu.get('cores')} cores · load {cpu.get('load_average')}",
             f"memory   {_size(memory.get('available_bytes'))} free of {_size(memory.get('total_bytes'))}"
             + _swap_text(as_dict(data.get("swap"))),
             f"process  {_size(process.get('rss_bytes'))} in use (peak {_size(process.get('peak_rss_bytes'))})"]
    if server:
        requests, errors = server.get("requests"), server.get("errors")
        lines.append(f"server   up {server.get('uptime_seconds')} s · {requests} request{'' if requests == 1 else 's'} "
                     f"({errors} error{'' if errors == 1 else 's'}, {server.get('external_requests')} external)")
        refused = _errors_text(server.get("error_responses"))
        if refused is not None:
            lines.append(f"errors   {refused}")
        down = [entry for entry in server.get("providers_down") or [] if isinstance(entry, dict)]
        if down:
            lines.append("providers " + "; ".join(
                f"{entry.get('provider')} passed over for {entry.get('tried_again_in_seconds')} s more "
                f"({entry.get('reason')})" for entry in down))
        lines.append(f"model    {model.get('model', 'none loaded')}" + (
            f" · {model.get('precision')} · context {model.get('context')}" if model.get("model") else "")
            + _load_text(model))
        queue = _queue_text(model)
        if queue is not None:
            lines.append(f"queue    {queue}")
        lines.append(f"speed    reading {server.get('reading_tokens_per_second') or '-'} tok/s · writing "
                     f"{server.get('writing_tokens_per_second') or '-'} tok/s (averages of the answers so far)")
        latency = _latency_lines(server.get("latency"))
        if latency:
            lines.append("latency  from each request's arrival, over the latest answers on this server:")
            lines += latency
    headroom = as_dict(data.get("headroom"))
    if headroom.get("profiles"):
        lines.append(f"profiles {headroom.get('note')}")
        for row in headroom["profiles"]:
            row = as_dict(row)
            label = f"{row.get('model')} {row.get('precision') or ''}".strip()
            needs = f"needs {_size(row['needed_bytes'])}" if row.get("needed_bytes") else ""
            verdict = str(row.get("verdict"))
            if verdict == "not installed" and row.get("next_step"):
                verdict += f" ({row['next_step']})"
            lines.append(f"  {row.get('profile', ''):<8} {label:<20} {needs:<15} {verdict}")
    return "\n".join(lines)


def build_monitor(parser: argparse.ArgumentParser, group: Group) -> None:
    parser.set_defaults(func=_monitor)
    parser.add_argument("--home")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--once", action="store_true", help="print once and exit")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--local", action="store_true", help="this computer, even when a server is set up")
    parser.add_argument("--server", help="a server added with asble remote add")



# ======================================================================================== O STORAGE
def _storage_status(args: argparse.Namespace) -> int:
    from foundation_model.services.monitor import storage_report

    home = _home(args)
    report = storage_report(home.root)
    report["models"] = [{"name": m.name, "precision": m.precision, "bytes": m.weights_bytes, "path": str(m.path)}
                        for m in home.store.installed()]
    if args.json:
        _json(report)
        return 0
    disk = report["disk"]
    print(f"ASBLE_HOME {report['home']}: {_size(report['asble_bytes'])} used; disk {_size(disk['free_bytes'])} free "
          f"of {_size(disk['total_bytes'])}")
    if disk.get("low_space"):
        print("Warning: less than 10% of this disk is free. Downloads, updates, backups and logs can fail; "
              "asble storage clean removes what interrupted downloads left, and asble rm NAME a model you no "
              "longer use.")
    print(_table([[k, _size(v)] for k, v in report["parts"].items()], ["part", "size"]))
    if report["models"]:
        print("\n" + _table([[m["name"], m["precision"], _size(m["bytes"]), m["path"]] for m in report["models"]],
                            ["model", "precision", "weights", "path"]))
    return 0


def _storage_clean(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import clean_unfinished, unfinished_files

    home = _home(args)

    def clean() -> dict[str, Any]:
        done = clean_unfinished(home)
        if done["removed"]:
            record_change(home, "storage clean", removed=len(done["removed"]), freed_bytes=done["freed_bytes"])
        return done

    report = unfinished_files(home)
    removable = [item for item in report["unfinished"] if not item["busy"]]
    if args.yes and removable:
        report = clean()
    if args.json:
        _json({**report, "removed": report.get("removed", [])})
        return 0
    root = home.root

    def shown(path: str) -> str:
        try:
            return str(Path(path).relative_to(root))
        except ValueError:
            return path

    if report["unfinished"]:
        rows = [[item["kind"], shown(item["path"]), _size(item["bytes"]), item["changed"],
                 "changed in the last 15 minutes: a pull may still be writing it; left" if item["busy"] else ""]
                for item in report["unfinished"]]
        print(_table(rows, ["unfinished", "path", "size", "changed", ""]))
    else:
        print(f"Nothing unfinished in {shown(str(home.store.downloads_dir))} or {shown(str(home.store.models_dir))}.")
    for folder in report["finished_downloads"]:
        print(f"{shown(folder['folder'])} holds {_size(folder['bytes'])} of finished downloads, which are not removed "
              "here: asble pull converts them without fetching them again.")
    if "removed" in report:
        print(f"Removed {len(report['removed'])} unfinished item(s), {_size(report['freed_bytes'])} freed. A download "
              "removed this way starts again from the beginning.")
        return 0
    if not removable:
        return 0
    count = f"the {len(removable)} unfinished item(s) above ({_size(report['removable_bytes'])})"
    if not sys.stdin.isatty():
        print(f"Nothing was removed. To remove {count}, add --yes.")
        return 0
    if input(f"Remove {count}? A removed download starts again from the beginning. [y/N] ").strip().lower() not in (
            "y", "yes"):
        print("Nothing was removed.")
        return 0
    report = clean()
    print(f"Removed {len(report['removed'])} unfinished item(s), {_size(report['freed_bytes'])} freed.")
    return 0


def _storage_manifest(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import storage_manifest

    home = _home(args)
    manifest = storage_manifest(home, write=args.write)
    if args.json or not args.write:
        _json(manifest)
    if args.write:
        print(f"wrote {home.storage_manifest_path}", file=sys.stderr)
    return 0


def _storage_verify(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import verify_models

    results = verify_models(_home(args), args.name)
    if args.json:
        _json(results)
    else:
        for r in results:
            detail = (f"SHA-256 matches the record made at import ({_size(r.get('bytes'))})" if r.get("ok") else
                      r.get("error") or f"expected {r.get('expected') or 'no recorded hash'}, found {r.get('actual')}")
            print(f"{r['name']:<24} {'OK' if r.get('ok') else 'FAILED'}  {detail}")
    return 0 if all(r.get("ok") for r in results) else 1


def _backup_passphrase(args: argparse.Namespace, *, new: bool) -> bytes:
    """The passphrase from --passphrase-file, from the systemd credential, or typed in a terminal
    (twice for a new backup).  A new backup's passphrase must be long enough."""
    from foundation_model.services.encryption import check_new_passphrase, credential_passphrase, read_passphrase_file

    if getattr(args, "passphrase_file", None):
        passphrase = read_passphrase_file(Path(args.passphrase_file).expanduser())
    elif getattr(args, "passphrase_credential", None):
        passphrase = credential_passphrase(args.passphrase_credential)
    else:
        if not sys.stdin.isatty():
            raise PlatformError("no terminal to type the passphrase in; add --passphrase-file FILE")
        passphrase = getpass.getpass("Backup passphrase: ").encode()
        if new and getpass.getpass("The same passphrase again: ").encode() != passphrase:
            raise PlatformError("the two passphrases differ; nothing was made")
        if not passphrase:
            raise PlatformError("nothing was entered")
    if new:
        check_new_passphrase(passphrase)
    return passphrase


def _backup_create(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import backup_create, backup_prune

    if args.keep is not None and args.keep < 1:
        raise PlatformError("--keep must be at least 1")
    if (args.passphrase_file or args.passphrase_credential) and not args.encrypt:
        raise PlatformError("a passphrase goes with --encrypt; add it to make an encrypted backup")
    passphrase = _backup_passphrase(args, new=True) if args.encrypt else None
    home = _home(args)
    result = backup_create(home, include_credentials=args.include_credentials,
                           destination=Path(args.to).expanduser() if args.to else None, passphrase=passphrase)
    if args.keep is not None:
        result["removed"] = backup_prune(Path(result["path"]).parent, args.keep)
    record_change(home, "backup create", file=result["path"], encrypted=result["encrypted"],
                  credentials_included=result["credentials_included"], older_removed=len(result.get("removed") or []))
    if args.json:
        _json(result)
        return 0
    print(f"backup {result['path']} ({_size(result['bytes'])}, {result['files']} files"
          + (", encrypted)" if result["encrypted"] else ")") + f"\nsha256 {result['sha256']}")
    print(f"not included: {result['not_included']}")
    if result["encrypted"]:
        print("it opens only with its passphrase: keep the passphrase somewhere other than this machine")
    elif result["credentials_included"]:
        print("this backup holds tokens and keys: keep it as safely as the machine itself, or make it with --encrypt")
    if result.get("removed"):
        print(f"removed {len(result['removed'])} older file(s), keeping the newest {args.keep} backups")
    return 0


def _backup_new_passphrase(args: argparse.Namespace) -> int:
    from foundation_model.services.encryption import new_passphrase_file

    path = Path(args.file).expanduser()
    value = new_passphrase_file(path)
    print(f"wrote a new passphrase to {path}, readable by this user only:\n\n    {value}\n")
    print("Save it now in a password manager, away from this machine. Without it nobody can restore the backups it "
          "encrypts, and a copy kept only on this machine is lost with the machine.")
    return 0


def _backup_timer(args: argparse.Namespace) -> int:
    from foundation_model.services.serverctl import BACKUP_UNIT, backup_timer_units

    if args.passphrase_file and not args.encrypt:
        raise PlatformError("--passphrase-file goes with --encrypt")
    passphrase_file = (args.passphrase_file or "/etc/asble/backup-passphrase") if args.encrypt else None
    units = backup_timer_units(launcher=args.launcher, home=_home(args).root, user=args.user, at=args.at,
                               keep=args.keep, passphrase_file=passphrase_file)
    if not args.write:
        for name, text in units.items():
            print(f"# ---- {name} ----\n{text}")
        print("# Write both files with: sudo asble backup timer --write /etc/systemd/system (same options)")
        return 0
    folder = Path(args.write).expanduser()
    if not folder.is_dir():
        raise PlatformError(f"{folder} is not a folder")
    for name, text in units.items():  # refuse to replace a different unit unless asked
        target = folder / name
        if target.exists() and target.read_text(encoding="utf-8") != text and not args.force:
            raise PlatformError(f"{target} exists with other contents; nothing was written (add --force to replace it)")
    for name, text in units.items():
        target = folder / name
        if target.exists() and target.read_text(encoding="utf-8") == text:
            print(f"{target}: unchanged")
            continue
        target.write_text(text, encoding="utf-8")
        target.chmod(0o644)
        print(f"wrote {target}")
    if passphrase_file and not Path(passphrase_file).exists():
        print(f"the backups will be encrypted with the passphrase in {passphrase_file}, which does not exist yet: "
              f"make it with sudo asble backup new-passphrase {passphrase_file}")
    print(f"next: sudo systemctl daemon-reload && sudo systemctl enable --now {BACKUP_UNIT}.timer\n"
          f"check: systemctl list-timers {BACKUP_UNIT}.timer; the last run: journalctl -u {BACKUP_UNIT}.service")
    return 0


def _backup_list(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import backup_list

    rows = backup_list(_home(args))
    if args.json:
        _json(rows)
    else:
        print(_table([[r["path"], _size(r["bytes"]), "yes" if r["encrypted"] else "no",
                       "yes" if r["has_sha256"] else "no"] for r in rows],
                     ["backup", "size", "encrypted", "sha256 file"]) if rows else "no backups yet: asble backup create")
    return 0


def _backup_work_dir(home: Home) -> Path | None:
    """Where an encrypted backup is decrypted for a check: inside ASBLE_HOME, next to the state it holds."""
    return home.root if home.root.is_dir() else None


def _backup_verify(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import backup_verify, is_encrypted_backup

    path = Path(args.file).expanduser()
    passphrase = None
    if path.is_file() and is_encrypted_backup(path) and (args.passphrase_file or sys.stdin.isatty()):
        passphrase = _backup_passphrase(args, new=False)
    result = backup_verify(path, passphrase=passphrase, work_dir=_backup_work_dir(_home(args)))
    if args.json:
        _json(result)
    else:
        match = {True: "matches", False: "DOES NOT MATCH", None: "no .sha256 file to compare"}[result["sha256_matches"]]
        if result["contents_checked"]:
            print(f"{result['path']}: {result['files']} files" + (", encrypted" if result["encrypted"] else "")
                  + f", sha256 {match}; made {result['info'].get('created_at')}")
        else:
            print(f"{result['path']}: encrypted, sha256 {match}; its contents were not checked "
                  "(add --passphrase-file FILE, or run it in a terminal to type the passphrase)")
    return 0 if result["sha256_matches"] is not False else 1


def _backup_preview(args: argparse.Namespace, home: Home, path: Path, passphrase: bytes | None) -> int:
    from foundation_model.services.storage import backup_restore_preview

    preview = backup_restore_preview(home, path, passphrase=passphrase, work_dir=_backup_work_dir(home))
    if args.json:
        _json(preview)
        return 0
    rows = [[f["change"], f["path"], f["bytes"]] for f in preview["files"] if f["change"] != "same"]
    if rows:
        print(_table(rows, ["change", "file", "bytes"]))
        print()
    def files(count: int) -> str:
        return f"{count} file" + ("" if count == 1 else "s")

    same = preview["same"]
    print(f"A restore of {path.name} into {home.root} would add {files(preview['new'])} and replace "
          f"{files(preview['replace'])} (each moved aside first); {files(same)} {'is' if same == 1 else 'are'} the "
          "same already. Files the backup does not hold, and models, stay as they are. Nothing was changed.")
    return 0


def _backup_restore(args: argparse.Namespace) -> int:
    from foundation_model.services.storage import backup_restore, backup_verify, is_encrypted_backup

    home = _home(args)
    path = Path(args.file).expanduser()
    passphrase = _backup_passphrase(args, new=False) if path.is_file() and is_encrypted_backup(path) else None
    if args.dry_run:
        return _backup_preview(args, home, path, passphrase)
    check = backup_verify(path, passphrase=passphrase, work_dir=_backup_work_dir(home))
    if not args.yes:
        if not sys.stdin.isatty():
            raise PlatformError("restore replaces state files; add --yes to confirm")
        answer = input(f"Restore {check['files']} state files into {home.root}? Files it replaces are moved aside "
                       "first. Models are not touched. [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("nothing was changed")
            return 1
    result = backup_restore(home, path, passphrase=passphrase)
    record_change(home, "backup restore", file=str(path), restored=result["restored"])
    print(f"restored {result['restored']} files" + (f"; the files they replaced are in {result['previous_files_moved_to']}"
                                                   if result["previous_files_moved_to"] else ""))
    print("restart the server to use them (sudo systemctl restart asble-server)")
    return 0


def build_storage(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "status", "What ASBLE_HOME holds, and the free disk space.", _storage_status, json_output=True)
    clean = _cmd(sub, group, "clean", "Remove what interrupted downloads left (.part files, .partial folders), "
                 "after a yes; installed models are never touched.", _storage_clean, json_output=True)
    clean.add_argument("--yes", action="store_true", help="remove without asking")
    manifest = _cmd(sub, group, "manifest", "Every installed model: source, revision, files, sizes, SHA-256.",
                    _storage_manifest, json_output=True)
    manifest.add_argument("--write", action="store_true", help="also save it as storage.json")
    verify = _cmd(sub, group, "verify", "Re-hash installed weights against their records.", _storage_verify,
                  json_output=True)
    verify.add_argument("name", nargs="?")


def build_backup(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    create = _cmd(sub, group, "create", "Back up settings, keys (hashes), usage, memory and conversations.",
                  _backup_create, json_output=True)
    create.add_argument("--include-credentials", action="store_true",
                        help="also provider tokens and remote keys (keep that backup safe)")
    create.add_argument("--to", help="folder for the backup (default ASBLE_HOME/backups)")
    create.add_argument("--keep", type=int, help="then remove all but the newest N backups in that folder")
    create.add_argument("--encrypt", action="store_true",
                        help="encrypt it with a passphrase (gpg, AES-256); typed twice, or from --passphrase-file")
    create.add_argument("--passphrase-file", metavar="FILE",
                        help="read the passphrase from the first line of FILE (it must be readable by you only)")
    create.add_argument("--passphrase-credential", metavar="NAME", help=argparse.SUPPRESS)  # systemd LoadCredential=
    _cmd(sub, group, "list", "Backups in ASBLE_HOME/backups.", _backup_list, json_output=True)
    new_passphrase = _cmd(sub, group, "new-passphrase", "Write a new random passphrase to a new file, readable by you "
                          "only, for encrypted backups.", _backup_new_passphrase)
    new_passphrase.add_argument("file")
    timer = _cmd(sub, group, "timer", "A systemd timer that backs up each night (prints the units, or writes them).",
                 _backup_timer)
    timer.add_argument("--launcher", default="/usr/local/bin/asble")
    timer.add_argument("--user", default="asble")
    timer.add_argument("--at", default="03:30", help="the machine's local time, 24-hour HH:MM (default 03:30)")
    timer.add_argument("--keep", type=int, default=14, help="how many backups to keep (default 14)")
    timer.add_argument("--write", metavar="FOLDER", help="write the two files there, such as /etc/systemd/system")
    timer.add_argument("--force", action="store_true", help="replace a different unit of the same name")
    timer.add_argument("--encrypt", action="store_true", help="encrypt each backup with the passphrase in "
                       "--passphrase-file, which systemd hands to the backup as a credential")
    timer.add_argument("--passphrase-file", metavar="FILE",
                       help="the passphrase for --encrypt (default /etc/asble/backup-passphrase)")
    verify = _cmd(sub, group, "verify", "Check a backup's SHA-256 and contents.", _backup_verify, json_output=True)
    verify.add_argument("file")
    verify.add_argument("--passphrase-file", metavar="FILE", help="the passphrase of an encrypted backup")
    restore = _cmd(sub, group, "restore", "Put a backup's files back (replaced files are moved aside).",
                   _backup_restore, json_output=True)
    restore.add_argument("file")
    restore.add_argument("--yes", action="store_true")
    restore.add_argument("--dry-run", action="store_true",
                         help="list the files a restore would write or replace, and change nothing")
    restore.add_argument("--passphrase-file", metavar="FILE", help="the passphrase of an encrypted backup")


# ======================================================================================== I TRAINING
def _train_status(args: argparse.Namespace) -> int:
    from foundation_model.services.training_status import training_status

    data = training_status()
    if args.json:
        _json(data)
        return 0
    lock = data["lock"]
    print(lock["message"] if lock["locked"] else "training flags are set; a run still needs an approval record")
    rows = [[r["run_id"], r["state"], r.get("stage", ""), r.get("steps_completed", ""),
             _num(r.get("best_eval_loss")), r.get("stopped_because", ""),
             "approved" if as_dict(r.get("approval")).get("approved") else "no approval file"] for r in data["runs"]]
    if rows:
        print("\n" + _table(rows, ["run", "state", "stage", "steps", "best eval loss", "stopped because", "approval"]))
    print(f"\nactive runs: {', '.join(data['active_runs']) or 'none'}. {data['note']}.")
    return 0


def _find_run(run_id: str) -> Path:
    from foundation_model.services.training_status import find_run_dirs

    for path in find_run_dirs():
        if path.name == run_id:
            return path
    raise PlatformError(f"no run {run_id!r} (asble train status lists them)")


def _train_logs(args: argparse.Namespace) -> int:
    from foundation_model.services.training_status import run_metrics

    rows = run_metrics(_find_run(args.run), last=args.lines)
    if args.json:
        _json(rows)
        return 0
    for row in rows:
        print(" ".join(f"{k}={row[k]:.4g}" if isinstance(row[k], float) else f"{k}={row[k]}" for k in row
                       if k in ("step", "loss", "eval_loss", "lr", "tokens_per_second", "grad_norm", "kind", "event")))
    return 0


def _train_monitor(args: argparse.Namespace) -> int:
    from foundation_model.services.training_status import run_metrics, run_report

    path = _find_run(args.run)
    seen = 0
    try:
        while True:
            rows = run_metrics(path)
            for row in rows[seen:]:
                print(json.dumps(row, default=str), flush=True)
            seen = len(rows)
            if run_report(path)["state"] != "active" or args.once:
                print(f"({path.name} is {run_report(path)['state']}; nothing more will be written)")
                return 0
            time.sleep(max(2.0, args.interval))
    except KeyboardInterrupt:
        return 0


def _report_document(run_id: str) -> Path | None:
    """The run's report in docs/ (RUN_004_REPORT.md for run-004-...), if there is one."""
    docs = Path(__file__).resolve().parents[3] / "docs"
    number = "".join(c for c in run_id.split("-")[1] if c.isdigit()) if "-" in run_id else ""
    doc = docs / f"RUN_{number.zfill(3)}_REPORT.md" if number else None
    return doc if doc is not None and doc.is_file() else None


def _result_figure(figure: dict[str, Any] | None, kind: str) -> str:
    if not figure:
        return "not measured"
    if kind == "nll":
        return f"{figure['nll_per_token']:.4f}"
    return f"{figure['correct']}/{figure['n']} {100 * figure['accuracy']:.1f}%"


def _result_change(row: dict[str, Any]) -> str:
    if "change_points" in row:
        return f"{row['change_points']:+.1f} points"
    if "change_relative" in row:
        return f"{100 * row['change_relative']:+.1f}%"
    return ""


def _train_compare(args: argparse.Namespace) -> int:
    from foundation_model.services.run_results import load_measurements, report_dirs, run_results
    from foundation_model.services.training_status import run_report, training_status

    reports = [run_report(_find_run(r)) for r in args.runs] if args.runs else training_status()["runs"]
    measurements = load_measurements(report_dirs([Path(r["path"]) for r in reports]))
    for report in reports:
        report["results"] = run_results(report, measurements)
        doc = _report_document(report["run_id"])
        if doc is not None:
            report["report_document"] = str(doc)
    if args.json:
        _json(reports)
        return 0
    rows = [[r["run_id"], r.get("stage"), r.get("steps_completed"), r.get("tokens_seen"), _num(r.get("best_eval_loss")),
             _num(r.get("last_loss")), _num(r.get("mean_tokens_per_second"), 1), r.get("best_checkpoint")]
            for r in reports]
    print(_table(rows, ["run", "stage", "steps", "tokens", "best eval loss", "last loss", "tokens/s", "best checkpoint"]))
    print("\nLosses are only comparable between runs on the same data and tokenizer (these figures are read from "
          "each run's own summary).")
    measured: list[list[Any]] = []
    for r in reports:
        results = r["results"]
        if not results["measurements"]:
            measured.append([r["run_id"], "", results.get("note", ""), "", "", ""])
        for i, row in enumerate(results["measurements"]):
            measured.append([r["run_id"] if i == 0 else "", results["checkpoint"] if i == 0 else "", row["measurement"],
                             _result_figure(row["result"], row["kind"]), _result_figure(row["before"], row["kind"]),
                             _result_change(row)])
    print("\n" + _table(measured, ["run", "checkpoint", "measurement", "result", "before", "change"]))
    for r in reports:
        for row in r["results"]["measurements"]:
            if row.get("note"):
                print(f"  {r['run_id']}, {row['measurement']}: {row['note']}")
    print("\nRead from the evaluation reports that name each run's checkpoint (artifacts/reports). \"before\" is the "
          "same measurement (same test file, settings and system prompt) of the model the run started from: its base "
          "model, or the step-0 checkpoint of a model trained from scratch (for a line marked \"int8 copy\" or \"int4 "
          "copy\", the same copy without the adapter). Drift is the base model's own held-out "
          "replies in nats per token: a rise means the run moved away from them. Claims a model makes about itself "
          "are counted by hand, in the run's report document:")
    for r in reports:
        if r.get("report_document"):
            print(f"  {r['run_id']}: {r['report_document']}")
    return 0


def _train_report(args: argparse.Namespace) -> int:
    from foundation_model.services.training_status import run_report

    report = run_report(_find_run(args.run))
    doc = _report_document(args.run)
    if doc is not None:
        report["report_document"] = str(doc)
    _json(report)
    return 0


def _train_start(args: argparse.Namespace) -> int:
    from foundation_model.services.training_status import LOCKED_MESSAGE

    print(LOCKED_MESSAGE)
    print("Training is never started from here. An approved run needs the owner's signed approval record for that "
          "exact run and configuration, and is started with fm train (docs/TRAINING_GUIDE.md).")
    return 3


def build_train(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "status", "The training lock, the runs on disk, their approvals and results.", _train_status,
         json_output=True)
    monitor = _cmd(sub, group, "monitor", "Follow a run's metrics as they are written (read-only).", _train_monitor)
    monitor.add_argument("run")
    monitor.add_argument("--interval", type=float, default=10.0)
    monitor.add_argument("--once", action="store_true")
    logs = _cmd(sub, group, "logs", "A run's last metrics.", _train_logs, json_output=True)
    logs.add_argument("run")
    logs.add_argument("-n", "--lines", type=int, default=20)
    compare = _cmd(sub, group, "compare", "Runs side by side: their summaries and measured results.", _train_compare,
                   json_output=True)
    compare.add_argument("runs", nargs="*")
    report = _cmd(sub, group, "report", "One run's summary (and its report document).", _train_report)
    report.add_argument("run")
    _cmd(sub, group, "start", "Refuses: training is locked (see docs/TRAINING_GUIDE.md).", _train_start)


# ======================================================================================== K CHECKPOINTS
def _checkpoints_list(args: argparse.Namespace) -> int:
    from foundation_model.services.training_status import find_run_dirs
    from foundation_model.training.checkpoint_manager import list_checkpoints
    from foundation_model.training.checkpointing import read_progress, roles_of

    rows = []
    for run in find_run_dirs():
        for item in list_checkpoints(run):
            rows.append({"run": run.name, **{k: v for k, v in item.items() if k != "path"}})
        for adapter in sorted((run / "checkpoints").glob("step_*/adapter_config.json")):
            folder = adapter.parent
            row: dict[str, Any] = {"run": run.name, "name": folder.name, "kind": "LoRA adapter",
                                   "roles": roles_of(run, folder.name),
                                   "size_mib": round(sum(p.stat().st_size for p in folder.iterdir()) / 2**20, 2)}
            if (folder / "training_progress.json").is_file():
                with contextlib.suppress(OSError, ValueError, TypeError):
                    progress = read_progress(folder)
                    row.update(step=progress.step, eval_loss=progress.eval_loss, last_loss=progress.last_loss)
            rows.append(row)
    if args.json:
        _json(rows)
        return 0
    unique = {(r["run"], r["name"]): r for r in rows}
    print(_table([[r["run"], r["name"], r.get("kind", "full model"), ",".join(r.get("roles") or []), r.get("step", ""),
                   _num(r.get("eval_loss")), r.get("size_mib")] for r in unique.values()],
                 ["run", "checkpoint", "kind", "role", "step", "eval loss", "MiB"]))
    return 0


def _checkpoints_verify(args: argparse.Namespace) -> int:
    from foundation_model.training.checkpoint_manager import validate_checkpoint

    path = Path(args.path).expanduser()
    if (path / "adapter_config.json").is_file():
        from foundation_model.app.catalog import CATALOG
        from foundation_model.services.storage import file_sha256

        pinned = {f.sha256 for entry in CATALOG if entry.adapter for f in entry.adapter.files}
        result: dict[str, Any] = {"path": str(path), "kind": "LoRA adapter", "files": {}}
        for name in ("adapter.safetensors", "adapter_config.json"):
            file = path / name
            if not file.is_file():
                result["files"][name] = "missing"
                continue
            digest = file_sha256(file)
            result["files"][name] = {"sha256": digest, "bytes": file.stat().st_size,
                                     "is_a_published_adapter_file": digest in pinned}
        result["ok"] = all(isinstance(v, dict) for v in result["files"].values())
    else:
        result = validate_checkpoint(path)
    _json(result)
    return 0 if result.get("ok") else 1


def build_checkpoints(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "list", "Checkpoints of the training runs on disk.", _checkpoints_list, json_output=True)
    verify = _cmd(sub, group, "verify", "Check a checkpoint: hashes, metadata, a test forward pass.",
                  _checkpoints_verify)
    verify.add_argument("path")


# ======================================================================================== L CONVERSATIONS
def _conv_store(args: argparse.Namespace) -> Any:
    from foundation_model.services.sessions import ConversationStore

    return ConversationStore(_home(args))


def _conv_list(args: argparse.Namespace) -> int:
    rows = _conv_store(args).list(args.limit, tag=args.tag)
    if args.json:
        _json(rows)
        return 0
    if not rows:
        print(f"no saved conversation has the tag {args.tag} (asble conversations tag ID TAG gives one)" if args.tag
              else "no saved conversations (asble remote chat saves them)")
        return 0
    tagged = any(r["tags"] for r in rows)
    imported = any(r.get("imported") for r in rows)
    print(_table([[r["id"], r["updated_at"], r["server"], r["messages"], r["title"]]
                  + ([", ".join(r["tags"])] if tagged else []) + (["yes" if r.get("imported") else ""] if imported
                                                                   else []) for r in rows],
                 ["id", "updated", "server", "messages", "title"] + (["tags"] if tagged else [])
                 + (["imported"] if imported else [])))
    print("\nasble remote chat --resume lists them by number and continues the one you choose; asble conversations "
          "search WORDS finds one by what was said.")
    return 0


def _conv_search(args: argparse.Namespace) -> int:
    rows = _conv_store(args).search(args.words, tag=args.tag, limit=args.limit)
    if args.json:
        _json(rows)
        return 0
    if not rows:
        print("no saved conversation holds all of that" + (f" and has the tag {args.tag}" if args.tag else "")
              + " (case does not matter; quotes keep a phrase together)")
        return 0
    for row in rows:
        place = row["where"] if row["message"] is None else f"{row['where']}, message {row['message']}"
        print(f"{row['id']}  {row['updated_at']}  {row['title']}  ({_matches(row['matches'])})")
        print(f"    {place}: {row['snippet']}")
    print("\nasble conversations show ID prints one; asble remote chat --resume ID continues it.")
    return 0


def _matches(count: int) -> str:
    return f"{count} match" if count == 1 else f"{count} matches"


def _conv_title(args: argparse.Namespace) -> int:
    store = _conv_store(args)
    if not args.title:
        print(store.get(args.id).title)
        return 0
    conversation = store.set_title(args.id, " ".join(args.title))
    print(f"{conversation.id} is now titled: {conversation.title}")
    return 0


def _conv_tag(args: argparse.Namespace) -> int:
    conversation = _conv_store(args).tag(args.id, args.tags, remove=args.remove)
    print(f"tags of {conversation.id}: {', '.join(conversation.tags) if conversation.tags else '(none)'}")
    return 0


def _conv_show(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    conversation = _conv_store(args).get(args.id)
    if args.json:
        _json(asdict(conversation))
    else:
        print(conversation.markdown(), end="")
    return 0


def _conv_export(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from foundation_model.services.paths import write_json

    if args.all:
        if args.format:
            raise PlatformError("--all writes one zip archive; --format is for one conversation")
        return _export_everything(args)
    if not args.id:
        raise PlatformError("name a conversation (asble conversations list), or use --all for every conversation "
                            "and your settings in one archive")
    conversation = _conv_store(args).get(args.id)
    kind = args.format or ("json" if args.output and args.output.lower().endswith(".json") else "md")
    target = Path(args.output).expanduser() if args.output else Path(f"{conversation.id}.{kind}")
    if kind == "json":  # as Asble saves it, readable only by you: asble conversations import takes it
        write_json(target, asdict(conversation), private=True)
    else:
        target.write_text(conversation.markdown(), encoding="utf-8")
    if args.json:
        _json({"path": str(target), "id": conversation.id, "format": kind})
    else:
        print(f"wrote {target}")
    return 0


def _export_everything(args: argparse.Namespace) -> int:
    from foundation_model.services.export import counted, export_user_data

    if args.id:
        raise PlatformError("--all exports every conversation: leave out the id")
    summary = export_user_data(_home(args), Path(args.output).expanduser() if args.output else Path.cwd())
    if args.json:
        _json(summary)
        return 0
    counts = summary["counts"]
    print(f"wrote {summary['path']} ({counted(summary['files'], 'file')}, {_size(summary['bytes'])}): "
          f"{counted(counts['conversations'], 'conversation')} (each as JSON and as Markdown), "
          f"{counted(counts['settings'], 'settings file')}, {counted(counts['memory'], 'memory file')}, "
          f"{counted(counts['history'], 'history file')}")
    print(f"SHA-256 {summary['sha256']}")
    if summary["unreadable_conversations"]:
        print("could not be read, so only their JSON is in it: " + ", ".join(summary["unreadable_conversations"]))
    print("Not in it: " + "; ".join(summary["not_included"]) + ". The conversations are as you wrote them: keep the "
          "file private.")
    return 0


def _conv_import(args: argparse.Namespace) -> int:
    from foundation_model.services.conversation_import import import_file, left_out_words
    from foundation_model.services.export import counted

    outcome = import_file(_conv_store(args), Path(args.file), dry_run=args.dry_run)
    if args.json:
        _json(outcome.as_dict())
        return 1 if outcome.refused else 0
    verb = "would import" if args.dry_run else "imported"
    for row in outcome.imported:
        note = f" (a different conversation {row['id_in_file']} is already here)" if "id_in_file" in row else ""
        mark = ", private" if row["private"] else ""
        named = f"{row['id_in_file']} as {row['id']}" if "id_in_file" in row else row["id"]
        print(f"{verb} {named} \"{row['title']}\" ({counted(row['messages'], 'message')}{mark}){note}")
    for row in outcome.already_here:
        print(f"already here, not imported again: {row['id']} \"{row['title']}\"")
    for row in outcome.refused:
        print(f"not imported: {row['from']}: {row['reason']}", file=sys.stderr)
    left = left_out_words(outcome.left_out)
    if left:
        print(("Would leave out: " if args.dry_run else "Left out: ") + left + ".")
    if outcome.archive:
        if not (outcome.imported or outcome.already_here or outcome.refused):
            print("the archive holds no conversations")
        print("Only the archive's conversations are imported; its settings, memory documents and history stay in it.")
    if outcome.imported:
        print("When you continue one (asble remote chat --resume ID), its earlier questions and answers go to the "
              "model again with each message: continue one only if you trust where the file came from."
              + (" Nothing was written (--dry-run)." if args.dry_run else ""))
    return 1 if outcome.refused else 0


def _conv_keep(args: argparse.Namespace) -> int:
    from foundation_model.services.export import counted
    from foundation_model.services.sessions import MAX_KEEP_DAYS, keep_days, set_keep_days

    home = _home(args)
    if args.days is None:
        days = keep_days(home)
    else:
        text = args.days.strip().lower()
        if text in ("off", "0", "never"):
            days = None
        elif text.isdigit():
            days = int(text)
        else:
            raise PlatformError(f"give a number of days (1 to {MAX_KEEP_DAYS}), or off")
        set_keep_days(home, days)
    old = _conv_store(args).older_than(days) if days else []
    if args.json:
        _json({"keep_days": days, "older_now": [row["id"] for row in old]})
        return 0
    if days is None:
        print("Conversations are kept until you delete them: the automatic clean-up is off." +
              ("" if args.days is not None else " To turn it on: asble conversations keep 90 (days)."))
        return 0
    print(f"Conversations not saved for {days} days are deleted when asble remote chat starts (the one it continues "
          "is kept). asble conversations keep off turns this off.")
    if old:
        print(f"{counted(len(old), 'saved conversation')} {'is' if len(old) == 1 else 'are'} that old already: asble "
              "conversations clean --dry-run lists them, asble conversations clean deletes them now. To keep a copy, "
              "first: asble conversations export --all")
    return 0


def _conv_clean(args: argparse.Namespace) -> int:
    from foundation_model.services.sessions import MAX_KEEP_DAYS, keep_days

    home = _home(args)
    days = args.older_than if args.older_than is not None else keep_days(home)
    if days is None:
        raise PlatformError("no age is set: asble conversations keep DAYS sets one, or use --older-than DAYS once")
    if not 1 <= days <= MAX_KEEP_DAYS:
        raise PlatformError(f"--older-than is 1 to {MAX_KEEP_DAYS} days")
    store = _conv_store(args)
    old = store.older_than(days)
    removed = store.clean(days) if old and args.yes and not args.dry_run else []
    if args.json:
        _json({"days": days, "older": old, "deleted": [row["id"] for row in removed]})
        return 0
    if not old:
        print(f"No conversation has gone {days} days without being saved.")
        return 0
    print(_table([[r["id"], str(r.get("updated_at") or "(unreadable)"), r.get("messages"),
                   "private" if r.get("private") else "", r.get("title") or ""] for r in old],
                 ["id", "saved", "messages", "", "title"]))
    if removed:
        print(f"Deleted the {len(removed)} conversation(s) above, not saved for {days} days or more.")
        return 0
    if args.dry_run:
        print(f"Nothing was deleted (--dry-run). These {len(old)} are not saved for {days} days or more.")
        return 0
    if not sys.stdin.isatty():
        print(f"Nothing was deleted. To delete the {len(old)} conversation(s) above, add --yes.")
        return 0
    if input(f"Delete the {len(old)} conversation(s) above? They cannot be brought back. [y/N] ").strip().lower() \
            not in ("y", "yes"):
        print("Nothing was deleted.")
        return 0
    removed = store.clean(days)
    print(f"Deleted {len(removed)} conversation(s).")
    return 0


def _conv_delete(args: argparse.Namespace) -> int:
    _conv_store(args).delete(args.id)
    print(f"deleted {args.id}")
    return 0


def build_conversations(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    listing = _cmd(sub, group, "list", "Saved conversations (on this computer).", _conv_list, json_output=True)
    listing.add_argument("--limit", type=int, default=50)
    listing.add_argument("--tag", help="only the conversations with this tag")
    search = _cmd(sub, group, "search", "Find saved conversations that hold all the words (in the title, your "
                  "messages or the answers; case does not matter, quotes keep a phrase). Runs on this computer.",
                  _conv_search, json_output=True)
    search.add_argument("words", nargs="+")
    search.add_argument("--tag", help="only the conversations with this tag")
    search.add_argument("--limit", type=int, default=20)
    title = _cmd(sub, group, "title", "Show a conversation's title, or give it one by hand (it then stays, "
                 "whatever the first question was).", _conv_title)
    title.add_argument("id")
    title.add_argument("title", nargs="*", help="the new title")
    tag = _cmd(sub, group, "tag", "Give a conversation tags (asble conversations list --tag TAG lists them).",
               _conv_tag)
    tag.add_argument("id")
    tag.add_argument("tags", nargs="+", metavar="TAG")
    tag.set_defaults(remove=False)
    untag = _cmd(sub, group, "untag", "Take tags off a conversation.", _conv_tag)
    untag.add_argument("id")
    untag.add_argument("tags", nargs="+", metavar="TAG")
    untag.set_defaults(remove=True)
    show = _cmd(sub, group, "show", "One conversation, with which model wrote each answer.", _conv_show,
                json_output=True)
    show.add_argument("id")
    export = _cmd(sub, group, "export", "Write a conversation as Markdown, or with --all every conversation and "
                  "your settings in one zip archive.", _conv_export, json_output=True)
    export.add_argument("id", nargs="?")
    export.add_argument("--all", action="store_true", help="every saved conversation, your settings, memory "
                        "documents and history, in one private zip archive (never keys, tokens or model weights)")
    export.add_argument("-o", "--output", help="the file to write (with --all: a .zip file, or a folder for a dated "
                        "name in it; default: this folder)")
    export.add_argument("--format", choices=["md", "json"], help="md: to read (the default, or json when the output "
                        "ends in .json); json: as Asble saves it, for asble conversations import")
    importing = _cmd(sub, group, "import", "Add conversations from a file: one exported with --format json, or the "
                     "archive of export --all (its conversations only). The file's text is not trusted: only "
                     "questions and answers are kept.", _conv_import, json_output=True)
    importing.add_argument("file", help="a conversation's .json file, or an export --all .zip archive")
    importing.add_argument("--dry-run", action="store_true", help="say what would be imported; write nothing")
    delete = _cmd(sub, group, "delete", "Delete a saved conversation.", _conv_delete)
    delete.add_argument("id")
    keep = _cmd(sub, group, "keep", "Delete conversations automatically once they have not been saved for DAYS "
                "days, when asble remote chat starts (off by default): show, set, or turn off.", _conv_keep,
                json_output=True)
    keep.add_argument("days", nargs="?", help="a number of days, or off")
    clean = _cmd(sub, group, "clean", "Delete now the conversations not saved for the days set with asble "
                 "conversations keep (or --older-than DAYS); asks first.", _conv_clean, json_output=True)
    clean.add_argument("--older-than", type=int, metavar="DAYS", help="this age instead of the one kept")
    clean.add_argument("--dry-run", action="store_true", help="list them; delete nothing")
    clean.add_argument("--yes", action="store_true", help="delete without asking")


# ======================================================================================== M TOOLS
def _tools_list(args: argparse.Namespace) -> int:
    from foundation_model.tools.builtin import default_registry

    rows = [{"name": t.name, "permission": t.permission, "description": t.description, "timeout_seconds":
             t.timeout_seconds} for t in default_registry()]
    if args.json:
        _json(rows)
    else:
        print(_table([[r["name"], r["permission"], r["description"]] for r in rows], ["tool", "permission", "what"]))
        print("\nA tool runs here only when you name it (asble tools run), or when a model asks for it in the chat "
              "(/tools on) and you say yes. The server's API returns a model's calls without running them. Generated "
              "code and shell commands are never run. asble tools log lists what ran.")
    return 0


def _tools_run(args: argparse.Namespace) -> int:
    from foundation_model.app.tools import audit_fields, result_decision
    from foundation_model.conversation.messages import ToolCall
    from foundation_model.services.audit import AuditLog
    from foundation_model.tools.builtin import default_registry
    from foundation_model.tools.dispatcher import ToolDispatcher
    from foundation_model.tools.permissions import ToolPolicy

    registry = default_registry()
    spec = registry.get(args.name)
    if spec.permission != "safe":
        raise PlatformError(f"{args.name} is a sensitive tool; it is not run from the command line")
    arguments = json.loads(args.arguments) if args.arguments else {}
    if not isinstance(arguments, dict):
        raise PlatformError("--args takes a JSON object, such as '{\"expression\": \"2+2\"}'")
    result = ToolDispatcher(registry, ToolPolicy.allow([args.name])).execute(ToolCall(name=args.name,
                                                                                       arguments=arguments))
    decision, reason = result_decision(result)
    try:
        AuditLog(_home(args).audit_dir).event("tool_call", **audit_fields(args.name, decision, source="command",
                                                                          result=result, reason=reason))
    except OSError as exc:
        print(f"warning: the audit log could not be written ({exc})", file=sys.stderr)
    print(result.content)
    return 0 if result.ok else 1


def _tools_log(args: argparse.Namespace) -> int:
    from foundation_model.services.audit import AuditLog

    entries = AuditLog(_home(args).audit_dir).search(kinds=["tool_call"], limit=args.lines) if args.lines > 0 else []
    if args.json:
        _json(entries)
        return 0
    if not entries:
        print("No tool calls are recorded (the chat records each call it asks about; asble tools run records too).")
        return 0

    def outcome(entry: dict[str, Any]) -> str:
        if entry.get("decision") == "ran" and "ok" in entry:
            return "worked" if entry.get("ok") else str(entry.get("error_type") or "failed")
        return str(entry.get("reason") or "")

    rows = [[e.get("ts", ""), e.get("source", ""), e.get("model") or "", e.get("tool") or "(no such tool)",
             e.get("decision", ""), outcome(e), e.get("elapsed_ms", "")] for e in entries]
    print(_table(rows, ["time", "from", "model", "tool", "decision", "outcome", "ms"]))
    print("\nEach entry names the tool and what was decided, never its arguments or its result.")
    return 0


def build_tools(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "list", "The built-in tools and their permission level.", _tools_list, json_output=True)
    run = _cmd(sub, group, "run", "Run one safe built-in tool yourself.", _tools_run)
    run.add_argument("name")
    run.add_argument("--args", dest="arguments", help="JSON object of arguments")
    log = _cmd(sub, group, "log", "The tool calls that ran, were declined or were refused (from the audit log).",
               _tools_log, json_output=True)
    log.add_argument("--lines", type=int, default=50, help="how many of the latest entries (default 50)")


# ---------------------------------------------------------------------------------- M coding workspaces
def _workspace_list(args: argparse.Namespace) -> int:
    from foundation_model.app.workspace import trusted_folders
    from foundation_model.app.workspace_commands import all_allowed

    folders = trusted_folders(_home(args).root)
    commands = all_allowed(_home(args).root)
    if args.json:
        rows: list[dict[str, Any]] = [{"folder": folder, "trusted_at": when} for folder, when in sorted(folders.items())]
        _json(rows if not getattr(args, "commands", False) else
              [{"folder": folder, "name": c.name, "argv": list(c.argv), "timeout": c.timeout,
                "keep_env": list(c.keep_env), "allowed_at": c.allowed_at, "sandbox": c.sandbox,
                "network": c.network, "read": list(c.read), "write": list(c.write)}
               for folder, named in commands.items() for c in named.values()])
        return 0
    if not folders:
        print("No trusted folders.  In coding mode (asble code FOLDER) every save asks first; "
              "asble workspace trust FOLDER lets new files be saved without asking.")
    else:
        print(_table([[folder, when] for folder, when in sorted(folders.items())], ["trusted folder", "since"]))
        print("\nIn these folders coding mode saves new files without asking; replacing a file always asks.")
    rows_text = [[folder, c.name, c.text(), f"{c.timeout} s", _sandbox_words(c)] for folder, named in commands.items()
                 for c in named.values()]
    if rows_text:
        print()
        print(_table(rows_text, ["folder", "command", "runs", "time limit", "sandbox"]))
        print("\nIn coding mode, /run NAME runs one of these in its folder, word for word, after your yes.")
    else:
        print("\nNo command is allowed: /run runs nothing.  asble workspace allow FOLDER NAME -- COMMAND allows one.")
    return 0


def _sandbox_words(command: Any) -> str:
    """How an allowed command runs, in a few words: "yes", "yes, + network, + 2 read", or "no"."""
    if not command.sandbox:
        return "no (--no-sandbox)"
    extra = [*(["network"] if command.network else []), *([f"{len(command.read)} read"] if command.read else []),
             *([f"{len(command.write)} write"] if command.write else [])]
    return "yes" + "".join(f", + {item}" for item in extra)


def _workspace_allow(args: argparse.Namespace) -> int:
    from foundation_model.app.workspace import Workspace
    from foundation_model.app.workspace_commands import allow, resolve_program, sandbox_plan
    from foundation_model.services import sandbox

    argv = list(args.command or [])
    try:
        root, command, replaced = allow(_home(args).root, args.folder, args.name, argv, timeout=args.timeout,
                                        keep_env=args.keep_env or [], sandbox=not args.no_sandbox,
                                        network=args.network, read=args.read or [], write=args.write or [])
    except ValueError as exc:  # CommandError, WorkspaceError
        raise PlatformError(str(exc)) from exc
    record_change(_home(args), "workspace allow", command=command.name, sandbox=command.sandbox,
                  network=command.network, read=len(command.read), write=len(command.write))
    print(f"{'replaced' if replaced else 'allowed'} {command.name} in {root}: {command.text()} "
          f"(at most {command.timeout} s)")
    workspace = Workspace.open(root)
    try:
        program = resolve_program(workspace, command.argv[0])
    except ValueError as exc:  # CommandError: allowed all the same; /run refuses it until it is there
        print(f"note: {exc} now; /run {command.name} refuses to start it until it is there")
    else:
        try:
            plan = sandbox_plan(workspace, command, program, home=_home(args).root)
        except ValueError as exc:  # CommandError: allowed, but /run refuses it as it stands
            print(f"note: /run {command.name} refuses to start it as it stands: {exc}")
        else:
            print(f"It starts {program} {plan.describe(root)}.")
    if command.sandbox and not sandbox.support().available:
        print("This computer cannot make a sandbox, so /run says before it asks that the command would run with "
              "your rights.")
    print("In coding mode (asble code FOLDER), /run " + command.name + " shows this command and runs it after your "
          "yes, word for word: neither the model nor the chat can run or change it.  Running a project's tests "
          "runs its code, including code the model wrote and you saved.  asble workspace disallow FOLDER NAME "
          "removes it.")
    return 0


def _workspace_disallow(args: argparse.Namespace) -> int:
    from foundation_model.app.workspace_commands import disallow

    if disallow(_home(args).root, args.folder, args.name):
        record_change(_home(args), "workspace disallow", command=args.name)
        print(f"{args.name} is no longer allowed in {args.folder}: /run cannot run it.")
    else:
        print(f"{args.name} was not allowed in {args.folder}; nothing changed.")
    return 0


def _workspace_trust(args: argparse.Namespace) -> int:
    from foundation_model.app.workspace import trust

    root = trust(_home(args).root, args.folder)
    print(f"trusted {root}: coding mode saves new files there without asking.  Replacing a file still shows the "
          "change and asks, and code runs only through /run: a command you allowed (asble workspace allow), "
          "after your yes.  asble workspace untrust undoes this.")
    return 0


def _workspace_untrust(args: argparse.Namespace) -> int:
    from foundation_model.app.workspace import untrust

    if untrust(_home(args).root, args.folder):
        print(f"{args.folder} is no longer trusted: every save asks first again.")
    else:
        print(f"{args.folder} was not trusted; nothing changed.")
    return 0


def build_workspace(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    listed = _cmd(sub, group, "list", "Folders you trusted for coding mode, and the commands /run may run.",
                  _workspace_list, json_output=True)
    listed.add_argument("--commands", action="store_true", help="with --json: the allowed commands")
    trust = _cmd(sub, group, "trust", "Let coding mode save new files in FOLDER without asking (replacing a file "
                 "always asks).", _workspace_trust)
    trust.add_argument("folder")
    untrust = _cmd(sub, group, "untrust", "Every save in FOLDER asks first again.", _workspace_untrust)
    untrust.add_argument("folder")
    allowed = _cmd(sub, group, "allow", "Allow a command that /run may run in FOLDER after your yes: asble "
                   "workspace allow FOLDER tests -- python -m pytest -q", _workspace_allow)
    allowed.add_argument("folder")
    allowed.add_argument("name", help="the name /run knows it by, such as tests")
    allowed.add_argument("--timeout", type=int, default=300, metavar="SECONDS",
                         help="stop it after this long (1 to 3600; default 300)")
    allowed.add_argument("--keep-env", action="append", metavar="NAME",
                         help="pass this environment variable on although its name looks like a credential")
    allowed.add_argument("--read", action="append", metavar="PATH",
                         help="in its sandbox it may also read this file or folder (and start programs in it)")
    allowed.add_argument("--write", action="append", metavar="PATH",
                         help="in its sandbox it may also change this file or folder")
    allowed.add_argument("--network", action="store_true", help="in its sandbox it may use the network")
    allowed.add_argument("--no-sandbox", action="store_true",
                         help="run it with your rights, able to read and change all your files, not in a sandbox")
    allowed.set_defaults(command=None)  # the words after --: see _COMMAND_AFTER_DASHES
    allowed.usage = ("%(prog)s [-h] [--timeout SECONDS] [--keep-env NAME] [--read PATH] [--write PATH] [--network] "
                     "[--no-sandbox] [--home HOME] FOLDER NAME -- PROGRAM [ARGUMENT ...]")
    allowed.epilog = ("Everything after -- is the command, word for word: no shell, so no pipes, wildcards or "
                      "variables.  Put asble's own options before the --.  On Linux the command runs in a sandbox: "
                      "it can change only FOLDER and a temporary folder of its own, read the system's programs and "
                      "its program's own installation, and has no network; --read, --write and --network give it "
                      "more.  Elsewhere, or with --no-sandbox, it runs with your rights.")
    disallowed = _cmd(sub, group, "disallow", "/run can no longer run the command NAME in FOLDER.",
                      _workspace_disallow)
    disallowed.add_argument("folder")
    disallowed.add_argument("name")


# ======================================================================================== N MEMORY
def _memory(args: argparse.Namespace) -> Any:
    from foundation_model.services.memory import DocumentMemory

    return DocumentMemory(_home(args))


def _memory_add(args: argparse.Namespace) -> int:
    added = _memory(args).add(args.paths)
    for doc in added:
        print(f"added {doc['source']} ({doc['passages']} passage{'' if doc['passages'] == 1 else 's'})")
    if not added:
        print("those files hold no text, so nothing was added")
    return 0


def _memory_refresh(args: argparse.Namespace) -> int:
    report = _memory(args).refresh(forget_missing=args.forget_missing)
    if args.json:
        _json(report)
        return 1 if report["failed"] else 0
    for file in report["updated"]:
        print(f"read again, it changed: {file}")
    if report["unchanged"]:
        print(f"{report['unchanged']} file(s) unchanged")
    for file in report["missing"]:
        print(f"removed, the file is gone: {file}" if args.forget_missing else
              f"not found, so its text stays in memory as it was: {file}")
    if report["missing"] and not args.forget_missing:
        print("(asble memory refresh --forget-missing removes them; asble memory forget NAME removes one)")
    for item in report["failed"]:
        print(f"not read again, it keeps the text read before: {item['error']}", file=sys.stderr)
    if not any(report[key] for key in ("updated", "unchanged", "missing", "failed")):
        print("memory is empty: asble memory add FILES")
    return 1 if report["failed"] else 0


def _memory_list(args: argparse.Namespace) -> int:
    docs = _memory(args).documents()
    if args.json:
        _json(docs)
    else:
        print(_table([[d["doc_id"], d["source"], d["passages"], d["added_at"]] for d in docs],
                     ["id", "source", "passages", "added"]) if docs else "memory is empty: asble memory add FILES")
    return 0


def _memory_search(args: argparse.Namespace) -> int:
    memory = _memory(args)
    _refresh_memory(memory)
    hits = memory.search(" ".join(args.query), args.k, documents=memory.choose(args.doc) if args.doc else None)
    if args.json:
        _json(hits)
        return 0
    for hit in hits:
        print(f"[{hit['rank']}] {hit['source']} (score {hit['score']:.2f})\n    {hit['text'][:300].strip()}\n")
    if not hits:
        print("no passage shares words with that (BM25 word search)")
    return 0


def _memory_forget(args: argparse.Namespace) -> int:
    if not args.all and not args.id:
        raise PlatformError("name a file, a file name or a document id (asble memory list), or --all")
    count = _memory(args).forget(None if args.all else args.id)
    print(f"removed {count} document(s) from memory")
    return 0


def build_memory(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    add = _cmd(sub, group, "add", "Add local text, Markdown or JSONL files (folders are read recursively).",
               _memory_add)
    add.add_argument("paths", nargs="+")
    _cmd(sub, group, "list", "Documents in memory.", _memory_list, json_output=True)
    refresh = _cmd(sub, group, "refresh", "Read again the files that changed since they were added, and list "
                   "files that are gone (searches and questions with --memory read changed files themselves).",
                   _memory_refresh, json_output=True)
    refresh.add_argument("--forget-missing", action="store_true",
                         help="also remove the documents of files that are gone")
    search = _cmd(sub, group, "search", "Find passages (BM25 word search).", _memory_search, json_output=True)
    search.add_argument("query", nargs="+")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--doc", action="append", metavar="NAME",
                        help="search only this document: a file name, a path or an id; give it again for more")
    forget = _cmd(sub, group, "forget", "Remove a document, or everything with --all.", _memory_forget)
    forget.add_argument("id", nargs="?")
    forget.add_argument("--all", action="store_true")


# ======================================================================================== C VPS, Q SECURITY
def _vps_audit(args: argparse.Namespace) -> int:
    from foundation_model.services.vps import audit_vps

    report = audit_vps(_home(args))
    if args.json:
        _json(report)
        return 0
    machine = as_dict(report["machine"])
    print(f"{as_dict(machine.get('cpu')).get('cores')} cores, {_size(as_dict(machine.get('memory')).get('available_bytes'))}"
          f" free of {_size(as_dict(machine.get('memory')).get('total_bytes'))}; disk "
          f"{_size(as_dict(report['storage']['disk']).get('free_bytes'))} free")
    print("\n" + _table([[r["protocol"], r["port"], r["address"], r["reachable_from"], r["process"]]
                         for r in report["listening"]], ["proto", "port", "address", "reachable from", "process"]))
    for label, key in (("firewall (ufw)", "firewall"), ("asble-server", "asble_service"), ("docker", "docker")):
        item = as_dict(report[key])
        print(f"\n{label}: " + (item.get("output", "") or item.get("error", "") if item.get("available") else
                                 "not installed or not visible"))
    updates = as_dict(report["security_updates"])
    print(f"\nsecurity updates: {updates.get('status')} ({updates.get('detail')})")
    clock = as_dict(report.get("clock"))
    print(f"clock: {clock.get('status')} ({clock.get('detail')}"
          + (f"; read from {clock['source']}" if clock.get("source") else "") + ")")
    for finding in report["findings"]:
        print(f"\n! {finding}")
    print(f"\n{report['note']}")
    return 0


def _security_audit(args: argparse.Namespace) -> int:
    from foundation_model.services.security import audit

    results = audit(_home(args))
    if args.json:
        _json(results)
    else:
        marks = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
        for r in results:
            print(f"{marks[r['status']]}  {r['check']:<24} {r['detail']}" + (f"\n      fix: {r['fix']}" if r["fix"] else ""))
    return 1 if any(r["status"] == "fail" for r in results) else 0


def _security_deps(args: argparse.Namespace) -> int:
    from foundation_model.services.depaudit import audit_packages, installed_packages, parse_package

    if not 0 < args.timeout <= 120:
        raise PlatformError("--timeout must be above 0 and at most 120 seconds")
    local: list[tuple[str, str]] = []
    if args.package:
        packages = [parse_package(spec) for spec in args.package]
    else:
        packages, local = installed_packages()
    if not args.json:
        print(f"Asking PyPI about {len(packages)} package(s); only their names and versions are sent.",
              file=sys.stderr)
    report = audit_packages(packages, local=local, ignore=args.ignore or (), timeout=args.timeout)
    if args.json:
        _json(report.to_dict())
        return report.exit_code()
    for package in report.vulnerable:
        print(f"VULNERABLE   {package['name']} {package['version']}")
        for advisory in package["vulnerabilities"]:
            fixed = ", ".join(advisory["fixed_in"]) or "no fixed version listed"
            print(f"    {', '.join([advisory['id'], *advisory['aliases'][:3]])}: fixed in {fixed}")
            if advisory["summary"]:
                print(f"      {advisory['summary']}")
            if advisory["link"]:
                print(f"      {advisory['link']}")
    for error in report.errors:
        print(f"NOT CHECKED  {error['name']} {error['version']}: {error['error']}")
    found = (f"{report.advisories} known advisory(ies) in {len(report.vulnerable)} package(s)" if report.vulnerable
             else "no known vulnerabilities")
    notes = [text for count, text in (
        (len(report.not_on_pypi), f"{len(report.not_on_pypi)} not on PyPI"),
        (len(report.local), f"{len(report.local)} installed from a folder, file or URL, not from PyPI, and not "
                            "looked up (" + ", ".join(p["name"] for p in report.local) + ")"),
        (len(report.ignored), f"{len(report.ignored)} advisory(ies) left out with --ignore"),
        (len(report.errors), f"{len(report.errors)} could not be checked")) if count]
    print(f"{report.checked} package(s) checked against PyPI: {found}" + ("; " + "; ".join(notes) if notes else ""))
    if report.vulnerable:
        print("Upgrade each one to a fixed version (pip install --upgrade 'NAME>=VERSION'), or, if an advisory "
              "does not apply here, leave it out with --ignore ID.")
    return report.exit_code()


def _vps_screen(args: argparse.Namespace) -> Any:
    from foundation_model.app.screen import make_screen

    return make_screen(plain=bool(getattr(args, "plain", False)), theme=getattr(args, "theme", None))


def _vps_setup(args: argparse.Namespace) -> int:
    from foundation_model.app.vps_flow import SetupOptions, run_vps_setup

    options = SetupOptions(address=args.address, user=args.user, ssh_port=args.ssh_port, profile=args.profile,
                           server_port=args.server_port, name=args.name, prefix=args.prefix, bin_dir=args.bin_dir,
                           assume_yes=args.yes, test=not args.no_test)
    return run_vps_setup(_vps_screen(args), _home(args), options)


def _vps_tunnel(args: argparse.Namespace) -> int:
    from foundation_model.app.vps_flow import run_vps_tunnel

    return run_vps_tunnel(_vps_screen(args), _home(args), args.name, local_port=args.port)


def build_vps(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "audit", "Read-only: listening ports, firewall, services, containers, memory, disk.",
         _vps_audit, json_output=True)
    setup = _cmd(sub, group, "setup", "From your own computer: set up Asble on a Linux server over SSH (look, show "
                 "the plan, ask, install, then test), and chat with it from here through an SSH tunnel.", _vps_setup)
    setup.add_argument("address", help="the server's IP address or host name, or USER@ADDRESS")
    setup.add_argument("--user", help="the user to log in as (default: root, or the USER@ part of the address)")
    setup.add_argument("--ssh-port", type=int, default=22, help="the server's SSH port (default 22)")
    setup.add_argument("--profile", choices=("light", "pro", "max"),
                       help="which model the server runs (default: pro if it fits in the memory free now, else light; "
                            "an update keeps the profile the server uses)")
    setup.add_argument("--server-port", type=int, help="the Asble server's port on the server, on 127.0.0.1 only "
                                                       "(default 8000, or the next free one)")
    setup.add_argument("--name", default="vps", help="the name for the server on this computer (default vps)")
    setup.add_argument("--prefix", default="/opt/asble", help="where Asble goes on the server (default /opt/asble)")
    setup.add_argument("--bin-dir", default="/usr/local/bin", help="where the asble command goes on the server")
    setup.add_argument("--yes", action="store_true", help="set up without asking (the plan is still shown)")
    setup.add_argument("--no-test", action="store_true", help="skip the test question at the end")
    setup.add_argument("--plain", action="store_true", help="plain text output, no colours or panels")
    setup.add_argument("--theme", choices=("default", "light", "high-contrast"), help="the colours")
    tunnel = _cmd(sub, group, "tunnel", "Keep the SSH tunnel to a server set up by asble vps setup open, for the "
                  "browser chat, until Ctrl-C (asble remote ... opens it by itself).", _vps_tunnel)
    tunnel.add_argument("name", nargs="?", help="the server's name on this computer (default: the selected one)")
    tunnel.add_argument("--port", type=int, help="the port on this computer (default 8000, or a free one)")
    tunnel.add_argument("--plain", action="store_true", help="plain text output, no colours or panels")
    tunnel.add_argument("--theme", choices=("default", "light", "high-contrast"), help="the colours")


# ======================================================================================== C UPDATE
def _update(args: argparse.Namespace) -> int:
    from foundation_model.services import update as updates

    if args.json and not args.check:
        raise PlatformError("--json shows the plan only: add --check")
    inst = updates.find_installation(args.prefix, args.bin_dir)
    updates.require_write_access(inst)
    if args.reinstall:
        plan = updates.plan_reinstall(inst)
    elif args.rollback:
        plan = updates.plan_rollback(inst)
    else:
        plan = updates.plan_update(inst, timeout=args.timeout)
    if args.json:
        _json(plan.to_dict())
        return 0
    print(updates.describe(plan))
    if args.check or plan.up_to_date:
        return 0
    updates.require_model(inst)
    if not args.yes:
        question = {"update": f"Update Asble from {plan.current[:12]} to {plan.target[:12]}?",
                    "rollback": f"Go from {plan.current[:12]} to {plan.target[:12]}?",
                    "reinstall": f"Run the installer again for {plan.current[:12]}?"}[plan.action]
        if not sys.stdin.isatty():
            raise PlatformError("add --yes to go ahead without the question; nothing was changed")
        if input(f"{question} [y/N] ").strip().lower() not in ("y", "yes"):
            print("nothing was changed")
            return 1
    code = updates.apply(plan, skip_test=args.skip_test)
    if code != 0:
        moved = "" if plan.action == "reinstall" else f"; the code in {inst.src} is now {plan.target[:12]}"
        back = "" if plan.action == "reinstall" else "; to go back instead: sudo asble update --rollback"
        print(f"asble update: the installer stopped (exit {code}){moved}.  When the cause is fixed (its last lines "
              f"above say what it was), run: sudo asble update --reinstall{back}", file=sys.stderr)
        return code
    print({"update": f"updated from {plan.current[:12]} to {plan.target[:12]} (sudo asble update --rollback goes back)",
           "rollback": f"now at {plan.target[:12]}; sudo asble update --rollback returns to {plan.current[:12]}, and "
                       "sudo asble update goes to the newest version",
           "reinstall": f"installed {plan.current[:12]} again"}[plan.action])
    return 0


def build_update(parser: argparse.ArgumentParser, group: Group) -> None:
    parser.description = (f"{group.letter}  {group.title}: download the newest version of the code from where it was "
                          "installed from, show what changes, and install it after you agree.  Models, adapters, "
                          "settings, API keys and conversations are kept.  Run it as root: sudo asble update")
    parser.set_defaults(func=_update)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rollback", action="store_true",
                        help="go back to the code from before the last update (doing it again goes forward)")
    action.add_argument("--reinstall", action="store_true",
                        help="run the installer again for the installed code (after an update whose installer stopped)")
    parser.add_argument("--check", action="store_true", help="show what would change, and change nothing")
    parser.add_argument("--yes", action="store_true", help="go ahead without the question")
    parser.add_argument("--skip-test", action="store_true", help="no test question after installing")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="seconds to download the newest version (default 120)")
    parser.add_argument("--prefix", help="where the installer put Asble (default: where this program runs from)")
    parser.add_argument("--bin-dir", help="where its asble command is (default: found on PATH)")
    parser.add_argument("--json", action="store_true", help="with --check: what would change, as JSON")


def build_security(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "audit", "Check settings, keys, file permissions, routing and plugins (changes nothing).",
         _security_audit, json_output=True)
    deps = _cmd(sub, group, "deps", "Look up the installed Python packages in PyPI's list of known vulnerabilities "
                "(sends only package names and versions to pypi.org).", _security_deps, json_output=True)
    deps.add_argument("--package", action="append", metavar="NAME==VERSION",
                      help="check this release instead of the installed packages (repeatable)")
    deps.add_argument("--ignore", action="append", metavar="ID",
                      help="leave out an advisory (its id or an alias, such as a CVE) that does not apply (repeatable)")
    deps.add_argument("--timeout", type=float, default=15.0, help="seconds per request (default 15)")


# ======================================================================================== P API
def _api_app(home: Home) -> Any:
    from foundation_model.services.api import PlatformSettings, ServerContext, create_server_app

    return create_server_app(ServerContext(home, PlatformSettings(preload=False)))


def _api_endpoints(args: argparse.Namespace) -> int:
    app = _api_app(_home(args))
    admin = {"/api/v1/server/providers", "/api/v1/server/audit", "/api/v1/server/models/load",
             "/api/v1/server/models/unload", "/api/v1/server/profile"}
    rows = []
    for route in app.routes:
        methods = sorted(getattr(route, "methods", None) or [])
        path = getattr(route, "path", "")
        if not methods or path.startswith(("/docs", "/openapi", "/redoc")):
            continue
        rows.append({"method": ",".join(m for m in methods if m != "HEAD"), "path": path,
                     "key": "none" if path == "/health" else ("admin" if path in admin else "chat")})
    if args.json:
        _json(rows)
    else:
        print(_table([[r["method"], r["path"], r["key"]] for r in rows], ["method", "path", "key scope"]))
    return 0


def _api_openapi(args: argparse.Namespace) -> int:
    _json(_api_app(_home(args)).openapi())
    return 0


def _api_example(args: argparse.Namespace) -> int:
    print("""# Any OpenAI-compatible client works; change only the base URL and the key.
export ASBLE_API_KEY=...   # from: asble server keys create NAME (shown once)

curl -s https://YOUR-SERVER/v1/chat/completions \\
  -H "Authorization: Bearer $ASBLE_API_KEY" -H "Content-Type: application/json" \\
  -d '{"model": "asble-pro", "messages": [{"role": "user", "content": "Hello"}]}'

# Python (pip install openai):
#   from openai import OpenAI
#   client = OpenAI(base_url="https://YOUR-SERVER/v1", api_key=os.environ["ASBLE_API_KEY"])
#   print(client.chat.completions.create(model="asble-pro", messages=[{"role": "user", "content": "Hello"}]))
#
# Every answer carries "asble": {"route": {...}} saying where it ran and which model wrote it.""")
    return 0


def build_api(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "endpoints", "The server's endpoints and the key scope each needs.", _api_endpoints,
         json_output=True)
    _cmd(sub, group, "openapi", "The OpenAPI schema of the server API (JSON).", _api_openapi)
    _cmd(sub, group, "example", "How to call the server with curl or the OpenAI Python client.", _api_example)


# ======================================================================================== T DEVELOPER
def _dev_paths(args: argparse.Namespace) -> int:
    home = _home(args)
    data = {"home": str(home.root), "models": str(home.store.models_dir), "server": str(home.server_dir),
            "credentials": str(home.credentials_dir), "cache": str(home.hub_cache_dir), "backups": str(home.backups_dir),
            "plugins": str(home.plugins_dir), "plugin_data": str(home.plugin_data_dir),
            "sessions": str(home.sessions_dir)}
    _json(data)
    return 0


def _dev_version(args: argparse.Namespace) -> int:
    import platform as _platform

    from foundation_model import __version__

    data = {"asble": __version__, "python": _platform.python_version(), "system": _platform.platform()}
    try:
        import torch

        data["torch"] = torch.__version__
    except ImportError:
        data["torch"] = "not installed"
    _json(data)
    return 0


def _dev_completion(args: argparse.Namespace) -> int:
    print(completion_script(args.shell), end="")
    return 0


def build_dev(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    completion = _cmd(sub, group, "completion", "Print a shell completion script.", _dev_completion)
    completion.add_argument("shell", choices=["bash", "zsh", "powershell"])
    _cmd(sub, group, "paths", "Where everything is kept.", _dev_paths)
    _cmd(sub, group, "version", "Versions of Asble, Python and PyTorch.", _dev_version)


def _plugins_list(args: argparse.Namespace) -> int:
    from foundation_model.services import sandbox
    from foundation_model.services.plugins import PluginManager

    rows = PluginManager(_home(args)).available()
    if args.json:
        _json(rows)
    elif not rows:
        print(f"no plugins in {_home(args).plugins_dir} (docs/PLUGIN_DEVELOPMENT.md)")
    else:
        runs = {True: "yes", False: "NO", None: ""}
        print(_table([[r["name"], r["status"], runs[r.get("sandbox")], r.get("asks_for") or "-", r.get("version", ""),
                       r.get("description", "")] for r in rows],
                     ["plugin", "status", "sandbox", "asks for", "version", "description"]))
        print(f"\nsandbox on this machine: {sandbox.support().describe()}")
    return 0


def _plugins_trust(args: argparse.Namespace) -> int:
    from foundation_model.services.plugins import PluginManager

    manager = PluginManager(_home(args))
    sandboxed = not args.no_sandbox
    print(manager.describe(args.name))
    print("\n".join(manager.access(args.name, sandboxed=sandboxed)))
    if not args.yes:
        if not sys.stdin.isatty():
            raise PlatformError("trusting a plugin lets its code run; add --yes after reading it")
        question = (f"Trust plugin {args.name} as it is now? It runs in its sandbox." if sandboxed else
                    f"Trust plugin {args.name} as it is now, WITHOUT a sandbox? Its code runs with all your rights.")
        if input(f"{question} [y/N] ").strip().lower() not in ("y", "yes"):
            print("not trusted")
            return 1
    digest = manager.trust(args.name, sandboxed=sandboxed)
    record_change(manager.home, "plugins trust", plugin=args.name, sha256=digest, sandbox=sandboxed)
    print(f"trusted {args.name} (sha256 {digest[:16]}…){'' if sandboxed else ' to run without a sandbox'}; any "
          f"change to its files undoes this")
    return 0


def _plugins_untrust(args: argparse.Namespace) -> int:
    from foundation_model.services.plugins import PluginManager

    home = _home(args)
    untrusted = PluginManager(home).untrust(args.name)
    if untrusted:
        record_change(home, "plugins untrust", plugin=args.name)
    print("untrusted" if untrusted else "it was not trusted")
    return 0


def _plugins_run(args: argparse.Namespace) -> int:
    from foundation_model.services.plugins import PluginManager

    return PluginManager(_home(args)).run(args.name, args.arguments, read=args.read, write=args.write)


def build_plugins(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "list", "Plugins and whether you trust them.", _plugins_list, json_output=True)
    trust = _cmd(sub, group, "trust", "Trust a plugin's exact code (shows it first).", _plugins_trust)
    trust.add_argument("name")
    trust.add_argument("--yes", action="store_true")
    trust.add_argument("--no-sandbox", action="store_true",
                       help="let it run without a sandbox, with all your rights (where it needs more than a sandbox "
                            "allows, or this machine has no sandbox)")
    untrust = _cmd(sub, group, "untrust", "Stop trusting a plugin.", _plugins_untrust)
    untrust.add_argument("name")
    run = _cmd(sub, group, "run", "Run a trusted plugin's command.", _plugins_run)
    run.add_argument("--read", action="append", default=[], metavar="PATH",
                     help="let the plugin read this file or folder too, for this run (before the plugin's name)")
    run.add_argument("--write", action="append", default=[], metavar="PATH",
                     help="let the plugin change this file or folder, for this run (before the plugin's name)")
    run.add_argument("name")
    run.add_argument("arguments", nargs=argparse.REMAINDER)


# ======================================================================================== A MAIN: dashboard
def _dashboard(args: argparse.Namespace) -> int:
    from foundation_model.services.monitor import storage_report

    home = _home(args)
    store = _remote_store(args)
    lines: list[str] = []
    footer = {"MODEL": "-", "RUNTIME": "-", "SPEED": "-", "TOKENS": "-", "CONTEXT": "-", "SERVER": "-"}
    server_name = args.server or store.selected_name()
    if server_name:
        try:
            client = store.client(server_name)
            status = client.status()
            metrics = as_dict(client.metrics().get("server"))
            model = as_dict(status.get("model"))
            external = as_dict(status.get("external_routing"))
            counters = as_dict(status.get("counters"))
            where = str(status.get("location") or "server")  # the server's own label: "vps" on a VPS install
            lines += [f"SERVER    {client.config.name} · {client.config.url} · up {status.get('uptime_seconds')} s",
                      f"WHERE     answers are written on that server ({where}), not on this computer",
                      f"MODEL     {model.get('model', 'none loaded yet')} · profile {status.get('selected_profile')}",
                      f"RUNTIME   Asble engine (PyTorch, CPU) · {model.get('precision', '-')}",
                      f"PROVIDER  external routing {'on' if external.get('enabled') else 'off'}"
                      + (" · kill switch" if external.get("kill_switch") else "")]
            footer.update(MODEL=str(model.get("model", "-")), RUNTIME=f"Asble engine · {where}",
                          SERVER=f"{client.config.name} ✓",
                          SPEED=f"{metrics.get('writing_tokens_per_second') or '-'} tok/s",
                          TOKENS=f"{counters.get('prompt_tokens', '-')}→{counters.get('completion_tokens', '-')}",
                          CONTEXT=str(model.get("context", "-")))
        except PlatformError as exc:
            lines.append(f"SERVER    {server_name}: {exc}")
            footer["SERVER"] = f"{server_name} ✗"
    else:
        lines.append("SERVER    none added (asble remote add NAME URL); showing this computer")
    report = storage_report(home.root)
    installed = [m.name for m in home.store.installed()]
    lines += [f"LOCAL     models here: {', '.join(installed) or 'none'}",
              f"STORAGE   {_size(report['asble_bytes'])} in {report['home']} · {_size(report['disk']['free_bytes'])} free"
              + (" (low: under 10% of the disk)" if report["disk"].get("low_space") else "")]
    if args.json:
        _json({"lines": lines, "footer": footer})
        return 0
    width = max(len(line) for line in lines) + 2
    print("┌─ ASBLE AI " + "─" * max(0, width - 10) + "┐")
    for line in lines:
        print(f"│ {line.ljust(width - 1)}│")
    print("└" + "─" * (width + 1) + "┘")
    print(" | ".join(f"{k} {v}" for k, v in footer.items()))
    return 0


def build_dashboard(parser: argparse.ArgumentParser, group: Group) -> None:
    parser.set_defaults(func=_dashboard)
    parser.add_argument("--home")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--server", help="a server added with asble remote add")


def _model_registry(args: argparse.Namespace) -> int:
    from foundation_model.app.system import machine
    from foundation_model.services.registry import model_records

    records = [r.to_dict() for r in model_records(_home(args).store, machine())]
    if args.json:
        _json(records)
        return 0
    for r in records:
        print(f"{r['name']}: {r['title']} · {r['publisher']} · {r['license']} · {r['precision']} · "
              f"{_size(r['weights_bytes'])}\n    {r['training_status']}\n    {r['weight_origin']}")
        print(f"    converter: {r['converter']}" + (f"\n    {r['convert_again']}" if r["convert_again"] else "") + "\n")
    if not records:
        print("no models installed (asble models lists the catalog)")
    return 0


def build_model(parser: argparse.ArgumentParser, group: Group) -> None:
    sub = _sub(parser, group)
    _cmd(sub, group, "registry", "Every installed model's record: origin, licence, training, precision, size.",
         _model_registry, json_output=True)
    verify = _cmd(sub, group, "verify", "Re-hash installed weights (same as asble storage verify).", _storage_verify,
                  json_output=True)
    verify.add_argument("name", nargs="?")


# ---------------------------------------------------------------------------------- the registry
GROUPS: list[Group] = [
    Group("A", "dashboard", "MAIN", IMPLEMENTED, "the main screen: server, model, runtime, provider, storage",
          aliases=("home",), build=build_dashboard, existing=("chat", "run", "help")),
    Group("B", "server", "SERVER", IMPLEMENTED, "run the Asble server; keys, usage, logs, systemd unit",
          build=build_server),
    Group("C", "vps", "VPS", IMPLEMENTED, "set up a server from this computer over SSH; audit the server machine",
          build=build_vps),
    Group("C", "update", "UPDATE", IMPLEMENTED, "update the installed code after showing what changes, or go back "
          "(Linux installer; sudo asble update)", build=build_update),
    Group("D", "model", "MODELS", IMPLEMENTED, "installed model registry and verification",
          aliases=("registry",), build=build_model, existing=("models", "pull", "rm", "info", "default", "doctor",
                                                              "bench")),
    Group("E", "hub", "MODEL HUB", IMPLEMENTED, "search Hugging Face: trending, popular, inspect, providers",
          build=build_hub),
    Group("F", "profile", "PROFILES", IMPLEMENTED, "ASBLE AI LIGHT, PRO, MAX and your own profiles",
          aliases=("profiles",), build=build_profile),
    Group("G", "router", "ROUTER", IMPLEMENTED, "the routing rules, external routing, budget, kill switch",
          build=build_router),
    Group("H", "providers", "PROVIDERS", PARTIAL, "external providers and endpoints (off by default; not tested "
          "against live paid providers)", aliases=("provider",), build=build_providers),
    Group("I", "train", "TRAINING", PARTIAL, "read-only status, logs, comparison; starting a run stays locked",
          aliases=("training",), build=build_train),
    Group("J", "datasets", "DATASETS", NOT_IMPLEMENTED, "dataset tools are in `fm data` (validate, inspect manifests)"),
    Group("K", "checkpoints", "CHECKPOINTS", IMPLEMENTED, "training checkpoints: list and verify",
          aliases=("checkpoint",), build=build_checkpoints),
    Group("L", "conversations", "CONVERSATIONS", IMPLEMENTED, "saved remote conversations: list, search, show, "
          "title, tag, export, import",
          aliases=("conversation", "sessions"), build=build_conversations),
    Group("M", "tools", "TOOLS", PARTIAL, "built-in tools you run yourself; no tool calling by models yet",
          aliases=("tool",), build=build_tools),
    Group("M", "workspace", "CODING MODE", IMPLEMENTED, "asble code FOLDER: reads only files you attach from the "
          "folder, asks before it writes, runs only commands you allowed, after a yes", aliases=("workspaces",),
          build=build_workspace,
          existing=("code",)),
    Group("N", "memory", "MEMORY", IMPLEMENTED, "your documents, searched with BM25 and cited in answers",
          build=build_memory),
    Group("O", "storage", "STORAGE", IMPLEMENTED, "what is stored, the manifest, verification", build=build_storage),
    Group("O", "backup", "BACKUPS", IMPLEMENTED, "back up and restore settings, keys, usage, memory",
          aliases=("backups",), build=build_backup),
    Group("P", "api", "API", IMPLEMENTED, "the server's endpoints, OpenAPI schema, examples", build=build_api),
    Group("Q", "security", "SECURITY", IMPLEMENTED, "audit settings, keys, permissions, routing, plugins",
          build=build_security),
    Group("R", "monitor", "MONITORING", IMPLEMENTED, "live CPU, memory, model and speed (here or on the server)",
          aliases=("monitoring",), build=build_monitor),
    Group("S", "remote", "REMOTE CLIENT", IMPLEMENTED, "use your server from this computer: chat, ask, status",
          build=build_remote),
    Group("T", "dev", "DEVELOPER", IMPLEMENTED, "completion scripts, paths, versions", aliases=("developer",),
          build=build_dev),
    Group("T", "plugins", "PLUGINS", EXPERIMENTAL, "extra commands, loaded only after you trust their exact code",
          aliases=("plugin",), build=build_plugins),
]


# A few commands to start from, for each group: shown by `asble help GROUP` and `asble GROUP --help`.
# Each is (command, what it does); a test parses every one with its group's parser, so none goes stale.
EXAMPLES: dict[str, tuple[tuple[str, str], ...]] = {
    "dashboard": (("asble dashboard", "the main screen: server, model, runtime, provider and storage"),
                  ("asble dashboard --server vps", "the same for your server vps")),
    "server": (("sudo asble server status", "whether the server answers, its profile and models, this month's usage"),
               ("sudo asble server keys create laptop --scope chat", "a key for one client computer, shown once"),
               ("sudo asble server usage", "this month's requests and spending, by provider, model and key"),
               ("sudo asble server logs --kind auth_failed --since 1d", "refused keys in the last day"),
               ("sudo asble server logs verify", "check that no line of the audit log was changed or removed"),
               ("sudo asble server logs export /tmp/december.jsonl --since 2026-12-01 --until 2026-12-31",
                "December's audit events in a file, for an auditor")),
    "vps": (("asble vps setup 203.0.113.10", "set up Asble on your server from this computer, then chat with it"),
            ("asble vps setup 203.0.113.10 --profile light", "the small model, for a server with little memory"),
            ("asble vps tunnel", "keep the tunnel open for the browser chat"),
            ("sudo asble vps audit", "a read-only check of the server machine (run it on the server)")),
    "update": (("sudo asble update --check", "what an update would change, changing nothing"),
               ("sudo asble update", "update the installed code after showing what changes"),
               ("sudo asble update --rollback", "go back to the code from before the last update")),
    "model": (("asble model registry", "each installed model: where it came from, its licence, who trained it"),
              ("asble model verify qwen2.5-1.5b", "check a model's files against the hashes recorded at download")),
    "hub": (("asble hub search coding", "search Hugging Face for models"),
            ("asble hub inspect Qwen/Qwen3-4B-Instruct-2507", "a model's licence, size and whether it can run here")),
    "profile": (("asble profile list", "the profiles: ASBLE AI LIGHT, PRO, MAX and your own"),
                ("asble profile use light", "make LIGHT the default profile")),
    "router": (("asble router show", "the routing rules, the external budget and the kill switch"),
               ('asble router explain "write a short poem"', "which model would answer and why, generating nothing"),
               ("asble router set monthly_budget_usd=5", "allow up to $5 a month on external providers")),
    "providers": (("asble providers list", "the external providers, and whether each is enabled"),
                  ("asble providers add myendpoint --url https://my-endpoint.example/v1 --price-in 0.5 --price-out 1.5",
                   "add an endpoint with its prices in dollars per million tokens")),
    "train": (("asble train status", "whether training is locked, and the runs so far"),
              ("asble train compare", "each run's measured results side by side")),
    "checkpoints": (("asble checkpoints list", "training checkpoints and their steps"),),
    "conversations": (("asble conversations list", "conversations saved by asble remote chat"),
                      ('asble conversations search "blue pot"', "find the conversations that mention it"),
                      ("asble conversations export ID -o chat.md", "write one as a Markdown file"),
                      ("asble conversations export --all", "every conversation and your settings in one zip file"),
                      ("asble conversations import asble-export.zip", "add the conversations of such a file, from "
                       "another computer"),
                      ("asble conversations keep 90", "delete conversations not saved for 90 days (off by default)")),
    "tools": (("asble tools list", "the built-in tools and their permission"),
              ("asble tools run calculator --args '{\"expression\": \"17*23\"}'", "run a tool yourself"),
              ("asble tools log", "which tools ran, and when")),
    "workspace": (("asble workspace list", "the folders coding mode may save new files in without asking"),
                  ("asble workspace trust ~/projects/site", "let coding mode save new files there without asking"),
                  ("asble workspace allow ~/projects/site tests -- python -m pytest -q",
                   "let /run tests run the tests there, in a sandbox on Linux, after a yes")),
    "memory": (("asble memory add notes.md", "add a document to your memory"),
               ("asble memory search backup passphrase", "find passages in your documents")),
    "storage": (("asble storage status", "what is stored where, and how much space it takes"),
                ("asble storage verify", "check every model's files against their recorded hashes"),
                ("asble storage clean", "remove what interrupted downloads left, after a yes")),
    "backup": (("sudo asble backup create", "back up settings, keys, usage and memory (not the models)"),
               ("sudo asble backup restore asble-state-20261226-120000.tar.gz --dry-run",
                "what a restore would write or replace, changing nothing")),
    "api": (("asble api endpoints", "the server's endpoints and the key scope each needs"),
            ("asble api example", "how to call the server with curl or the OpenAI Python client")),
    "security": (("sudo asble security audit", "check the settings, keys, permissions and routing"),
                 ("asble security deps", "check the installed Python packages for known vulnerabilities")),
    "monitor": (("asble monitor", "live CPU, memory, model and speed"),
                ("asble monitor --once --local", "one reading of this computer")),
    "remote": (("asble remote add vps http://127.0.0.1:8000", "add your server (through an SSH tunnel); asks for "
                "the key"),
               ("asble remote chat", "chat with the model on your server"),
               ('asble remote ask "What can you do?"', "one question, one answer"),
               ("asble remote usage", "your key's usage and spending this month")),
    "dev": (("asble dev completion bash", "tab completion for bash"),
            ("asble dev paths", "where Asble keeps its files")),
    "plugins": (("asble plugins list", "the plugins found, and whether you trust them"),),
}


def examples_text(group: Group) -> str:
    """The group's examples as help text, each command on its own line so it can be copied."""
    rows = EXAMPLES.get(group.name, ())
    return ("Examples:\n" + "".join(f"  {command}\n      {what}\n" for command, what in rows)) if rows else ""


class _HelpFormatter(argparse.HelpFormatter):
    """argparse's help, except that the examples keep their lines."""

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        if text.startswith("Examples:\n"):
            return "".join(indent + line for line in text.splitlines(keepends=True))
        return super()._fill_text(text, width, indent)


def group_names() -> dict[str, Group]:
    names: dict[str, Group] = {}
    for group in GROUPS:
        if group.build is None:
            continue
        names[group.name] = group
        for alias in group.aliases:
            names[alias] = group
    names["completion"] = next(g for g in GROUPS if g.name == "dev")
    return names


def _parser(group: Group) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"asble {group.name}", description=f"{group.letter}  {group.title}: "
                                     f"{group.summary}  [{group.status}]", epilog=examples_text(group) or None,
                                     formatter_class=_HelpFormatter)
    group.commands.clear()
    if group.build is not None:
        group.build(parser, group)
    return parser


def group_help(name: str) -> str:
    """The help text of one group (``asble help server``)."""
    group = group_names()[name]
    parser = _parser(group)
    parser.epilog = None  # the examples come last, after the commands
    text = parser.format_help()
    if group.commands:
        text += "\nCommands:\n" + "\n".join(f"  asble {group.name} {c}" for c in group.commands if not c.startswith("-"))
        text += f"\n\nasble {group.name} COMMAND --help shows a command's options.\n"
    examples = examples_text(group)
    return text + ("\n" + examples if examples else "")


def letter_help(letter: str) -> str | None:
    """``asble help M``: every group filed under that letter (some letters hold two), or None."""
    chosen = [group for group in GROUPS if len(letter) == 1 and group.letter == letter.upper()]
    if not chosen:
        return None
    parts = []
    for group in chosen:
        if group.build is not None:
            text = group_help(group.name).rstrip()
            if group.existing:
                text += "\nAlso in this group: " + ", ".join(f"asble {c}" for c in group.existing)
        else:
            commands = ", ".join(f"asble {c}" for c in group.existing) or "(no commands)"
            text = f"{group.letter}  {group.title}: {group.summary}  [{group.status}]\n\nCommands: {commands}"
        parts.append(text)
    return "\n\n".join(parts) + "\n"


def overview(*, include_start: bool = True) -> str:
    from foundation_model import __version__

    lines = [f"asble {__version__}: open AI models on your own computer, or on your own server.", ""]
    if include_start:
        lines += ["Start:  asble                chat with the default model on this computer",
                  "        asble -medium        chat with a model by name (asble models lists them)",
                  "        asble remote chat    chat with your server (asble remote add vps URL first)", ""]
    lines.append("Command groups (status in brackets):")

    for group in GROUPS:
        commands = list(group.existing)
        if group.build is not None:
            _parser(group)
            commands += [f"{group.name} {c}" for c in group.commands] or [group.name]
        shown = ", ".join(commands[:9]) + (" ..." if len(commands) > 9 else "")
        lines.append(f"{group.letter}  {group.title:<14} {group.summary}")
        lines.append(f"   {'':<14} {shown or '(no commands)'}   [{group.status}]")
    lines += ["", "asble help GROUP or LETTER (or asble GROUP --help) shows a group's commands; read commands take --json.",
              "asble completion bash|zsh|powershell prints a completion script."]
    return "\n".join(lines)


def suggest(word: str) -> list[str]:
    from foundation_model.app.catalog import names_and_aliases
    from foundation_model.app.cli import COMMANDS

    candidates = list(COMMANDS) + list(group_names()) + [f"-{n}" for n in names_and_aliases()]
    return difflib.get_close_matches(word, candidates, n=3, cutoff=0.6)


# Commands that take a program and its arguments after ``--``, word for word.  The words are split off
# before argparse runs: Python 3.11 and 3.12 drop a second ``--`` from them, and refuse options given
# between the command's own words and the ``--``.
_COMMAND_AFTER_DASHES = frozenset({("workspace", "allow")})


class _MissingDashes(SystemExit):
    """A command that takes a program after ``--`` was given one without it (the hint is printed)."""


def parse_command(parser: argparse.ArgumentParser, group: Group, rest: Sequence[str]) -> argparse.Namespace:
    """``rest`` (the words after ``asble GROUP``) parsed with ``group``'s ``parser``; exits as argparse
    does on a mistake.  For a command in :data:`_COMMAND_AFTER_DASHES`, the words after the first
    ``--`` are taken whole as ``args.command``."""
    rest = list(rest)
    words: list[str] | None = None
    if rest and (group.name, rest[0]) in _COMMAND_AFTER_DASHES:
        if "--" in rest:
            cut = rest.index("--")
            rest, words = rest[:cut], rest[cut + 1:]
        else:
            _known, extra = parser.parse_known_args(rest)
            if extra:
                import shlex

                print(f"asble {group.name} {rest[0]}: put -- before the command, so that its options stay its "
                      f"own: asble {group.name} {rest[0]} FOLDER NAME -- {shlex.join(extra)}", file=sys.stderr)
                raise _MissingDashes(2)
    args = parser.parse_args(rest)
    if words is not None:
        args.command = words
    return args


def dispatch(argv: Sequence[str]) -> int:
    """Run ``asble GROUP ...``; ``argv[0]`` is a group name or alias."""
    names = group_names()
    first = argv[0]
    group = names[first]
    rest = list(argv[1:])
    if first == "completion":
        rest = ["completion", *rest]
    parser = _parser(group)
    if rest and not rest[0].startswith("-") and group.commands and rest[0] not in group.commands:
        close = difflib.get_close_matches(rest[0], group.commands, n=2, cutoff=0.5)
        hint = f"; did you mean {' or '.join(close)}?" if close else ""
        print(f"asble {group.name}: no command {rest[0]!r}{hint}  (asble {group.name} --help)", file=sys.stderr)
        return 2
    try:
        args = parse_command(parser, group, rest)
    except _MissingDashes:
        return 2
    try:
        return int(args.func(args))
    except PlatformError as exc:
        print(f"asble {group.name}: {exc}", file=sys.stderr)
        return 1
    except ModuleNotFoundError as exc:  # an optional package that this command needs
        message = missing_package_message(exc, f"asble {group.name}")
        if message is None:
            raise
        print(message, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except BrokenPipeError:  # the reader (head, less) stopped reading: not an error of this command
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


# Optional packages, and the extra of this package that brings each one (pyproject.toml).
OPTIONAL_PACKAGES = {"httpx": "cli", "fastapi": "serve", "uvicorn": "serve", "pydantic": "serve", "starlette": "serve",
                     "rich": "cli", "prompt_toolkit": "cli", "tokenizers": "tokenizers", "torch": "torch"}


def missing_package_message(exc: ModuleNotFoundError, who: str) -> str | None:
    """What to tell the user when an optional package is not installed; None for any other module."""
    name = (exc.name or "").split(".")[0]
    extra = OPTIONAL_PACKAGES.get(name)
    if extra is None:
        return None
    which = "the full installers include it" if name == "torch" else "the installers include it"
    text = (f"{who}: this command needs the Python package {name}, which is not installed.  "
            f"Install it with:  pip install \"foundation-model[{extra}]\"  ({which})")
    if name == "torch":  # a client-only installation: the model runs on an Asble server
        text += ("\nWithout it, this computer can still use an Asble server, where the model runs:  "
                 "asble remote add NAME URL, then asble remote chat")
    return text


# Top-level commands whose first argument is a model: ``asble pull small``, ``asble run medium "..."``.
MODEL_COMMANDS = ("chat", "run", "pull", "rm", "info", "default", "bench")


def _model_words() -> list[str]:
    """The catalog's names and aliases."""
    from foundation_model.app.catalog import CATALOG

    return sorted({word for model in CATALOG for word in (model.name, *model.aliases)})


def _argument_words(group: Group, command: str, parser: argparse.ArgumentParser, models: list[str]) -> list[str]:
    """What can follow ``asble GROUP COMMAND``: its own commands, the choices of its first argument, or the
    names that argument takes when they are known before anything is installed or configured (catalog
    models, the built-in profiles, the built-in tools); otherwise nothing."""
    from foundation_model.services.profiles import BUILTIN

    for action in parser._actions:
        if action.option_strings:
            continue
        if isinstance(action, argparse._SubParsersAction):
            return list(action.choices)
        if action.choices:
            return [str(choice) for choice in action.choices]
        if group.name == "profile" and action.dest == "name" and command != "create":
            return list(BUILTIN)
        if (group.name, command) in (("model", "verify"), ("storage", "verify")):
            return models
        if (group.name, command) == ("remote", "load"):
            return [profile.api_id for profile in BUILTIN.values()] + models
        if (group.name, command) == ("tools", "run"):
            from foundation_model.tools.builtin import default_registry

            return list(default_registry().names())
        return []
    return []


def completion_tables() -> dict[str, Any]:
    """The words the completion scripts offer, from the command registry and the catalog: ``top`` (the
    first word), ``models`` (after a model command or ``--model``), ``second`` (a group's commands, by
    group name and alias) and ``third`` (what follows a group's command, by ``"group command"``)."""
    from foundation_model.app.cli import COMMANDS

    models = _model_words()
    second: dict[str, list[str]] = {}
    third: dict[str, list[str]] = {}
    for group in GROUPS:
        if group.build is None:
            continue
        parser = _parser(group)
        words = list(group.commands) or sorted({option for action in parser._actions
                                                for option in action.option_strings if option.startswith("--")}
                                               - {"--help"})
        names = (group.name, *group.aliases)
        for name in names:
            second[name] = words
        sub = next((action for action in parser._actions if isinstance(action, argparse._SubParsersAction)), None)
        for command, command_parser in (sub.choices.items() if sub is not None else ()):
            following = _argument_words(group, command, command_parser, models)
            for name in names if following else ():
                third[f"{name} {command}"] = following
    top = sorted(set(COMMANDS) | set(second) | {"completion"})
    second["completion"] = ["bash", "zsh", "powershell"]
    return {"top": top, "models": models, "second": second, "third": third}


def completion_script(shell: str) -> str:
    import shlex

    tables = completion_tables()
    models, second, third = tables["models"], tables["second"], tables["third"]
    flags = [f"-{word}" for word in models]  # asble -small: the model flags of the chat
    if shell in ("bash", "zsh"):
        def cases(table: dict[str, list[str]]) -> str:
            return "\n".join(f"      {shlex.quote(name)}) words={shlex.quote(' '.join(words))} ;;"
                             for name, words in sorted(table.items()))

        script = "\n".join([
            f'# asble completion ({shell}). Add to your shell profile:  eval "$(asble completion {shell})"',
            "_asble_complete() {",
            '  local cur="${COMP_WORDS[COMP_CWORD]}" prev="" words=""',
            f"  local models={shlex.quote(' '.join(models))} flags={shlex.quote(' '.join(flags))}",
            '  [ "$COMP_CWORD" -gt 0 ] && prev="${COMP_WORDS[COMP_CWORD-1]}"',
            '  if [ "$prev" = "--model" ]; then',
            '    words="$models"',
            '  elif [ "$COMP_CWORD" -eq 1 ]; then',
            '    case "$cur" in',
            '      -*) words="$flags" ;;',
            f"      *) words={shlex.quote(' '.join(tables['top']))} ;;",
            "    esac",
            '  elif [ "$COMP_CWORD" -eq 2 ]; then',
            '    case "${COMP_WORDS[1]}" in',
            f"      {'|'.join(MODEL_COMMANDS)})",
            '        case "$cur" in -*) words="$flags" ;; *) words="$models" ;; esac ;;',
            '      code) COMPREPLY=( $(compgen -d -- "$cur") ); return 0 ;;',
            cases(second),
            "    esac",
            '  elif [ "$COMP_CWORD" -eq 3 ]; then',
            '    case "${COMP_WORDS[1]} ${COMP_WORDS[2]}" in',
            cases(third),
            "    esac",
            "  fi",
            '  COMPREPLY=( $(compgen -W "$words" -- "$cur") )',
            "}",
        ]) + "\n"
        if shell == "zsh":
            script += "autoload -U +X bashcompinit && bashcompinit\n"
        # -o default: where no word fits (a file to import, a document to add), the shell offers file names
        return script + "complete -o default -F _asble_complete asble\n"

    def array(words: list[str]) -> str:
        return "@(" + ", ".join(repr(word) for word in words) + ")"

    def table(entries: dict[str, list[str]]) -> str:
        return "\n".join(f"    {name!r} = {array(words)}" for name, words in sorted(entries.items()))

    return f"""# asble completion (PowerShell). Add to $PROFILE:  asble completion powershell | Out-String | Invoke-Expression
$asbleTop = {array(tables['top'])}
$asbleModels = {array(models)}
$asbleFlags = {array(flags)}
$asbleModelCommands = {array(list(MODEL_COMMANDS))}
$asbleCommands = @{{
{table(second)}
}}
$asbleFollowing = @{{
{table(third)}
}}
Register-ArgumentCompleter -Native -CommandName asble -ScriptBlock {{
    param($wordToComplete, $commandAst, $cursorPosition)
    $words = @($commandAst.CommandElements | ForEach-Object {{ $_.ToString() }})
    $position = if ($wordToComplete) {{ $words.Count - 1 }} else {{ $words.Count }}
    $previous = if ($position -ge 1) {{ $words[$position - 1] }} else {{ '' }}
    if ($previous -eq '--model') {{ $candidates = $asbleModels }}
    elseif ($position -le 1) {{
        if ($wordToComplete -like '-*') {{ $candidates = $asbleFlags }} else {{ $candidates = $asbleTop }}
    }}
    elseif ($position -eq 2 -and $asbleModelCommands -contains $words[1]) {{
        if ($wordToComplete -like '-*') {{ $candidates = $asbleFlags }} else {{ $candidates = $asbleModels }}
    }}
    elseif ($position -eq 2 -and $asbleCommands.ContainsKey($words[1])) {{ $candidates = $asbleCommands[$words[1]] }}
    elseif ($position -eq 3 -and $asbleFollowing.ContainsKey("$($words[1]) $($words[2])")) {{
        $candidates = $asbleFollowing["$($words[1]) $($words[2])"]
    }}
    else {{ $candidates = @() }}
    $candidates | Where-Object {{ $_ -like "$wordToComplete*" }} | ForEach-Object {{
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
    }}
}}
"""

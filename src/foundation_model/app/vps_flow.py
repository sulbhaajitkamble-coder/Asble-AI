"""The screens of ``asble vps setup ADDRESS`` (and of the VPS choice in ``asble setup``).

Four steps, each on screen as it happens: connect and look (read-only), show what the server
has, show the plan and ask, set up.  Then the server is saved on this computer, the SSH tunnel
is opened and one test question is asked, so the person sees a real answer from their server
before they are told it works.  The work itself is services/vps_setup.py; this module only
shows it.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from foundation_model.services import vps_setup as vs
from foundation_model.services.paths import Home, PlatformError, as_dict

__all__ = ["TEST_QUESTION", "SetupOptions", "run_vps_setup", "run_vps_tunnel", "summary"]

TEST_QUESTION = "In one sentence, who are you?"
_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_REACH_LABELS = (("pypi.org", "PyPI"), ("download.pytorch.org", "PyTorch"), ("huggingface.co", "Hugging Face"),
                 ("github.com", "GitHub"))
_FEATURES = {"avx2": "AVX2", "avx512f": "AVX-512", "amx_bf16": "AMX", "asimd": "NEON"}


@dataclass
class SetupOptions:
    address: str
    user: str | None = None
    ssh_port: int = 22
    profile: str | None = None
    server_port: int | None = None
    name: str = "vps"
    prefix: str = vs.DEFAULT_PREFIX
    bin_dir: str = vs.DEFAULT_BIN_DIR
    assume_yes: bool = False
    test: bool = True


def _gb(value: Any) -> str:
    return f"{float(value or 0) / 1e9:.1f} GB"


def _mark(screen: Any, fancy: str, plain: str) -> str:
    """A symbol for the rich screen; plain ASCII for the plain one (it may write to any encoding)."""
    return fancy if getattr(screen, "rich", False) else plain


def _asble_state(found: vs.Probe) -> str:
    inst = found.install
    if not inst.get("exists") or not inst.get("marker"):
        return "not installed"
    parts: list[str] = []
    src = inst.get("src")
    if src == "uploaded":
        sent = as_dict(inst.get("uploaded"))
        parts.append("installed from " + str(sent.get("from") or "another computer")
                     + (f" on {str(sent.get('at'))[:10]}" if sent.get("at") else ""))
    elif src == "git":
        parts.append("installed with the one-command installer")
    else:
        parts.append("installed")
    service = inst.get("service")
    if service == "active":
        parts.append(f"server running on port {inst.get('server_port') or vs.DEFAULT_SERVER_PORT}")
    elif inst.get("unit") == "ours":
        parts.append(f"server {service or 'not running'}")
    models = ["qwen2.5-1.5b" if m == "model" else str(m) for m in inst.get("models") or []]
    if models:
        parts.append("models " + ", ".join(models))
    if inst.get("profile"):
        parts.append(f"profile {inst['profile']}")
    return "; ".join(parts)


def summary(found: vs.Probe) -> list[tuple[str, str]]:
    """What the look found, as rows for a panel."""
    rows: list[tuple[str, str]] = []
    arch = found.get("machine", default="")
    rows.append(("system", f"{found.os_name} ({arch})" if arch else found.os_name))
    features = [_FEATURES[f] for f in found.get("cpu", "features", default=[]) if f in _FEATURES]
    rows.append(("processor", f"{found.get('cpu', 'model', default='unknown')}, {found.get('cpu', 'cores', default='?')} "
                              "cores" + (f" ({', '.join(features)})" if features else "")))
    swap = found.get("memory", "swap_total", default=0)
    rows.append(("memory", f"{_gb(found.memory_total)}, {_gb(found.memory_available)} free now; "
                           + (f"swap {_gb(swap)}" if swap else "no swap")))
    if found.disk_free is not None:
        rows.append(("disk", f"{_gb(found.disk_free)} free under {found.get('disk', 'path', default='/')}"))
    version = found.python
    rows.append(("Python", ".".join(map(str, version)) if version else "not installed"))
    rows.append(("Asble", _asble_state(found)))
    if version is not None:
        good = [label for host, label in _REACH_LABELS if found.reach(host) == "ok"]
        bad = [f"{label} ({found.reach(host)})" for host, label in _REACH_LABELS
               if found.reach(host) not in ("ok", "not checked")]
        rows.append(("network", (", ".join(good) + " answer" if good else "")
                     + ("; " if good and bad else "") + ("not reachable: " + ", ".join(bad) if bad else "")))
    also: list[str] = []
    docker = found.get("docker", "running")
    if docker:
        also.append(f"Docker, {docker} container{'s' if docker != 1 else ''} running")
    ports = [str(p) for p in found.listening if p != 22]
    if ports:
        also.append("ports in use " + ", ".join(ports[:10]) + (" ..." if len(ports) > 10 else ""))
    if also:
        rows.append(("also there", "; ".join(also)))
    who = str(found.get("user", default="?"))
    rows.append(("login", who + (" (administrator)" if found.root else (
        ", can use sudo" if found.get("sudo", default=False) else ", cannot use sudo without a password"))))
    return rows


class _Printer:
    """Shows what the setup prints on the server, step by step (the key line never comes here)."""

    def __init__(self, screen: Any) -> None:
        self.screen = screen

    def __call__(self, line: str) -> None:
        text = line.rstrip()
        if not text.strip():
            return
        screen = self.screen
        found = re.match(r"^ASBLE-STEP (\d+)/(\d+) (.*)$", text)
        if found:
            screen.line(f"  {_mark(screen, '▸', '>')} {found.group(1)}/{found.group(2)}  {found.group(3)}", "asble.accent")
        elif text.startswith("== "):
            screen.line(f"    {_mark(screen, '·', '-')} {text[3:]}", "asble.title")
        elif text.startswith("error: "):
            screen.error(text[7:])
        elif text.startswith("warning: "):
            screen.warn(text[9:])
        else:
            screen.note(f"      {text}")


def _local_adapter_folders(home: Home) -> list[Any]:
    folders = [home.store.adapter_dir]
    shared = home.store.shared_home
    if shared is not None:
        folders.append(shared / "adapter")
    return folders


def _has_local_model(home: Home) -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None and bool(home.store.installed())


def run_vps_setup(screen: Any, home: Home, options: SetupOptions, *, tools: vs.SshTools | None = None,
                  runner: Callable[..., Any] = subprocess.run, popen: Callable[..., Any] = subprocess.Popen,
                  show_brand: bool = True) -> int:
    """The whole setup, with its screens.  0 when the server answered the test question."""
    try:
        return _run(screen, home, options, tools=tools, runner=runner, popen=popen, show_brand=show_brand)
    except PlatformError as exc:
        screen.error(str(exc))
        return 1
    except KeyboardInterrupt:
        screen.line()
        screen.warn("Stopped.  If the setup had started on the server, run the same command again to finish it: "
                    "the steps already done are skipped.")
        return 130


def _run(screen: Any, home: Home, options: SetupOptions, *, tools: vs.SshTools | None,
         runner: Callable[..., Any], popen: Callable[..., Any], show_brand: bool) -> int:
    from foundation_model import __version__
    from foundation_model.services.remote import RemoteStore
    from foundation_model.services.tunnel import SshSettings, shared_tunnel

    target = vs.parse_target(options.address, user=options.user, port=options.ssh_port)
    prefix = vs.check_remote_path(options.prefix, "folder")
    bin_dir = vs.check_remote_path(options.bin_dir, "command folder")
    server_port = vs.check_port(options.server_port, "server port") if options.server_port is not None else None
    if not _NAME.fullmatch(options.name):
        raise PlatformError("the name for the server on this computer is lower-case letters, digits and '-', "
                            "starting with a letter (such as vps)")
    tools = tools or vs.find_ssh()
    tree = vs.find_source_tree()  # before connecting: without the code there is nothing to send

    if show_brand:
        screen.brand("Set up Asble on your server")
    screen.line()
    screen.step(f"Connecting to {target.label}", 1, 4)
    screen.note("If the server asks for a password, type it here: ssh reads it, Asble never sees it.  This step "
                "only looks: nothing on the server is changed.")
    found = vs.probe(tools, target, prefix=prefix, bin_dir=bin_dir, port=server_port or vs.DEFAULT_SERVER_PORT,
                     runner=runner)
    screen.ok(f"connected: {found.os_name}, {found.get('cpu', 'cores', default='?')} cores, "
              f"{_gb(found.memory_total)} of memory")

    screen.line()
    screen.step("What the server has", 2, 4)
    screen.panel(target.destination, summary(found))

    ssh_dir = home.root / "ssh"
    cid = vs.client_id(ssh_dir)
    plan = vs.plan_setup(found, profile=options.profile, server_port=server_port, prefix=prefix, bin_dir=bin_dir)
    adapter = None
    if plan.ok and plan.profile == "pro" and not found.install.get("adapter"):
        adapter = vs.local_adapter(_local_adapter_folders(home))
    archive = vs.build_archive(tree, adapter=adapter, client=cid, version=__version__)
    plan = vs.plan_setup(found, profile=options.profile, server_port=server_port, prefix=prefix, bin_dir=bin_dir,
                         adapter_upload=adapter is not None, code_bytes=archive.code_bytes)

    screen.line()
    why = " (recommended for this server)" if plan.recommended else (
        " (the one this server uses)" if plan.kept else "")
    screen.step(f"The plan: the {plan.profile} profile{why}", 3, 4)
    screen.note(f"{plan.model_title} as {plan.precision}: about {_gb(plan.memory_needed)} of memory while it answers")
    for change in plan.changes:
        screen.line(f"  {_mark(screen, '+', '+')} {change}")
    for kept in plan.untouched:
        screen.note(f"  {_mark(screen, '=', '=')} {kept}")
    for warning in plan.warnings:
        screen.warn(warning)
    if not plan.ok:
        for problem in plan.problems:
            screen.error(problem)
        screen.note("Nothing was changed on the server.")
        return 1
    if not options.assume_yes:
        if not screen.interactive:
            screen.error("asble vps setup asks before it changes the server: run it in a terminal, or add --yes")
            return 2
        if not screen.confirm("Set up Asble on this server?", default=True):
            screen.note("Nothing was changed on the server.")
            return 1

    comment = f"asble-tunnel-{cid}"
    key_path = ssh_dir / f"tunnel-{options.name}"
    key_type, key_data = vs.tunnel_key(tools, key_path, comment, runner=runner)
    login_user = str(found.get("user", default=target.user))
    args = vs.remote_setup_args(plan, key_name=f"client-{cid}"[:40], login_user=login_user, key_type=key_type,
                                key_data=key_data, comment=comment, adapter=adapter is not None)
    screen.line()
    screen.step("Setting up (a few minutes: the downloads take longest)", 4, 4)
    screen.note("If the server asks for the password again, type it once more.")

    def sent(done: int, total: int) -> None:
        screen.note(f"  sending the code and the adapter: {done / total:.0%} of {total / 1e6:.0f} MB")

    status, result = vs.run_setup(tools, target, archive, args, sudo=not found.root, on_line=_Printer(screen),
                                  on_upload=sent, popen=popen)
    if status != 0 or not result or not result.get("key"):
        if status == 255:
            screen.error(f"the connection to {target.label} was lost or refused (ssh said why, above)")
        else:
            screen.error(f"the setup stopped on the server (exit status {status}); what it printed is above")
        screen.note("Run the same command again to continue: the steps already done are skipped.")
        return 1
    port = int(result.get("port") or plan.server_port)
    settings = SshSettings(host=target.host, user=target.user, port=target.port, identity=str(key_path),
                           remote_port=port)
    store = RemoteStore(home)
    store.add(options.name, f"http://127.0.0.1:{port}", key=str(result.pop("key")), ssh=settings)
    store.use(options.name)
    screen.line()
    screen.ok(f"Asble is set up on {target.label}: the {plan.profile} profile ({plan.model}), its server on "
              f"127.0.0.1:{port} there")
    screen.note(f"Saved on this computer as the server {options.name}; its API key is in "
                f"{store.key_path(options.name)}, readable by you only.")

    answered = True
    if options.test:
        screen.line()
        screen.note("Opening the SSH tunnel and asking a test question.  The first answer loads the model on the "
                    "server, so it takes longer than the next ones ...")
        try:
            shared_tunnel(settings, tools=tools)
            client = store.client(options.name)
            started = time.monotonic()
            reply = client.chat([{"role": "user", "content": TEST_QUESTION}], max_tokens=64, think=False,
                                private=True)
            seconds = time.monotonic() - started
            choice = as_dict((reply.get("choices") or [{}])[0])
            text = str(as_dict(choice.get("message")).get("content") or "").strip()
            label = str(as_dict(reply.get("asble")).get("model") or reply.get("model") or plan.model)
            screen.line(f"  you: {TEST_QUESTION}", "asble.dim")
            screen.line(f"  {label}: {text or '(an empty answer)'}")
            screen.note(f"  answered in {seconds:.0f} s, through the tunnel, by your server")
        except PlatformError as exc:
            answered = False
            screen.warn(f"Asble is set up, but the test question got no answer: {exc}")
            screen.note("asble remote test shows whether the server answers; run asble vps setup again to repair it.")

    screen.line()
    chat_hint = "asble remote chat" + ("" if _has_local_model(home) else "    (or just asble)")
    screen.panel("Ready" if answered else "Set up", [
        ("server", f"{target.label}; Asble's server on 127.0.0.1:{port} there, not reachable from the internet"),
        ("profile", f"{plan.profile}: {plan.model_title}"),
        ("on this computer", f"saved as {options.name} (asble remote list)"),
    ], notes=[
        f"chat:          {chat_hint}",
        'one question:  asble remote ask "your question"',
        f"browser chat:  asble vps tunnel {options.name}, then open the address it shows",
        f"update:        asble vps setup {options.address}  (sends this computer's Asble again)",
    ])
    return 0 if answered else 1


def run_vps_tunnel(screen: Any, home: Home, name: str | None, *, local_port: int | None = None,
                   wait: Callable[[], None] | None = None) -> int:
    """Keep the tunnel to a server that asble vps setup set up open, for the browser chat, until Ctrl-C."""
    from foundation_model.services.remote import RemoteStore
    from foundation_model.services.tunnel import free_local_port, open_tunnel

    store = RemoteStore(home)
    try:
        config = store.get(name)
        if config.ssh is None:
            raise PlatformError(f"{config.name} was not set up by asble vps setup (it is reached at {config.url}): "
                                "it needs no tunnel from here, or one you open yourself")
        port = local_port
        if port is None:
            port = 8000 if _port_free(8000) else free_local_port()
        tunnel = open_tunnel(config.ssh, local_port=port)
    except PlatformError as exc:
        screen.error(str(exc))
        return 1
    try:
        screen.ok(f"tunnel open: {tunnel.url} on this computer is Asble's server on {config.ssh.label}")
        screen.line(f"Browser chat: {tunnel.url}/chat")
        screen.note(f"It asks for the API key: the one in {store.key_path(config.name)} (open the file, copy the "
                    "line).  Keep this window open while you chat; Ctrl-C closes the tunnel.")
        if wait is not None:
            wait()
        else:
            while tunnel.alive():
                time.sleep(0.5)
            screen.warn(f"the tunnel closed: {tunnel.error_text().strip()[-300:] or 'ssh ended'}")
            return 1
    except KeyboardInterrupt:
        screen.line()
        screen.note("tunnel closed")
    finally:
        tunnel.close()
    return 0


def _port_free(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True

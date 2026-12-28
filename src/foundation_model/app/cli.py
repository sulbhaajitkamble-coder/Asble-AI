"""asble: chat with open AI models that run on your own computer.

    asble                         chat with your default model (or your server's, when no model is on this computer)
    asble setup                   where should Asble run: this computer, or your server (it asks, then sets it up)
    asble vps setup 203.0.113.10  set up Asble on your server over SSH from here, then chat with it: asble remote chat
    asble -small | -medium | -big | -huge | -coder | -think | -r1 | -smol | -tiny ...
                                  chat with that model (any catalog name works: asble -qwen3-4b)
    asble run [MODEL] "question"  answer once and exit; piped text is added (cat app.py | asble run coder "review this")
    asble code [FOLDER]           coding mode: talk about one folder's files; asks before it writes; /run runs only
                                  a command you allowed (asble workspace allow), after your yes
    asble models                  every model: size, memory, licence, installed or not, fits this computer or not
    asble pull MODEL              download, verify and convert a model (it shows the size and licence and asks first);
                                  medium also gets this project's fine-tuned adapter (--no-adapter: not)
    asble rm MODEL                delete an installed model
    asble info MODEL              where a model comes from: publisher, licence, revision, files and hashes
    asble default MODEL           the model plain `asble` starts
    asble doctor                  this computer: processor, memory, disk; which models fit
    asble bench [MODEL]           measure reading and writing speed on this computer
                                  (--save keeps the result; --history lists the saved ones, to compare machines)

-NAME means --model NAME when NAME is a model in the catalog.  The models are open models
trained by their publishers (Qwen, DeepSeek, Hugging Face); Asble downloads them only when you say
yes, checks every file against a pinned SHA-256, and runs them with its own engine on this
computer's CPU.  It never runs what a model writes by itself: in coding mode, /run runs only a
command you allowed for the folder, after your yes.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Sequence
from typing import Any

from foundation_model.app.catalog import CatalogError, find
from foundation_model.app.render import THEMES, resolve_theme
from foundation_model.app.store import InstalledModel, Store

__all__ = ["main", "rewrite_model_flags", "split_command"]

COMMANDS = ("chat", "run", "code", "models", "list", "pull", "rm", "info", "default", "doctor", "bench", "help",
            "setup")
VALUE_OPTIONS = {"-m", "--model", "--home", "--threads", "--context", "--temperature", "--top-p", "--top-k",
                 "--repetition-penalty", "--max-new-tokens", "--seed", "--max-seconds", "--system", "--adapter",
                 "--precision", "--dtype", "--think", "--prompt-tokens", "--new-tokens", "--label"}


def rewrite_model_flags(argv: Sequence[str]) -> list[str]:
    """``-big`` becomes ``--model big`` when ``big`` is a catalog name or alias (never short options)."""
    out: list[str] = []
    for index, token in enumerate(argv):
        if token == "--":
            out += argv[index:]
            break
        if token.startswith("-") and not token.startswith("--") and len(token) > 2 and find(token[1:]) is not None:
            out += ["--model", token[1:]]
        else:
            out.append(token)
    return out


def split_command(argv: Sequence[str]) -> tuple[str, list[str]]:
    """``(command, its arguments)``; the command is ``chat`` when none is named."""
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            break
        if token.startswith("-"):
            if token in VALUE_OPTIONS and "=" not in token:
                index += 1
            index += 1
            continue
        if token in COMMANDS:
            return token, [*argv[:index], *argv[index + 1:]]
        break
    return "chat", list(argv)


# ---------------------------------------------------------------------------------- parsers
def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-m", "--model", help="model name or alias (see `asble models`), or a checkpoint directory")
    parser.add_argument("--home", help="where models and settings are kept (default: $ASBLE_HOME, /opt/asble "
                                       "if writable, else ~/.local/share/asble)")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (default: all)")
    parser.add_argument("--plain", action="store_true", help="plain text output, no colours or panels")
    parser.add_argument("--theme", choices=THEMES,
                        help="colours: default (gold and white, for dark terminals), light (deep gold, for light "
                             "terminals) or high-contrast (only your terminal's own colours, with bold and underline, "
                             "never dim text); also $ASBLE_THEME, and /theme in a chat saves one")


def _chat_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("answers")
    group.add_argument("--temperature", type=float, help="0 = always the most likely word (default: the publisher's value)")
    group.add_argument("--top-p", type=float)
    group.add_argument("--top-k", type=int)
    group.add_argument("--repetition-penalty", type=float)
    group.add_argument("--max-new-tokens", type=int, help="longest answer in tokens (default 1024; code 2048; reasoning 4096)")
    group.add_argument("--greedy", action="store_true", help="no sampling: the same question gets the same answer")
    group.add_argument("--seed", type=int)
    group.add_argument("--max-seconds", type=float, default=1800.0, help="time limit for one answer (default 1800)")
    group.add_argument("--context", type=int, default=8192, help="conversation length in tokens (default 8192)")
    group.add_argument("--system", help="system prompt (default: an honest description of the model)")
    group.add_argument("--no-system", action="store_true", help="no system prompt")
    group.add_argument("--think", choices=["on", "off"], help="reasoning on or off, for models that can switch")
    group.add_argument("--hide-thinking", action="store_true", help="do not show the reasoning while it is written")
    group.add_argument("--adapter", help="LoRA adapter directory (trained on exactly this model)")
    group.add_argument("--no-adapter", action="store_true",
                       help="answer without the LoRA adapter (this project's fine-tune of medium)")
    group.add_argument("--no-history", action="store_true", help="keep no input history file")
    group.add_argument("--dtype", default="bfloat16", choices=["bfloat16"], help=argparse.SUPPRESS)  # accepted, as before
    group.add_argument("--stats", action="store_true", help=argparse.SUPPRESS)  # statistics are always shown now


def _tools_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tools", action="store_true",
                        help="let the model ask for the calculator, clock or text statistics; each call is shown and "
                             "runs only after you say yes (/tools in the chat)")


def build_parsers() -> dict[str, argparse.ArgumentParser]:
    doc = __doc__ or ""
    parsers: dict[str, argparse.ArgumentParser] = {}

    def make(name: str, help_text: str) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="asble" if name == "chat" else f"asble {name}", description=help_text,
                                         formatter_class=argparse.RawDescriptionHelpFormatter)
        _common(parser)
        parsers[name] = parser
        return parser

    chat = make("chat", doc)
    chat.add_argument("name", nargs="?", help=argparse.SUPPRESS)
    chat.add_argument("--version", action="store_true", help="print the version and exit")
    _chat_options(chat)
    _tools_option(chat)
    run = make("run", "Answer one question and exit. Piped text is added to the question.")
    run.add_argument("words", nargs="*", help="[MODEL] the question")
    run.add_argument("--show-thinking", action="store_true", help="also print the reasoning (to stderr)")
    code = make("code", "Coding mode: chat about the files of one folder.  /file attaches a file from it (never .env, "
                        "keys or credentials), /diff compares an answer's code with a file, /code saves it after "
                        "asking.  The code is never run by itself: /run runs only a command you allowed for "
                        "the folder (asble workspace allow), after your yes.")
    code.add_argument("folder", nargs="?", default=".", help="the project folder (default: this one)")
    _chat_options(code)
    _tools_option(code)
    run.add_argument("--stdin", action="store_true",
                     help="wait for piped text however long it takes (otherwise only text that starts within 2 s)")
    _chat_options(run)
    make("models", "List the models: size, memory, licence, installed or not, fits this computer or not.")
    parsers["list"] = parsers["models"]
    pull = make("pull", "Download, verify and convert a model. Shows the size and licence and asks first.")
    pull.add_argument("name", nargs="?", help="model name or alias (asble models lists them)")
    pull.add_argument("--precision", default="auto", choices=["auto", "bf16", "int8", "int4"],
                      help="how to store the weights (default: the most exact one that fits this computer's memory)")
    pull.add_argument("-y", "--yes", action="store_true", help="do not ask")
    pull.add_argument("--keep-download", action="store_true", help="keep the raw download after conversion")
    pull.add_argument("--no-adapter", action="store_true",
                      help="do not download the LoRA adapter this project published for the model (medium has one)")
    rm = make("rm", "Delete an installed model.")
    rm.add_argument("name", nargs="?", help="installed model")
    rm.add_argument("-y", "--yes", action="store_true", help="do not ask")
    make("info", "Where a model comes from: publisher, licence, revision, files and hashes.").add_argument(
        "name", nargs="?", help="model name or alias")
    make("default", "Set the model plain `asble` starts.").add_argument("name", nargs="?", help="installed model")
    make("doctor", "This computer: processor, memory, disk; which models fit.")
    bench = make("bench", "Measure reading and writing speed on this computer.")
    bench.add_argument("name", nargs="?", help="installed model (default: the default model)")
    bench.add_argument("--prompt-tokens", type=int, default=512)
    bench.add_argument("--new-tokens", type=int, default=64)
    bench.add_argument("--save", action="store_true",
                       help="keep the result in the bench history and compare it with the last one measured the same way")
    bench.add_argument("--history", action="store_true",
                       help="list the saved results instead of measuring (no model is loaded); MODEL shows only its own")
    bench.add_argument("--label", metavar="MACHINE",
                       help="this machine's name in the history (default: its host name); with --history, only its results")
    bench.add_argument("--json", action="store_true", help="print the result, or the saved results, as JSON")
    _chat_options(bench)
    make("help", doc).add_argument("topic", nargs="?", help="a command or group, such as server, profile or remote")
    make("setup", "Where should Asble run? On this computer (a model is downloaded here) or on your server "
                  "(asble vps setup ADDRESS, over SSH).  It asks, then sets that up.")
    return parsers


def chat_options(args: argparse.Namespace) -> Any:
    from foundation_model.app.chat import ChatOptions

    return ChatOptions(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                       repetition_penalty=args.repetition_penalty, max_new_tokens=args.max_new_tokens,
                       greedy=args.greedy, seed=args.seed, max_seconds=args.max_seconds, system=args.system,
                       no_system=args.no_system, think=None if args.think is None else args.think == "on",
                       context=args.context, threads=args.threads, adapter=args.adapter, no_adapter=args.no_adapter,
                       no_history=getattr(args, "no_history", False), show_reasoning=not args.hide_thinking,
                       workspace=getattr(args, "workspace", None), tools=getattr(args, "tools", False))


# ---------------------------------------------------------------------------------- choosing a model
def recommend(host: Any) -> Any:
    from foundation_model.app.catalog import resolve
    from foundation_model.app.system import fit

    for alias in ("medium", "small", "tiny"):
        model = resolve(alias)
        if fit(model, "bf16", host) in ("yes", "unknown"):
            return model
    return resolve("tiny")


def _engine_installed() -> bool:
    """True if PyTorch, which runs the models on this computer, is installed."""
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def _engine_missing(screen: Any) -> bool:
    """True, after saying what to do instead, when no model can run on this computer: a
    client-only installation has no PyTorch and talks to an Asble server."""
    if _engine_installed():
        return False
    screen.error("Asble's engine (PyTorch) is not installed on this computer, so models cannot run here: "
                 "this is a client-only installation.\n"
                 "Talk to your Asble server instead: asble remote chat  (set one up from here with: asble vps setup "
                 "ADDRESS, or add one with: asble remote add NAME URL)\n"
                 'To run models on this computer too: pip install "foundation-model[torch]", or the full installer.')
    return True


def choose_model(screen: Any, store: Store, spec: str | None, *, with_adapter: bool = True,
                 brand: bool = True) -> InstalledModel | None:
    """The installed model to use: ``spec``, else the default; offers a download when needed."""
    from foundation_model.app.chat import find_model
    from foundation_model.app.commands import offer_pull, show_models

    if _engine_missing(screen):  # before offering a download that could not run here
        return None
    if spec:
        try:
            installed, entry = find_model(store, spec)
        except CatalogError as exc:
            screen.error(str(exc))
            return None
        if installed is not None:
            return installed
        assert entry is not None
        screen.note(f"{entry.name} is not installed yet.")
        return offer_pull(screen, store, entry, with_adapter=with_adapter)
    default = store.default_model()
    if default:
        installed = store.get(default)
        if installed is not None:
            return installed
        screen.warn(f"The default model {default} is not installed any more.")
    from foundation_model.app.system import machine

    host = machine()
    if brand:
        screen.brand("Open AI models that run on this computer.")
    screen.line()
    screen.note("No model is installed yet. These are the models; any of them can be downloaded later with asble pull.")
    show_models(screen, store, host=host)
    model = recommend(host)
    if not screen.interactive:
        screen.error(f"No model is installed. Download one first, for example: asble pull {model.aliases[0]}")
        return None
    screen.line(f"Suggested for this computer: {model.aliases[0]} ({model.title}).")
    return offer_pull(screen, store, model, with_adapter=with_adapter)


# ---------------------------------------------------------------------------------- commands
def _open_app(args: argparse.Namespace, store: Store, screen: Any, spec: str | None) -> Any:
    from foundation_model.app.chat import ChatApp, ModelUnavailable
    from foundation_model.core.errors import FoundationModelError

    installed = choose_model(screen, store, spec, with_adapter=not args.no_adapter)
    if installed is None:
        return None
    app = ChatApp(store, screen, chat_options(args))
    try:
        app.open(installed)
    except (ModelUnavailable, FoundationModelError, OSError, ValueError) as exc:
        screen.error(f"Could not load {installed.name}: {exc}")
        return None
    return app


def _local_ready(store: Store) -> bool:
    """True when a model can run on this computer: PyTorch is there and a model is installed."""
    return _engine_installed() and bool(store.installed())


def _selected_remote(store: Store) -> str | None:
    from foundation_model.services.paths import Home
    from foundation_model.services.remote import RemoteStore

    return RemoteStore(Home.of(store)).selected_name()


def _chat_with_remote(args: argparse.Namespace, store: Store, name: str) -> int:
    from foundation_model.app import groups

    return groups.dispatch(["remote", "chat", "--server", name, *(["--home", str(store.home)] if args.home else [])])


def _where_to_run(args: argparse.Namespace, store: Store, screen: Any) -> tuple[str, Any]:
    """Ask where Asble should run and set that up: ``("here", model or None)`` or ``("vps", exit status)``."""
    from foundation_model.app.vps_flow import SetupOptions, run_vps_setup
    from foundation_model.services.paths import Home

    screen.line()
    screen.line("Where should Asble run?", "asble.title")
    screen.line("  1  This computer      the model runs here, and nothing you type leaves this computer")
    screen.line("  2  My server (VPS)    give its IP address: Asble sets itself up there over SSH, and you chat")
    screen.line("                        with it from here")
    choice = None
    while choice not in ("1", "2"):
        choice = screen.ask("Type 1 or 2", default="1")
        if choice is None:
            return "here", None
        if choice not in ("1", "2"):
            screen.warn("type 1 for this computer or 2 for your server")
    if choice == "1":
        return "here", choose_model(screen, store, None, with_adapter=not getattr(args, "no_adapter", False),
                                    brand=False)
    address = screen.ask("The server's IP address (or host name)")
    if not address:
        return "vps", 1
    user = None if "@" in address else screen.ask("The user to log in as", default="root")
    if user is None and "@" not in address:
        return "vps", 1
    return "vps", run_vps_setup(screen, Home.of(store), SetupOptions(address=address, user=user), show_brand=False)


def cmd_setup(args: argparse.Namespace, store: Store, screen: Any) -> int:
    """asble setup: run Asble on this computer or on your server, and set that up."""
    screen.brand("Your own AI, on your own machine.")
    if not screen.interactive:
        screen.error("asble setup asks a few questions: run it in a terminal.  Without questions: asble pull NAME "
                     "(a model for this computer) or asble vps setup ADDRESS (your server)")
        return 2
    where, outcome = _where_to_run(args, store, screen)
    if where == "vps":
        return int(outcome)
    if outcome is None:
        return 1
    screen.ok(f"{outcome.name} is ready on this computer: start a chat with asble")
    return 0


def cmd_chat(args: argparse.Namespace, store: Store, screen: Any) -> int:
    if args.version:
        from foundation_model import __version__

        screen.line(f"asble {__version__}")
        return 0
    spec = args.model or args.name or os.environ.get("ASBLE_MODEL")
    if spec is None and not _local_ready(store):
        remote = _selected_remote(store)
        if remote is not None:  # nothing runs here, and a server is set up: plain asble chats with it
            return _chat_with_remote(args, store, remote)
        if screen.interactive and _engine_installed():
            screen.brand("Your own AI, on your own machine.")
            where, outcome = _where_to_run(args, store, screen)
            if where == "vps":
                return _chat_with_remote(args, store, _selected_remote(store) or "vps") if outcome == 0 else int(outcome)
            if outcome is None:
                return 2
            spec = outcome.name
    app = _open_app(args, store, screen, spec)
    return 2 if app is None else int(app.run())


def cmd_code(args: argparse.Namespace, store: Store, screen: Any) -> int:
    """Coding mode: the chat, bound to one folder (app/workspace.py says what it may read and write)."""
    from foundation_model.app.workspace import Workspace, WorkspaceError

    try:
        workspace = Workspace.open(args.folder, home=store.home)
    except WorkspaceError as exc:
        screen.error(f"asble code: {exc}")
        return 2
    args.workspace = str(workspace.root)
    spec = args.model or os.environ.get("ASBLE_MODEL")
    if spec is None and _engine_installed():
        coder = next((m for m in store.installed() if m.name == "qwen2.5-coder-1.5b"), None)
        if coder is not None:
            spec = coder.name  # the catalog's model trained for code, when it is installed
            screen.note("Using coder (Qwen2.5-Coder-1.5B-Instruct), the installed model trained for code; "
                        "-m NAME picks another.")
    app = _open_app(args, store, screen, spec)
    return 2 if app is None else int(app.run())


def cmd_run(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.chat import find_model, footer_text
    from foundation_model.app.commands import stdin_text
    from foundation_model.core.errors import FoundationModelError

    words = list(args.words)
    spec = args.model
    piped = stdin_text(wait=None) if args.stdin else stdin_text()
    if spec is None and words and (len(words) > 1 or piped):
        try:
            find_model(store, words[0])  # the first word names a model
            spec = words.pop(0)
        except CatalogError:
            pass
    prompt = " ".join(words).strip()
    if piped:
        prompt = f"{prompt}\n\n{piped}" if prompt else piped
    if not prompt:
        screen.error('Nothing to ask: asble run [MODEL] "your question" (or pipe text in).')
        return 2
    app = _open_app(args, store, screen, spec or os.environ.get("ASBLE_MODEL"))
    if app is None:
        return 2
    try:
        with screen.reply(app.model.label if screen.rich else None,
                          show_reasoning=screen.rich and not args.hide_thinking,
                          reasoning_out=sys.stderr if args.show_thinking else None) as view:
            turn = app.session.ask(prompt, view)
            view.finish(footer_text(turn, app.session) if screen.rich else None)
        if args.stats and not screen.rich:  # the answer stays alone on stdout, for scripts
            print(footer_text(turn, app.session), file=sys.stderr)
    except FoundationModelError as exc:
        screen.error(str(exc))
        return 1
    return 0 if turn.answer and not turn.stopped else 1


def cmd_models(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.commands import show_models

    show_models(screen, store)
    return 0


def _need_name(screen: Any, args: argparse.Namespace, command: str) -> str | None:
    name = getattr(args, "name", None) or args.model
    if not name:
        screen.error(f"Which model? asble {command} NAME (asble models lists them)")
    return name


def cmd_pull(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.catalog import resolve
    from foundation_model.app.commands import offer_pull

    name = _need_name(screen, args, "pull")
    if name is None:
        return 2
    try:
        model = resolve(name)
    except CatalogError as exc:
        screen.error(str(exc))
        return 2
    if _engine_missing(screen):  # converting a download needs it; do not download gigabytes first
        return 1
    there_before = {copy.path for copy in store.installed()}
    installed = offer_pull(screen, store, model, precision=args.precision, assume_yes=args.yes,
                           keep_download=args.keep_download, with_adapter=not args.no_adapter)
    if installed is None:
        return 1
    if installed.path not in there_before:
        from foundation_model.app.groups import record_change
        from foundation_model.services.paths import Home

        record_change(Home.of(store), "pull", warn=screen.warn, model=installed.name, precision=installed.precision)
    alias = model.aliases[0] if model.aliases else model.name
    screen.note(f"Chat with it: asble -{alias}")
    return 0


def cmd_rm(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.commands import remove

    name = _need_name(screen, args, "rm")
    return 2 if name is None else remove(screen, store, name, assume_yes=args.yes)


def cmd_info(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.commands import info

    name = _need_name(screen, args, "info")
    return 2 if name is None else info(screen, store, name)


def cmd_default(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.commands import set_default

    name = getattr(args, "name", None) or args.model
    if not name:
        screen.line(f"Default model: {store.default_model() or '(none installed)'}")
        return 0
    return set_default(screen, store, name)


def cmd_doctor(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.commands import doctor

    return doctor(screen, store)


def cmd_bench(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app.commands import bench, bench_history

    if args.history:
        if args.save:
            screen.error("--history lists the saved results and --save measures a new one: use one at a time.")
            return 2
        return bench_history(screen, store.home, model=args.name or args.model, label=args.label, as_json=args.json)
    app = _open_app(args, store, screen, args.name or args.model or os.environ.get("ASBLE_MODEL"))
    if app is None:
        return 2
    return bench(screen, app, prompt_tokens=args.prompt_tokens, new_tokens=args.new_tokens,
                 save_home=store.home if args.save else None, label=args.label, as_json=args.json)


def cmd_help(args: argparse.Namespace, store: Store, screen: Any) -> int:
    from foundation_model.app import groups

    topic = getattr(args, "topic", None)
    if topic in groups.group_names():
        screen.line(groups.group_help(topic).rstrip())
        return 0
    if topic in COMMANDS:
        screen.line(build_parsers()[topic].format_help().rstrip())
        return 0
    by_letter = groups.letter_help(topic) if topic else None
    if by_letter:
        screen.line(by_letter.rstrip())
        return 0
    if topic:
        close = groups.suggest(topic)
        screen.line(f"no command or group {topic!r}" + (f"; did you mean {' or '.join(close)}?" if close else ""))
        return 2
    screen.line((__doc__ or "").strip() + "\n\n" + groups.overview(include_start=False))
    return 0


HANDLERS = {"chat": cmd_chat, "run": cmd_run, "code": cmd_code, "models": cmd_models, "list": cmd_models, "pull": cmd_pull,
            "rm": cmd_rm, "info": cmd_info, "default": cmd_default, "doctor": cmd_doctor, "bench": cmd_bench,
            "help": cmd_help, "setup": cmd_setup}


def main(argv: Sequence[str] | None = None) -> int:
    from foundation_model.app.screen import make_screen

    for stream in (sys.stdout, sys.stderr):  # a model can write any character; never crash on a narrow pipe
        if stream is not None and "utf" not in str(getattr(stream, "encoding", "utf-8")).lower():
            with contextlib.suppress(AttributeError, ValueError):
                stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    raw = list(sys.argv[1:] if argv is None else argv)
    from foundation_model.app import groups

    if raw and raw[0] in groups.group_names():  # asble server ..., asble profile ..., asble remote ...
        return groups.dispatch(raw)
    if raw and not raw[0].startswith("-") and raw[0] not in COMMANDS and _unknown_word(raw[0]):
        close = groups.suggest(raw[0])
        if close:
            print(f"asble: no command, group or model {raw[0]!r}; did you mean {' or '.join(close)}?  (asble help)",
                  file=sys.stderr)
            return 2
    tokens = rewrite_model_flags(raw)
    command, rest = split_command(tokens)
    parser = build_parsers()[command]
    # `asble run medium --greedy "question"`: options may come between the words (argparse would
    # otherwise stop collecting the words at the first option).
    args = parser.parse_intermixed_args(rest) if command == "run" else parser.parse_args(rest)
    store = Store(args.home) if args.home else Store()
    theme, warnings = resolve_theme(args.theme, store.load_settings())
    for warning in warnings:
        print(f"asble: {warning}", file=sys.stderr)
    screen = make_screen(plain=args.plain, theme=theme)
    try:
        return int(HANDLERS[command](args, store, screen))
    except KeyboardInterrupt:
        screen.line("")
        return 130
    except ModuleNotFoundError as exc:  # PyTorch is not installed (a client-only installation), for example
        message = groups.missing_package_message(exc, "asble")
        if message is None:
            raise
        print(message, file=sys.stderr)
        return 1
    except BrokenPipeError:  # the reader (head, less) stopped reading: not an error of this command
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0



def _unknown_word(word: str) -> bool:
    """True if ``word`` is neither a model in the catalog, an installed model, nor a path."""
    if os.path.exists(os.path.expanduser(word)):
        return False
    try:
        if find(word) is not None:
            return False
    except CatalogError:
        pass
    return True


if __name__ == "__main__":  # pragma: no cover

    raise SystemExit(main())

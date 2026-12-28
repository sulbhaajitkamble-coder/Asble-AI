"""The input line of the terminal chat (prompt_toolkit).

* Enter sends; Alt+Enter, or a line that ends with a backslash, starts a new line.  Pasted text
  stays one message, however many lines it has.
* Up/Down walk the history and Ctrl+R searches it.  The history file (``ASBLE_HOME/history``) is
  readable by this user only; ``--no-history`` keeps nothing.
* Tab completes slash commands, model names and file paths.
* Ctrl+X Ctrl+E edits the message in ``$EDITOR``.
* The bottom line shows the model, its precision, how much of the context is used and the speed.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

__all__ = ["COMMANDS", "SlashCompleter", "make_prompt", "prompt_color_depth", "prompt_style", "style_prompt"]

COMMANDS: dict[str, str] = {
    "/help": "list the commands",
    "/model": "/model NAME  switch model",
    "/models": "list the models",
    "/new": "start a new conversation",
    "/clear": "clear the screen and start a new conversation",
    "/compact": "/compact [N]  replace all but the last N exchanges (1 if not given) with a summary the model writes",
    "/system": "/system TEXT  set the system prompt (/system off: none)",
    "/temp": "/temp X  temperature: 0 always picks the most likely word",
    "/max": "/max N  longest answer, in tokens",
    "/think": "/think on|off|show  reasoning on or off, or show the last reasoning",
    "/file": "/file PATH  attach a text file to your next message",
    "/save": "/save [PATH]  save the conversation as Markdown",
    "/code": "/code [N] PATH  save a code block of the last answer to a file (asks first); /code all  save every "
             "block to the file the answer names, as one change (/code 1 3, /code 2=PATH: some of them)",
    "/diff": "/diff [N] PATH  compare a code block of the last answer with a file (writes nothing); /diff all  "
             "every block against the file the answer names",
    "/undo-write": "put back what the last /code or /save replaced, or remove the file it created; after /code all, "
                   "every file of that change (asks first; twice to delete a file or lose later edits)",
    "/ls": "/ls [FOLDER]  list the workspace's files (coding mode: asble code FOLDER)",
    "/map": "/map [FOLDER]  attach a short map of the workspace's files and code to your next message",
    "/git": "/git status|diff [PATH]  the workspace's Git state, or its changes since the last commit (read-only)",
    "/run": "/run [NAME]  run a command you allowed for this workspace (asble workspace allow), after your yes",
    "/copy": "/copy [N]  copy the last answer, or its code block N, to the clipboard",
    "/tools": "/tools on|off  let the model ask for the calculator, clock or text statistics (each call asks you)",
    "/theme": "/theme [default|light|high-contrast]  colours: gold on dark, gold on light, or only your terminal's own (saved)",
    "/retry": "ask the last question again",
    "/undo": "forget the last exchange",
    "/stats": "speed and token counts",
    "/info": "where this model comes from",
    "/exit": "quit (also Ctrl+D)",
}


def _run_names(app: Any) -> list[str]:
    """The names /run can run: the commands allowed for the chat's workspace."""
    workspace = getattr(app, "workspace", None)
    if workspace is None:
        return []
    from foundation_model.app.workspace_commands import allowed_commands
    from foundation_model.services.paths import Home, PlatformError

    try:
        return list(allowed_commands(Home.of(app.store).root, workspace.root))
    except (OSError, ValueError, PlatformError):  # completion never breaks the input line
        return []


def _model_names(app: Any) -> list[tuple[str, str]]:
    from foundation_model.app.catalog import CATALOG

    installed = {m.name for m in app.store.installed()}
    names: list[tuple[str, str]] = []
    for model in CATALOG:
        meta = ("installed · " if model.name in installed else "") + model.title
        names += [(alias, meta) for alias in model.aliases]
        names.append((model.name, meta))
    return names


try:
    from prompt_toolkit.completion import CompleteEvent, Completer, Completion, PathCompleter
    from prompt_toolkit.document import Document
except ImportError:  # pragma: no cover - the plain interface is used instead
    Completer = object  # type: ignore[assignment,misc]


class SlashCompleter(Completer):  # type: ignore[misc,valid-type]
    def __init__(self, app: Any) -> None:
        self.app = app
        self.paths = PathCompleter(expanduser=True)

    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/") or "\n" in text:
            return
        if " " not in text:
            for command, meta in COMMANDS.items():
                if command.startswith(text):
                    yield Completion(command, start_position=-len(text), display_meta=meta)
            return
        command, _, arg = text.partition(" ")
        if command == "/model":
            for name, meta in _model_names(self.app):
                if name.startswith(arg.strip().lower()):
                    yield Completion(name, start_position=-len(arg), display_meta=meta)
        elif command == "/think":
            for option in ("on", "off", "show"):
                if option.startswith(arg):
                    yield Completion(option, start_position=-len(arg))
        elif command == "/run":
            for name in _run_names(self.app):
                if name.startswith(arg.strip()):
                    yield Completion(name, start_position=-len(arg))
        elif command == "/git":
            head, space, rest = arg.partition(" ")
            if not space:
                for option in ("status", "diff"):
                    if option.startswith(head):
                        yield Completion(option, start_position=-len(head))
            elif head == "diff":
                yield from self.paths.get_completions(Document(rest, len(rest)), complete_event)
        elif command in ("/file", "/save", "/code", "/diff", "/ls", "/map"):
            if command in ("/code", "/diff"):
                head, space, rest = arg.partition(" ")
                number, equals, path = arg.rpartition(" ")[2].partition("=")
                if equals and number.isdigit():
                    arg = path  # /code 2=PATH
                elif head.isdigit() and space:
                    arg = rest  # /code N PATH
                elif not space and arg and "all".startswith(arg.lower()):
                    yield Completion("all", start_position=-len(arg))
            sub = Document(arg, len(arg))
            yield from self.paths.get_completions(sub, complete_event)


def prompt_style(theme: str = "default") -> Any:
    """The input line's colours.  The high-contrast one has none: it uses bold, italic, underline and
    reverse video, and :func:`prompt_color_depth` makes prompt_toolkit write no colour at all."""
    from prompt_toolkit.styles import Style

    from foundation_model.app.render import DARK_GREY, DEEP_GOLD, GOLD, GOLD_SOFT, GREY, HIGH_CONTRAST, LIGHT

    if theme == LIGHT:  # dark text on light menus; the deep gold is 4.9:1 on white
        return Style.from_dict({
            "prompt": f"bold {DEEP_GOLD}", "continuation": DARK_GREY, "bottom-toolbar": f"noreverse {DARK_GREY}",
            "bottom-toolbar.accent": f"bold {DEEP_GOLD}", "placeholder": DARK_GREY,
            "completion-menu.completion": "bg:#f3efe3 #1a1a1a",
            "completion-menu.completion.current": f"bg:{DEEP_GOLD} #ffffff bold",
            "completion-menu.meta.completion": "bg:#f8f6ef #4a4a4a",
            "completion-menu.meta.completion.current": "bg:#e9e2cc #1a1a1a",
            "scrollbar.background": "bg:#e9e2cc", "scrollbar.button": f"bg:{DEEP_GOLD}",
            "auto-suggestion": f"{DARK_GREY} italic",
        })
    if theme == HIGH_CONTRAST:
        return Style.from_dict({
            "prompt": "bold", "continuation": "", "bottom-toolbar": "reverse", "bottom-toolbar.accent": "bold",
            "placeholder": "italic", "auto-suggestion": "underline", "completion-menu.completion": "noreverse",
            "completion-menu.completion.current": "reverse bold", "completion-menu.meta.completion": "noreverse",
            "completion-menu.meta.completion.current": "reverse", "scrollbar.background": "",
            "scrollbar.button": "reverse",
        })
    return Style.from_dict({  # gold and white on dark menus
        "prompt": f"bold {GOLD}", "continuation": GREY, "bottom-toolbar": f"noreverse {GREY}",
        "bottom-toolbar.accent": f"bold {GOLD}", "placeholder": GREY,
        "completion-menu.completion": "bg:#1c1c1c #ededed", "completion-menu.completion.current": f"bg:{GOLD} #111111 bold",
        "completion-menu.meta.completion": "bg:#161616 #a8a8a8", "completion-menu.meta.completion.current": "bg:#2a2a2a #ededed",
        "scrollbar.background": "bg:#2a2a2a", "scrollbar.button": f"bg:{GOLD_SOFT}", "auto-suggestion": f"{GREY} italic",
    })


def prompt_color_depth(theme: str = "default") -> Any:
    """None (the terminal's own depth) for the default theme; one bit, no colours, for high contrast."""
    from prompt_toolkit.output import ColorDepth

    from foundation_model.app.render import HIGH_CONTRAST

    return ColorDepth.DEPTH_1_BIT if theme == HIGH_CONTRAST else None


def style_prompt(session: Any, theme: str) -> None:
    """Give an input line made by :func:`make_prompt` another theme (it takes effect at once)."""
    session.style = prompt_style(theme)
    session.color_depth = prompt_color_depth(theme)


def make_prompt(app: Any, *, theme: str = "default") -> Any:
    """A prompt_toolkit session for ``app`` (a :class:`~foundation_model.app.chat.ChatApp`)."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add("enter", filter=Condition(lambda: _ends_with_backslash(app)))
    def _continue(event: Any) -> None:
        buffer = event.current_buffer
        buffer.delete_before_cursor(1)
        buffer.insert_text("\n")

    def toolbar() -> FormattedText:
        return FormattedText(app.toolbar_parts())

    history = InMemoryHistory() if app.no_history else FileHistory(str(app.store.ensure_private_history()))
    session: Any = PromptSession(
        message=FormattedText([("class:prompt", "› ")]),
        multiline=False, history=history, auto_suggest=AutoSuggestFromHistory(), completer=SlashCompleter(app),
        complete_while_typing=True, key_bindings=bindings, bottom_toolbar=toolbar, style=prompt_style(theme),
        color_depth=prompt_color_depth(theme),
        prompt_continuation=lambda width, line, wrap: FormattedText([("class:continuation", "· ".rjust(width))]),
        placeholder=FormattedText([("class:placeholder", "Ask anything · /help for commands · Alt+Enter for a new line")]),
        enable_open_in_editor=True, mouse_support=False, reserve_space_for_menu=6,
    )
    app._prompt_session = session
    return session


def _ends_with_backslash(app: Any) -> bool:
    session = getattr(app, "_prompt_session", None)
    if session is None:
        return False
    buffer = session.default_buffer
    return buffer.document.is_cursor_at_the_end and buffer.text.endswith("\\")

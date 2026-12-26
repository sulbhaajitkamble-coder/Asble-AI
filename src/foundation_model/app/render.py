"""Terminal rendering: the themes, streamed Markdown replies with live reasoning, tables.

:class:`MarkdownBlocks` and :func:`resolve_theme` are plain logic (tested on their own).  The rest
needs ``rich``, which is imported only when a terminal interface is used.

Two themes: ``default`` (purple and grey accents, made for dark terminal backgrounds) and
``high-contrast``, which uses no colour at all, only the terminal's own text and background colours,
with bold, underline, italic and reverse video for emphasis and never dim text.  Its consoles are
made with rich's ``no_color``, which takes the colour out of everything they print, code blocks and
progress bars included.  In both themes a symbol or a word, never a colour alone, says what a line is
(``✓``, ``!``, ``✗``, "yes", "tight", "no").

While a reply is written, finished Markdown blocks (a paragraph, a list, a closed code block)
are printed once, above a small live area, and never redrawn; only the unfinished last block is
redrawn as it grows.  The live area shows at most a screenful, so long code blocks scroll there
instead of flickering, and are printed in full once they are closed.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from typing import Any

__all__ = ["ACCENT", "DEFAULT_THEME", "HIGH_CONTRAST", "THEMES", "THEME_ENV", "THEME_HELP", "THEME_SETTING",
           "MarkdownBlocks", "ReplyView", "apply_theme", "code_theme_for", "make_console", "markdown_lines",
           "print_markdown", "resolve_theme", "theme_styles"]

ACCENT = "#a78bfa"
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")

DEFAULT_THEME = "default"
HIGH_CONTRAST = "high-contrast"
THEMES = (DEFAULT_THEME, HIGH_CONTRAST)
THEME_ENV = "ASBLE_THEME"
THEME_SETTING = "theme"  # in the model store's settings.json, written by /theme in a chat
THEME_HELP = {
    DEFAULT_THEME: "purple and grey accents, made for dark terminal backgrounds",
    HIGH_CONTRAST: "no colours: only your terminal's own text and background colours, with bold, underline and "
                   "reverse video, never dim text",
}
_CODE_THEMES = {DEFAULT_THEME: "monokai", HIGH_CONTRAST: "bw"}  # bw: bold keywords, italic comments and strings

_DEFAULT_STYLES = {
    "asble.accent": f"bold {ACCENT}", "asble.brand": f"bold {ACCENT}", "asble.dim": "grey58",
    "asble.think": "grey54 italic", "asble.ok": "green", "asble.warn": "yellow", "asble.err": "bold red",
    "asble.key": "bold", "asble.user": "bold", "asble.border": ACCENT, "markdown.code": f"bold {ACCENT}",
    "markdown.link": ACCENT, "markdown.h1": f"bold {ACCENT}", "markdown.h2": "bold underline",
}
_HIGH_CONTRAST_STYLES = {
    "asble.accent": "bold", "asble.brand": "bold", "asble.dim": "none", "asble.think": "italic", "asble.ok": "bold",
    "asble.warn": "bold", "asble.err": "bold reverse", "asble.key": "bold", "asble.user": "bold",
    "asble.border": "none", "markdown.code": "bold", "markdown.code_block": "none", "markdown.block_quote": "italic",
    "markdown.link": "underline", "markdown.link_url": "underline", "markdown.h1": "bold underline",
    "markdown.h2": "bold underline", "markdown.h3": "bold", "markdown.h4": "bold", "markdown.h5": "underline",
    "markdown.item.bullet": "bold", "markdown.item.number": "bold", "markdown.table.header": "bold",
}


def resolve_theme(option: str | None = None, saved: Mapping[str, Any] | None = None,
                  environ: Mapping[str, str] | None = None) -> tuple[str, list[str]]:
    """The theme to use: ``--theme``, else $ASBLE_THEME, else the one saved with /theme, else the default.

    A choice that names no theme is passed over with a warning (the second value), and the next one is used."""
    env = os.environ if environ is None else environ
    warnings: list[str] = []
    for source, value in (("--theme", option), (THEME_ENV, env.get(THEME_ENV)),
                          ("the theme saved with /theme", (saved or {}).get(THEME_SETTING))):
        if value is None or not str(value).strip():
            continue
        name = str(value).strip().lower()
        if name in THEMES:
            return name, warnings
        warnings.append(f"{source} {str(value)!r} is not a theme (choose {' or '.join(THEMES)}), so it was not used")
    return DEFAULT_THEME, warnings


def theme_styles(name: str) -> dict[str, Any]:
    """Every style of a theme, by name.  The high-contrast one also has each of rich's own styles,
    with its colour and dimming taken out, so that none of them is inherited with a colour."""
    if name == DEFAULT_THEME:
        return dict(_DEFAULT_STYLES)
    if name != HIGH_CONTRAST:
        raise ValueError(f"no theme {name!r}; the themes are {', '.join(THEMES)}")
    from rich.default_styles import DEFAULT_STYLES
    from rich.style import Style

    def plain(style: Any) -> Any:
        style = Style.parse(style) if isinstance(style, str) else style
        return Style(bold=style.bold, italic=style.italic, underline=style.underline, blink=style.blink,
                     blink2=style.blink2, reverse=style.reverse, conceal=style.conceal, strike=style.strike,
                     underline2=style.underline2, frame=style.frame, encircle=style.encircle, overline=style.overline)

    return {**{key: plain(style) for key, style in DEFAULT_STYLES.items()}, **_HIGH_CONTRAST_STYLES}


def _rich_theme(name: str) -> Any:
    from rich.theme import Theme

    return Theme(theme_styles(name), inherit=name == DEFAULT_THEME)


def code_theme_for(console: Any) -> str:
    """The colours of code blocks on this console, after its theme."""
    return _CODE_THEMES.get(getattr(console, "asble_theme", DEFAULT_THEME), _CODE_THEMES[DEFAULT_THEME])


class MarkdownBlocks:
    """Cuts a streamed Markdown text into finished blocks and an unfinished tail.

    A block ends at a blank line outside a code fence, or where a code fence closes.
    """

    def __init__(self) -> None:
        self._lines: list[str] = []  # lines of the unfinished block
        self._partial = ""  # the current line, not yet ended
        self._fence: str | None = None

    def feed(self, text: str) -> list[str]:
        """The blocks that ``text`` finishes."""
        done: list[str] = []
        *lines, self._partial = (self._partial + text).split("\n")
        for line in lines:
            if self._fence is not None:
                self._lines.append(line)
                stripped = line.strip()
                if stripped and set(stripped) == {self._fence[0]} and len(stripped) >= len(self._fence):
                    self._fence = None
                    done.append(self._take())
                continue
            match = _FENCE.match(line)
            if match:
                self._fence = match.group(1)
                self._lines.append(line)
            elif line.strip():
                self._lines.append(line)
            elif self._lines:
                done.append(self._take())
        return done

    def _take(self) -> str:
        block, self._lines = "\n".join(self._lines), []
        return block

    @property
    def tail(self) -> str:
        """The unfinished block, as far as it has arrived."""
        return "\n".join([*self._lines, self._partial]).strip("\n")

    @property
    def in_code(self) -> bool:
        return self._fence is not None

    def finish(self) -> str:
        """The rest, at the end of the text."""
        rest, self._lines, self._partial, self._fence = self.tail, [], "", None
        return rest


# ---------------------------------------------------------------------------------- rich
def make_console(theme: str | None = None, **kwargs: Any) -> Any:
    """A rich console with one of the :data:`THEMES` (the default one if none is given)."""
    from rich.console import Console

    name = theme or DEFAULT_THEME
    if name == HIGH_CONTRAST:
        kwargs["no_color"] = True  # no colour from anything printed: inline styles, code blocks, progress bars
    console: Any = Console(theme=_rich_theme(name), highlight=False, **kwargs)
    console.asble_theme = name
    return console


def apply_theme(console: Any, name: str) -> None:
    """Change the theme of a console made by :func:`make_console` (``/theme`` in a chat)."""
    if getattr(console, "asble_pushed", False):
        console.pop_theme()
    console.push_theme(_rich_theme(name), inherit=False)  # the whole theme: nothing of the previous one is kept
    console.asble_pushed = True
    console.no_color = name == HIGH_CONTRAST or os.environ.get("NO_COLOR", "") != ""  # as rich reads NO_COLOR
    console.asble_theme = name


def markdown_lines(console: Any, text: str, *, code_theme: str | None = None, width: int | None = None) -> list[Any]:
    """``text`` rendered as Markdown, without blank lines around it (code padding is kept)."""
    from rich.markdown import Markdown

    options = console.options if width is None else console.options.update_width(width)
    lines = console.render_lines(Markdown(text, code_theme=code_theme or code_theme_for(console)), options, pad=False)

    def spacer(line: list[Any]) -> bool:
        return all(not seg.text.strip() and (seg.style is None or seg.style.bgcolor is None) for seg in line)

    while lines and spacer(lines[0]):
        lines.pop(0)
    while lines and spacer(lines[-1]):
        lines.pop()
    return lines


class _Lines:
    """Pre-rendered lines as a renderable (optionally only the last ``limit``)."""

    def __init__(self, lines: list[Any], limit: int | None = None) -> None:
        self.lines = lines if limit is None else lines[-limit:]
        self.hidden = 0 if limit is None else max(0, len(lines) - limit)

    def __rich_console__(self, console: Any, options: Any) -> Any:
        from rich.segment import Segment
        from rich.text import Text

        if self.hidden:
            yield Text(f"  ↑ {self.hidden} more lines", style="asble.dim")
        for line in self.lines:
            yield from line
            yield Segment.line()


def print_markdown(console: Any, text: str, *, code_theme: str | None = None) -> None:
    console.print(_Lines(markdown_lines(console, text, code_theme=code_theme)))


def _elapsed(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 60 else f"{int(seconds // 60)} min {int(seconds % 60)} s"


class ReplyView:
    """The live view of one reply.  Implements :class:`~foundation_model.app.session.TurnSink`.

    Use as a context manager around :meth:`ChatSession.ask`.
    """

    def __init__(self, console: Any, *, title: str, code_theme: str | None = None, show_reasoning: bool = True) -> None:
        from rich.live import Live
        from rich.spinner import Spinner

        self.console = console
        self.title = title
        self.code_theme = code_theme
        self.show_reasoning = show_reasoning
        self.blocks = MarkdownBlocks()
        self.phase = "reading"
        self.read_done = self.read_total = 0
        self.reasoning: list[str] = []
        self.started = time.monotonic()
        self.thinking_started: float | None = None
        self.answer_started = False
        self.printed = 0
        self.spinner = Spinner("dots", style="asble.accent")
        self.live = Live(self, console=console, refresh_per_second=12, transient=True,
                         redirect_stdout=False, redirect_stderr=False)

    def __enter__(self) -> ReplyView:
        self.live.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.live.stop()

    # ---------------------------------------------------------------- TurnSink
    def reading(self, done: int, total: int) -> None:
        self.read_done, self.read_total = done, total

    def thinking(self, text: str) -> None:
        if self.phase != "thinking":
            self.phase, self.thinking_started = "thinking", time.monotonic()
        self.reasoning.append(text)

    def answer(self, text: str) -> None:
        if self.phase != "answer":
            self._start_answer()
        for block in self.blocks.feed(text):
            self._print_block(block)

    # ---------------------------------------------------------------- printing
    def _start_answer(self) -> None:
        from rich.text import Text

        if self.phase == "thinking" and self.thinking_started is not None:
            seconds = time.monotonic() - self.thinking_started
            self.console.print(Text.assemble((f"  ▸ Thought for {_elapsed(seconds)}", "asble.think"),
                                             ("  /think show", "asble.dim")))
        self.phase = "answer"
        self.console.print(Text.assemble(("◆ ", "asble.accent"), (self.title, "bold")))

    def _print_block(self, block: str) -> None:
        if not block.strip():
            return
        if self.printed:
            self.console.print()
        self.console.print(_Lines(markdown_lines(self.console, block, code_theme=self.code_theme)))
        self.printed += 1

    def finish(self, footer: Any | None = None) -> None:
        """Print what is left and a footer line (call after the reply ended, inside the ``with``)."""
        rest = self.blocks.finish()
        if rest.strip():
            if self.phase != "answer":
                self._start_answer()
            self._print_block(rest)
        if footer is not None:
            self.console.print(footer)

    # ---------------------------------------------------------------- live area
    def __rich_console__(self, console: Any, options: Any) -> Any:
        from rich.text import Text

        now = time.monotonic()
        spin = self.spinner.render(now)
        if not isinstance(spin, Text):  # a Spinner renders Text
            spin = Text(str(spin))
        height = max(6, console.size.height - 3)
        if self.phase == "reading":
            label = "Reading your message"
            if self.read_total > 256:
                label += f"  {self.read_done:,} / {self.read_total:,} tokens"
            yield Text.assemble(spin, " ", (label, "asble.dim"), (f"  {_elapsed(now - self.started)}", "asble.dim"))
        elif self.phase == "thinking":
            seconds = now - (self.thinking_started or now)
            yield Text.assemble(spin, " ", ("Thinking", "asble.accent"), (f"  {_elapsed(seconds)}", "asble.dim"),
                                ("   Ctrl+C stops", "asble.dim"))
            if self.show_reasoning:
                text = "".join(self.reasoning).strip()
                if text:
                    lines = console.render_lines(Text(text, style="asble.think"), options.update_width(options.max_width - 2),
                                                 pad=False)
                    yield _Lines([[*_indent(), *line] for line in lines], limit=min(8, height - 1))
        else:
            tail = self.blocks.tail
            if tail.strip():
                lines = markdown_lines(console, tail, code_theme=self.code_theme)  # an open fence renders as code
                if self.printed:
                    yield Text("")
                yield _Lines(lines, limit=height - 2)
            yield Text.assemble(spin, " ", ("writing", "asble.dim"))


def _indent() -> list[Any]:
    from rich.segment import Segment

    return [Segment("  ")]


def welcome_panel(label: str, title: str, by: str, license_name: str | None, details: list[str], notes: list[str],
                  tips: str, *, warn: bool = False) -> Any:
    """The panel shown when a chat starts."""
    from rich import box
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    head = Table.grid(padding=(0, 2))
    head.add_column(no_wrap=True)
    head.add_column()
    head.add_row(Text(label, style="asble.accent"), Text(title, style="bold"))
    head.add_row("", Text(f"{by} · {license_name or 'licence unknown'}", style="asble.dim"))
    for line in details:
        head.add_row("", Text(line, style="asble.dim"))
    body: list[Any] = [head, Text("")]
    for note in notes:
        style = "asble.err" if warn and note.startswith("WARNING") else ""
        body.append(Text(note, style=style))
    body += [Text(""), Text(tips, style="asble.dim")]
    return Panel(Group(*body), title=Text.assemble(("◆ ", "asble.accent"), ("Asble", "bold")), title_align="left",
                 box=box.ROUNDED, border_style="asble.border", padding=(0, 1), expand=False)

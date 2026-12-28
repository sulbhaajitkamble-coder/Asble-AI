"""What the user sees: a rich terminal screen, or plain text when rich is missing or output is not a terminal.

Both classes offer the same methods, so the chat loop and the commands do not care which one
they talk to.  The plain screen is what scripts, pipes and the tests use.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any, TextIO

__all__ = ["PlainScreen", "RichScreen", "make_screen", "rich_available"]


def rich_available() -> bool:
    try:
        import prompt_toolkit  # noqa: F401
        import rich  # noqa: F401
    except ImportError:
        return False
    return True


def _human_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(count) < 1000 or unit == "TB":
            return f"{count:.0f} {unit}" if unit in ("B", "KB") else f"{count:.1f} {unit}"
        count /= 1000
    return f"{count:.1f} TB"  # pragma: no cover


class _PlainSink:
    """Streams the answer as raw text; reasoning goes to ``reasoning_out`` if given."""

    def __init__(self, out: TextIO, reasoning_out: TextIO | None, title: str | None) -> None:
        self.out, self.reasoning_out, self.title = out, reasoning_out, title
        self.started = False
        self.in_reasoning = False

    def reading(self, done: int, total: int) -> None:
        pass

    def thinking(self, text: str) -> None:
        if self.reasoning_out is not None:
            if not self.in_reasoning:
                self.reasoning_out.write("[thinking]\n")
                self.in_reasoning = True
            self.reasoning_out.write(text)
            self.reasoning_out.flush()

    def answer(self, text: str) -> None:
        if not self.started:
            if self.in_reasoning and self.reasoning_out is not None:
                self.reasoning_out.write("\n[/thinking]\n")
                self.reasoning_out.flush()
            if self.title:
                self.out.write(f"{self.title}> ")
            self.started = True
        self.out.write(text)
        self.out.flush()

    def finish(self, footer: Any | None = None) -> None:
        if self.started:
            self.out.write("\n")
        if footer:
            self.out.write(f"{footer}\n")
        self.out.flush()


class PlainScreen:
    rich = False

    def __init__(self, out: TextIO | None = None, err: TextIO | None = None, stdin: TextIO | None = None,
                 *, interactive: bool | None = None, theme: str | None = None) -> None:
        self.out, self.err, self.stdin = out or sys.stdout, err or sys.stderr, stdin or sys.stdin
        if interactive is None:
            interactive = bool(getattr(self.stdin, "isatty", lambda: False)()) and bool(
                getattr(self.out, "isatty", lambda: False)())
        self.interactive = interactive
        self.theme = theme or "default"  # plain text has no colours; the theme is kept for /theme to show

    def set_theme(self, name: str) -> None:
        self.theme = name

    # ---------------------------------------------------------------- lines
    def line(self, text: str = "", style: str | None = None) -> None:
        print(text, file=self.out, flush=True)

    def note(self, text: str) -> None:
        self.line(text)

    def item(self, marker: str, text: str, *, style: str | None = None, indent: int = 2) -> None:
        """One entry of a list, on one line (plain text is often read by programs)."""
        self.line(" " * indent + (f"{marker} " if marker else "") + text)

    def ok(self, text: str) -> None:
        self.line(f"ok: {text}")

    def warn(self, text: str) -> None:
        print(f"warning: {text}", file=self.err, flush=True)

    def error(self, text: str) -> None:
        print(f"error: {text}", file=self.err, flush=True)

    def markdown(self, text: str) -> None:
        self.line(text)

    def rule(self, title: str = "") -> None:
        self.line(f"--- {title} ---" if title else "---")

    def brand(self, tagline: str | None = None) -> None:
        self.line("Asble AI" + (f": {tagline}" if tagline else ""))

    def step(self, text: str, number: int | None = None, total: int | None = None) -> None:
        """One step of a longer job (an installation): ``[2/6] Python environment``."""
        self.line(f"[{number}/{total}] {text}" if number and total else f"* {text}")

    def table(self, title: str | None, columns: Sequence[str], rows: Sequence[Sequence[str]],
              *, footer: str | None = None) -> None:
        if title:
            self.line(title)
        widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) if rows else len(str(c))
                  for i, c in enumerate(columns)]
        self.line("  ".join(str(c).ljust(w) for c, w in zip(columns, widths, strict=True)).rstrip())
        for row in rows:
            self.line("  ".join(str(v).ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())
        if footer:
            self.line(footer)

    def panel(self, title: str, pairs: Sequence[tuple[str, str]], *, notes: Sequence[str] = ()) -> None:
        self.line(title)
        width = max((len(k) for k, _ in pairs), default=0)
        for key, value in pairs:
            self.line(f"  {key.ljust(width)}  {value}" if key or value else "")  # an empty pair: a blank line
        for note in notes:
            self.line(f"  {note}")

    def clear(self) -> None:
        pass

    # ---------------------------------------------------------------- input
    def confirm(self, question: str, *, default: bool = False, stop: bool = False) -> bool:
        """Yes or no (no when nothing can be asked).  Ctrl-C is passed on (``stop`` is for the same
        signature as the rich screen's)."""
        if not self.interactive:
            return False
        self.out.write(f"{question} [{'Y/n' if default else 'y/N'}] ")
        self.out.flush()
        answer = self.stdin.readline()
        if not answer:
            return False
        answer = answer.strip().lower()
        return default if not answer else answer in ("y", "yes")

    def ask(self, question: str, *, default: str | None = None) -> str | None:
        """One line of text; an empty answer is ``default``.  None when nothing can be asked or the
        input ended."""
        if not self.interactive:
            return None
        self.out.write(f"{question}{f' [{default}]' if default else ''}: ")
        self.out.flush()
        answer = self.stdin.readline()
        if not answer:
            return None
        return answer.strip() or default

    def read_message(self, app: Any) -> str | None:
        """One message; a line with only three double quotes starts and ends a multi-line message.

        Piped input is echoed after the prompt, so the output reads as a transcript."""
        if self.interactive:
            self.out.write("\nyou> ")
            self.out.flush()
        line = self.stdin.readline()
        if not line:
            return None
        text = line.rstrip("\n")
        if line.strip() == '"""':
            lines = []
            while True:
                more = self.stdin.readline()
                if not more or more.strip() == '"""':
                    break
                lines.append(more.rstrip("\n"))
            text = "\n".join(lines)
        if not self.interactive:
            self.out.write(f"\nyou> {text}\n")
            self.out.flush()
        return text

    # ---------------------------------------------------------------- activity
    @contextlib.contextmanager
    def status(self, text: str) -> Iterator[None]:
        print(text, file=self.err, flush=True)  # stdout carries only answers (asble run)
        yield

    @contextlib.contextmanager
    def reply(self, title: str | None, *, show_reasoning: bool = False,
              reasoning_out: TextIO | None = None) -> Iterator[Any]:
        if reasoning_out is None and show_reasoning:
            reasoning_out = self.out
        yield _PlainSink(self.out, reasoning_out, title)

    @contextlib.contextmanager
    def pull_progress(self, total_bytes: int) -> Iterator[Callable[[str, dict[str, Any]], None]]:
        state: dict[str, Any] = {"file": "", "step": 0.0, "convert": -1}

        def on_event(kind: str, data: dict[str, Any]) -> None:
            if kind == "download":
                if data["file"] != state["file"]:
                    state["file"], state["step"] = data["file"], 0.0
                    self.line(f"downloading {data['file']} ({_human_bytes(data['total'])})")
                share = data["done"] / max(1, data["total"])
                if share >= state["step"] + 0.25 and data["total"] > 64 * 1024**2:
                    state["step"] = share - share % 0.25
                    self.line(f"  {share:.0%}")
            elif kind == "convert":
                tenth = int(10 * data["done"] / max(1, data["total"]))
                if tenth != state["convert"]:
                    state["convert"] = tenth
                    share = data["done"] / max(1, data["total"])
                    self.line(f"converting: {share:.0%} ({_human_bytes(data['done'])} of {_human_bytes(data['total'])})")
            elif kind == "message" and ("retrying" in data["text"] or "verified" in data["text"]):
                self.line(data["text"])  # the "N of M GB" lines would repeat the percentages

        yield on_event


class RichScreen:
    rich = True

    def __init__(self, *, console: Any = None, interactive: bool | None = None, theme: str | None = None) -> None:
        from foundation_model.app.render import DEFAULT_THEME, make_console

        self.theme: str = theme or getattr(console, "asble_theme", None) or DEFAULT_THEME
        self.console = console or make_console(self.theme)
        self.err_console = make_console(self.theme, stderr=True)
        if interactive is None:
            interactive = sys.stdin.isatty() and self.console.is_terminal
        self.interactive = interactive
        self._prompt: Any = None

    def set_theme(self, name: str) -> None:
        """Use another theme from now on: for what is printed and for the input line."""
        from foundation_model.app.render import apply_theme

        for console in (self.console, self.err_console):
            apply_theme(console, name)
        self.theme = name
        if self._prompt is not None:
            from foundation_model.app.input import style_prompt

            style_prompt(self._prompt, name)

    # ---------------------------------------------------------------- lines
    def line(self, text: str = "", style: str | None = None) -> None:
        from rich.text import Text

        self.console.print(Text(text, style=style or ""))

    def note(self, text: str) -> None:
        self.line(text, "asble.dim")

    def item(self, marker: str, text: str, *, style: str | None = None, indent: int = 2) -> None:
        """One entry of a list: a long ``text`` wraps under itself, not under ``marker`` or the margin."""
        from rich.padding import Padding
        from rich.table import Table
        from rich.text import Text

        grid = Table.grid(padding=(0, 1) if marker else 0)
        cells = []
        if marker:
            grid.add_column(no_wrap=True)
            cells.append(Text(marker, style=style or ""))
        grid.add_column(overflow="fold")
        cells.append(Text(text, style=style or ""))
        grid.add_row(*cells)
        self.console.print(Padding(grid, (0, 0, 0, indent)))

    def ok(self, text: str) -> None:
        from rich.text import Text

        self.console.print(Text.assemble(("✓ ", "asble.ok"), text))

    def warn(self, text: str) -> None:
        from rich.text import Text

        self.console.print(Text.assemble(("! ", "asble.warn"), (text, "asble.warn")))

    def error(self, text: str) -> None:
        from rich.text import Text

        self.err_console.print(Text.assemble(("✗ ", "asble.err"), text))

    def markdown(self, text: str) -> None:
        from foundation_model.app.render import print_markdown

        print_markdown(self.console, text)

    def rule(self, title: str = "") -> None:
        self.console.rule(title, style="asble.rule")

    def brand(self, tagline: str | None = None) -> None:
        """The wordmark (gold "ASBLE" with "AI" in white) and a line under it."""
        from foundation_model.app.render import brand_header

        self.console.print(brand_header(tagline, width=self.console.width))

    def step(self, text: str, number: int | None = None, total: int | None = None) -> None:
        """One step of a longer job (an installation): a gold dot, ``2/6`` and the step."""
        from rich.text import Text

        counter = f"{number}/{total}  " if number and total else ""
        self.console.print(Text.assemble(("● ", "asble.step"), (counter, "asble.dim"), (text, "asble.title")))

    def table(self, title: str | None, columns: Sequence[str], rows: Sequence[Sequence[Any]],
              *, footer: str | None = None, styles: Sequence[str | None] | None = None) -> None:
        from rich import box
        from rich.table import Table

        table = Table(title=title, box=box.SIMPLE_HEAD, title_style="asble.accent", title_justify="left",
                      header_style="asble.title", border_style="asble.border", pad_edge=False, show_edge=False)
        for index, column in enumerate(columns):
            style = styles[index] if styles and index < len(styles) else None
            table.add_column(column, style=style or "", no_wrap=index == 0)
        for row in rows:
            table.add_row(*row)
        self.console.print(table)
        if footer:
            self.note(footer)

    def panel(self, title: str, pairs: Sequence[tuple[str, str]], *, notes: Sequence[str] = ()) -> None:
        from rich import box
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="asble.dim", no_wrap=True)
        grid.add_column()
        for key, value in pairs:
            grid.add_row(key, value)
        parts: list[Any] = [grid]
        if notes:
            parts += [Text(""), *(Text(n, style="asble.dim") for n in notes)]
        self.console.print(Panel(Group(*parts), title=Text(title, style="asble.accent"), title_align="left",
                                 box=box.ROUNDED, border_style="asble.border", padding=(0, 1), expand=False))

    def clear(self) -> None:
        self.console.clear()

    # ---------------------------------------------------------------- input
    def confirm(self, question: str, *, default: bool = False, stop: bool = False) -> bool:
        """Yes or no (no when nothing can be asked).  Ctrl-C answers no, or with ``stop`` is passed on."""
        if not self.interactive:
            return False
        from rich.prompt import Confirm
        from rich.text import Text

        try:  # as plain text: a path or a model's words may contain [brackets] Rich would read as markup
            return bool(Confirm.ask(Text(question), default=default, console=self.console))
        except (EOFError, KeyboardInterrupt) as exc:
            self.console.print()
            if stop and isinstance(exc, KeyboardInterrupt):
                raise
            return False

    def ask(self, question: str, *, default: str | None = None) -> str | None:
        """One line of text; an empty answer is ``default``.  None when nothing can be asked, or on
        Ctrl-C or the end of input."""
        if not self.interactive:
            return None
        from rich.prompt import Prompt
        from rich.text import Text

        try:
            answer = Prompt.ask(Text(question, style="asble.title"), default=default, console=self.console,
                                show_default=default is not None)
        except (EOFError, KeyboardInterrupt):
            self.console.print()
            return None
        return (answer or "").strip() or default

    def read_message(self, app: Any) -> str | None:
        """One message from the input line (``None`` to quit); piped input is read line by line."""
        if not sys.stdin.isatty():
            line = sys.stdin.readline()
            if not line:
                return None
            from rich.text import Text

            self.console.print()
            self.console.print(Text.assemble(("› ", "asble.accent"), line.rstrip("\n")))
            return line.rstrip("\n")
        if self._prompt is None:
            from foundation_model.app.input import make_prompt

            self._prompt = make_prompt(app, theme=self.theme)
        self.console.print()
        while True:
            try:
                return str(self._prompt.prompt())
            except KeyboardInterrupt:
                continue  # Ctrl+C clears the line, as in a shell
            except EOFError:
                return None

    # ---------------------------------------------------------------- activity
    @contextlib.contextmanager
    def status(self, text: str) -> Iterator[None]:
        with self.console.status(text, spinner="dots", spinner_style="asble.accent"):
            yield

    @contextlib.contextmanager
    def reply(self, title: str, *, show_reasoning: bool = True, reasoning_out: TextIO | None = None) -> Iterator[Any]:
        from foundation_model.app.render import ReplyView

        with ReplyView(self.console, title=title, show_reasoning=show_reasoning) as view:
            yield view

    @contextlib.contextmanager
    def pull_progress(self, total_bytes: int) -> Iterator[Callable[[str, dict[str, Any]], None]]:
        from rich.progress import (
            BarColumn,
            DownloadColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeRemainingColumn,
            TransferSpeedColumn,
        )
        from rich.text import Text

        download = Progress(SpinnerColumn(style="asble.accent"), TextColumn("{task.description}"),
                            BarColumn(complete_style="asble.accent"), DownloadColumn(), TransferSpeedColumn(),
                            TimeRemainingColumn(), console=self.console)
        convert = Progress(SpinnerColumn(style="asble.accent"), TextColumn("{task.description}"),
                           BarColumn(complete_style="asble.accent"), DownloadColumn(), TimeRemainingColumn(),
                           console=self.console)  # the importer reports bytes written, not tensors
        done_by_file: dict[str, int] = {}
        tasks: dict[str, Any] = {}

        def on_event(kind: str, data: dict[str, Any]) -> None:
            if kind == "download":
                if "download" not in tasks:
                    download.start()
                    tasks["download"] = download.add_task("Downloading", total=total_bytes)
                done_by_file[data["file"]] = int(data["done"])
                download.update(tasks["download"], completed=sum(done_by_file.values()),
                                description=f"Downloading {data['file']}")
            elif kind == "convert":
                if "convert" not in tasks:
                    if "download" in tasks:
                        download.update(tasks["download"], description="Downloaded")
                        download.stop()
                    convert.start()
                    tasks["convert"] = convert.add_task("Converting", total=int(data["total"]))
                convert.update(tasks["convert"], completed=int(data["done"]))
            elif kind == "message" and "retrying" in data["text"]:
                self.console.print(Text(data["text"], style="asble.warn"))

        try:
            yield on_event
        finally:
            for progress in (download, convert):
                with contextlib.suppress(Exception):
                    progress.stop()


def make_screen(*, plain: bool = False, out: TextIO | None = None, theme: str | None = None) -> PlainScreen | RichScreen:
    """A rich screen when rich and prompt_toolkit are installed and output is a terminal."""
    stream = out or sys.stdout
    want_rich = not plain and os.environ.get("ASBLE_PLAIN", "") in ("", "0") and rich_available()
    if want_rich and getattr(stream, "isatty", lambda: False)() and os.environ.get("TERM") != "dumb":
        return RichScreen(theme=theme)
    return PlainScreen(out=stream, theme=theme)

"""The themes: the high-contrast one writes no colour at all, only bold, italic, underline and reverse
video; the default one's colours reach the WCAG contrast for normal text (4.5:1) on dark backgrounds
and the light one's on light backgrounds; and the theme comes from --theme, then $ASBLE_THEME, then the
one /theme saved, then the light one when the terminal reports a light background."""

from __future__ import annotations

import io
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("rich")
pytest.importorskip("prompt_toolkit")

from rich.color import ColorType
from rich.progress_bar import ProgressBar
from rich.style import Style
from rich.text import Text

from foundation_model.app import screen as screen_module
from foundation_model.app.chat import ChatApp, ChatOptions
from foundation_model.app.cli import main
from foundation_model.app.input import prompt_color_depth, prompt_style, style_prompt
from foundation_model.app.render import (
    DEFAULT_THEME,
    HIGH_CONTRAST,
    LIGHT,
    THEME_SETTING,
    THEMES,
    WORDMARK,
    brand_header,
    code_theme_for,
    key_hints,
    light_terminal,
    make_console,
    print_markdown,
    resolve_theme,
    theme_styles,
    welcome_panel,
)
from foundation_model.app.screen import PlainScreen, RichScreen
from foundation_model.app.store import Store

SAMPLE = """# A heading

Some **bold**, *italic*, `inline code` and a [link](https://example.org).

- a bullet
1. a number

> a quotation

| model | fits |
|---|---|
| light | yes |

```python
def add(a, b):  # a comment
    return a + "b"
```
"""
DARK_BACKGROUNDS = {"black": (0, 0, 0), "dark grey #1e1e1e": (30, 30, 30)}
LIGHT_BACKGROUNDS = {"white": (255, 255, 255), "#fafafa": (250, 250, 250), "cream #fdf6e3": (253, 246, 227)}
WCAG_NORMAL_TEXT = 4.5
_SGR = re.compile(r"\x1b\[([0-9;]*)m")


def _console(theme: str, buffer: io.StringIO) -> Any:
    return make_console(theme, file=buffer, force_terminal=True, color_system="truecolor", width=88)


def _render_everything(screen: RichScreen) -> None:
    """A little of everything the screens draw: lines of each kind, the welcome panel, Markdown with a
    code block and a table, a table, a panel and a progress bar."""
    screen.ok("saved")
    screen.warn("tight on memory")
    screen.note("a note")
    screen.line("the model's reasoning", "asble.think")
    screen.console.print(Text.assemble(("✗ ", "asble.err"), "it failed"))
    screen.console.print(welcome_panel("PRO", "Asble PRO", "Qwen", "Apache-2.0", ["bf16 · 3.1 GB"],
                                       ["WARNING: a note"], "/help lists the commands", warn=True))
    print_markdown(screen.console, SAMPLE)
    screen.table("Models", ["name", "fits"], [["light", "yes"], ["max", "no"]])
    screen.panel("Statistics", [("speed", "12 tokens/s")], notes=["measured here"])
    screen.console.print(ProgressBar(total=10, completed=4, width=20))


def _colour_and_dim(output: str) -> list[str]:
    """Every colour (30-38, 40-48, 90-97, 100-107) and dim (2) parameter in the escape codes of ``output``."""
    found = []
    for codes in _SGR.findall(output):
        params = [int(p) for p in codes.split(";") if p]
        i = 0
        while i < len(params):
            p = params[i]
            if p in (38, 48):  # 38;5;N or 38;2;R;G;B
                found.append(";".join(map(str, params[i:i + 5])))
                i += 3 if i + 1 < len(params) and params[i + 1] == 5 else 5
                continue
            if p == 2 or 30 <= p <= 37 or 40 <= p <= 47 or 90 <= p <= 97 or 100 <= p <= 107:
                found.append(str(p))
            i += 1
    return found


def _attributes(output: str) -> set[int]:
    return {int(p) for codes in _SGR.findall(output) for p in codes.split(";") if p}


def _luminance(rgb: tuple[int, int, int]) -> float:
    def channel(value: int) -> float:
        s = value / 255
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """WCAG 2 contrast ratio, from 1 (none) to 21 (black on white)."""
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _hex(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


# ---------------------------------------------------------------------------------- high contrast
def test_the_high_contrast_theme_writes_no_colour_and_no_dim_text() -> None:
    buffer = io.StringIO()
    _render_everything(RichScreen(console=_console(HIGH_CONTRAST, buffer), interactive=False))
    out = buffer.getvalue()
    text = _SGR.sub("", out)
    assert "A heading" in text and "def add(a, b):" in text and "Asble PRO" in text and "tight on memory" in text
    assert _colour_and_dim(out) == []
    assert {1, 3, 4, 7} <= _attributes(out)  # emphasis is bold, italic, underline and reverse video instead
    reference = io.StringIO()
    _render_everything(RichScreen(console=_console(DEFAULT_THEME, reference), interactive=False))
    assert _colour_and_dim(reference.getvalue())  # the check would see colours: the default theme has them


def test_no_style_of_the_high_contrast_theme_has_a_colour_or_dims() -> None:
    styles = theme_styles(HIGH_CONTRAST)
    assert len(styles) > 100  # rich's own styles too, so none is inherited with its colour
    for name, value in styles.items():
        style = Style.parse(value) if isinstance(value, str) else value
        assert style.color is None and style.bgcolor is None and not style.dim, name
    assert make_console(HIGH_CONTRAST, file=io.StringIO()).no_color  # and rich takes out any colour given inline


def test_the_high_contrast_input_line_writes_no_colour() -> None:
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output import ColorDepth
    from prompt_toolkit.output.vt100 import Vt100_Output
    from prompt_toolkit.styles import merge_styles
    from prompt_toolkit.styles.defaults import default_pygments_style, default_ui_style

    def rules(style: Any) -> list[str]:
        own = [names for names, _ in getattr(style, "style_rules", [])]
        return own + [name for inner in getattr(style, "styles", []) for name in rules(inner)]

    depth = prompt_color_depth(HIGH_CONTRAST)
    assert depth == ColorDepth.DEPTH_1_BIT and prompt_color_depth(DEFAULT_THEME) is None
    ours = prompt_style(HIGH_CONTRAST)
    merged = merge_styles([default_ui_style(), default_pygments_style(), ours])  # as prompt_toolkit merges them
    for style in (ours, merged):
        buffer = io.StringIO()
        output = Vt100_Output(buffer, lambda: Size(rows=24, columns=80), term="xterm-256color")
        for names in rules(style):
            output.set_attributes(merged.get_attrs_for_style_str(" ".join(f"class:{n}" for n in names.split())),
                                  depth)
            output.write("x")
        output.flush()
        assert _colour_and_dim(buffer.getvalue()) == []
        assert {1, 7} <= _attributes(buffer.getvalue())  # the prompt is bold, the chosen completion reversed


# ---------------------------------------------------------------------------------- the coloured themes
def _check_readable(theme: str, backgrounds: dict[str, tuple[int, int, int]]) -> tuple[list[str], list[str]]:
    """Every fixed colour of ``theme`` (its rich styles and its input line) has 4.5:1 or more on each of
    ``backgrounds``, or on its own background where the input line gives one.  Returns what was checked."""
    checked = []
    for name, value in theme_styles(theme).items():
        color = Style.parse(value).color
        if color is None or color.type in (ColorType.STANDARD, ColorType.DEFAULT):
            continue  # the 16 standard colours are whatever the terminal's colour scheme makes them
        rgb = tuple(color.get_truecolor())
        for background, back in backgrounds.items():
            ratio = contrast(rgb, back)  # type: ignore[arg-type]
            assert ratio >= WCAG_NORMAL_TEXT, f"{theme}: {name} on {background}: {ratio:.2f}:1"
        checked.append(name)
    style = prompt_style(theme)
    line = []
    for names, _ in style.style_rules:
        attrs = style.get_attrs_for_style_str(f"class:{names}")
        if not attrs.color:
            continue  # a background only (the scroll bar), no text
        on = {"its own": _hex(attrs.bgcolor)} if attrs.bgcolor else backgrounds
        for background, back in on.items():
            ratio = contrast(_hex(attrs.color), back)
            assert ratio >= WCAG_NORMAL_TEXT, f"{theme}: input line {names} on {background}: {ratio:.2f}:1"
        line.append(names)
    return checked, line


def test_the_default_themes_colours_are_readable_on_dark_backgrounds() -> None:
    checked, line = _check_readable(DEFAULT_THEME, DARK_BACKGROUNDS)
    assert {"asble.accent", "asble.dim", "asble.think", "asble.border", "asble.ok", "asble.warn", "asble.err",
            "markdown.link", "markdown.code"} <= set(checked)
    assert {"placeholder", "auto-suggestion", "continuation", "bottom-toolbar", "prompt",
            "completion-menu.completion.current"} <= set(line)


def test_the_light_themes_colours_are_readable_on_light_backgrounds() -> None:
    checked, line = _check_readable(LIGHT, LIGHT_BACKGROUNDS)
    assert {"asble.accent", "asble.dim", "asble.think", "asble.border", "asble.ok", "asble.warn", "asble.err",
            "markdown.link", "markdown.code"} <= set(checked)
    assert {"placeholder", "auto-suggestion", "continuation", "bottom-toolbar", "prompt",
            "completion-menu.completion.current"} <= set(line)


def test_the_default_gold_is_not_readable_on_white_which_is_why_the_light_theme_exists() -> None:
    gold = Style.parse(theme_styles(DEFAULT_THEME)["asble.accent"]).color
    assert gold is not None
    assert contrast(tuple(gold.get_truecolor()), LIGHT_BACKGROUNDS["white"]) < 3  # type: ignore[arg-type]


def test_every_theme_draws_everything_and_the_light_one_uses_a_light_code_scheme() -> None:
    for theme in THEMES:
        buffer = io.StringIO()
        console = _console(theme, buffer)
        _render_everything(RichScreen(console=console, interactive=False))
        text = _SGR.sub("", buffer.getvalue())
        assert "A heading" in text and "def add(a, b):" in text and "Asble PRO" in text, theme
    assert code_theme_for(_console(LIGHT, io.StringIO())) == "friendly"
    assert code_theme_for(_console(DEFAULT_THEME, io.StringIO())) == "monokai"


def test_the_wordmark_and_the_key_hints() -> None:
    wide = io.StringIO()
    _console(DEFAULT_THEME, wide).print(brand_header("Your own AI"))
    lines = _SGR.sub("", wide.getvalue()).splitlines()
    assert [line.strip().startswith(row) for line, row in zip(lines, WORDMARK, strict=False)] == [True] * 3
    assert "Your own AI" in lines[3]
    narrow = io.StringIO()
    make_console(DEFAULT_THEME, file=narrow, force_terminal=True, color_system="truecolor", width=30).print(
        brand_header(width=30))
    assert _SGR.sub("", narrow.getvalue()).strip() == "◆ Asble AI"
    hints = io.StringIO()
    _console(DEFAULT_THEME, hints).print(key_hints([("/help", "commands"), ("Ctrl+C", "stop")]))
    assert _SGR.sub("", hints.getvalue()).strip() == "/help commands   Ctrl+C stop"
    plain = PlainScreen(out=io.StringIO(), err=io.StringIO(), interactive=False)
    plain.brand("Your own AI")
    plain.step("Python environment", 2, 6)
    assert plain.out.getvalue() == "Asble AI: Your own AI\n[2/6] Python environment\n"  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------------- choosing one
def test_the_theme_comes_from_the_option_then_the_environment_then_the_saved_one() -> None:
    saved = {THEME_SETTING: HIGH_CONTRAST}
    assert resolve_theme(None, {}, {}) == (DEFAULT_THEME, [])
    assert resolve_theme(None, saved, {}) == (HIGH_CONTRAST, [])
    assert resolve_theme(None, saved, {"ASBLE_THEME": "Default"}) == (DEFAULT_THEME, [])
    assert resolve_theme(HIGH_CONTRAST, {}, {"ASBLE_THEME": "default"}) == (HIGH_CONTRAST, [])
    theme, warnings = resolve_theme(None, saved, {"ASBLE_THEME": "neon"})
    assert theme == HIGH_CONTRAST and warnings == ["ASBLE_THEME 'neon' is not a theme (choose default, light or "
                                                   "high-contrast), so it was not used"]


def test_a_terminal_that_reports_a_light_background_gets_the_light_theme_unless_one_was_chosen() -> None:
    assert light_terminal({"COLORFGBG": "0;15"}) and light_terminal({"COLORFGBG": "0;default;7"})
    assert not light_terminal({"COLORFGBG": "15;0"}) and not light_terminal({}) and not light_terminal(
        {"COLORFGBG": "nonsense"})
    assert resolve_theme(None, {}, {"COLORFGBG": "0;15"}) == (LIGHT, [])
    assert resolve_theme(None, {}, {"COLORFGBG": "15;0"}) == (DEFAULT_THEME, [])
    assert resolve_theme(None, {THEME_SETTING: DEFAULT_THEME}, {"COLORFGBG": "0;15"}) == (DEFAULT_THEME, [])
    assert resolve_theme("high-contrast", {}, {"COLORFGBG": "0;15"}) == (HIGH_CONTRAST, [])


def test_asble_starts_with_the_chosen_theme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[str | None] = []

    def fake_screen(*, plain: bool = False, out: Any = None, theme: str | None = None) -> PlainScreen:
        seen.append(theme)
        return PlainScreen(out=io.StringIO(), err=io.StringIO(), interactive=False)

    monkeypatch.setattr(screen_module, "make_screen", fake_screen)
    monkeypatch.delenv("ASBLE_THEME", raising=False)
    monkeypatch.delenv("COLORFGBG", raising=False)
    home = tmp_path / "home"
    assert main(["models", "--home", str(home)]) == 0
    Store(home).save_settings({THEME_SETTING: HIGH_CONTRAST})
    assert main(["models", "--home", str(home)]) == 0
    assert main(["models", "--home", str(home), "--theme", "default"]) == 0
    monkeypatch.setenv("ASBLE_THEME", "neon")
    assert main(["models", "--home", str(home)]) == 0
    assert seen == [DEFAULT_THEME, HIGH_CONTRAST, DEFAULT_THEME, HIGH_CONTRAST]
    assert "asble: ASBLE_THEME 'neon' is not a theme" in capsys.readouterr().err


def test_the_theme_command_switches_now_and_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASBLE_THEME", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("COLORFGBG", raising=False)
    buffer = io.StringIO()
    screen = RichScreen(console=_console(DEFAULT_THEME, buffer), interactive=False)
    screen._prompt = SimpleNamespace(style=None, color_depth=None)  # an input line already made
    store = Store(tmp_path / "home")
    app = ChatApp(store, screen, ChatOptions())
    app.command("/theme")
    assert "Theme: default." in buffer.getvalue() and "high-contrast: no colours" in buffer.getvalue()
    app.command("/theme neon")
    assert "No theme 'neon'" in buffer.getvalue()
    app.command("/theme high-contrast")
    assert store.load_settings()[THEME_SETTING] == HIGH_CONTRAST and screen.theme == HIGH_CONTRAST
    assert screen._prompt.color_depth == prompt_color_depth(HIGH_CONTRAST)
    buffer.seek(0)
    buffer.truncate()
    _render_everything(screen)
    assert _colour_and_dim(buffer.getvalue()) == []
    app.command("/theme light")
    assert store.load_settings()[THEME_SETTING] == LIGHT and screen.theme == LIGHT
    assert screen._prompt.color_depth is None and code_theme_for(screen.console) == "friendly"
    app.command("/theme default")
    assert THEME_SETTING not in store.load_settings() and screen._prompt.color_depth is None
    monkeypatch.setenv("COLORFGBG", "0;15")  # on a light terminal the light theme is the one chosen by itself,
    app.command("/theme default")  # so default is saved there, and light is not
    assert store.load_settings()[THEME_SETTING] == DEFAULT_THEME
    app.command("/theme light")
    assert THEME_SETTING not in store.load_settings()
    monkeypatch.delenv("COLORFGBG")
    app.command("/theme default")
    buffer.seek(0)
    buffer.truncate()
    _render_everything(screen)
    assert _colour_and_dim(buffer.getvalue())  # the colours are back
    plain = PlainScreen(out=io.StringIO(), err=io.StringIO(), interactive=False)
    ChatApp(store, plain, ChatOptions()).command("/theme high-contrast")
    assert "plain text, without colours" in plain.out.getvalue()  # type: ignore[attr-defined]


def test_style_prompt_gives_an_input_line_the_theme() -> None:
    session = SimpleNamespace(style=None, color_depth=None)
    style_prompt(session, HIGH_CONTRAST)
    assert session.color_depth == prompt_color_depth(HIGH_CONTRAST) and session.style is not None


def test_the_remote_chat_sets_off_its_notes_in_italic_not_dim_in_high_contrast(tmp_path: Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    from foundation_model.app.groups import _soft

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.delenv("ASBLE_THEME", raising=False)
    args = argparse.Namespace(home=str(tmp_path / "home"))
    assert _soft(io.StringIO(), args) == ("", "")  # not a terminal: no codes at all
    assert _soft(Terminal(), args) == ("\033[2m", "\033[0m")
    Store(tmp_path / "home").save_settings({THEME_SETTING: HIGH_CONTRAST})
    assert _soft(Terminal(), args) == ("\033[3m", "\033[0m")
    monkeypatch.setenv("ASBLE_THEME", "default")
    assert _soft(Terminal(), args) == ("\033[2m", "\033[0m")


def test_a_list_entry_wraps_under_its_own_text() -> None:
    console = make_console(record=True, force_terminal=False, width=40, file=io.StringIO())
    screen = RichScreen(console=console, interactive=False)
    screen.item("+", "download the model from the hub and import it into the folder of models", indent=2)
    screen.item("", "a note that is long enough to wrap onto a second line here", indent=6)
    lines = [line.rstrip() for line in console.export_text().splitlines()]
    note = next(i for i, line in enumerate(lines) if "a note" in line)
    assert note >= 2 and lines[0].startswith("  + download")
    assert all(line.startswith("    ") and line[4] != " " for line in lines[1:note])  # under "download"
    assert len(lines) > note + 1 and all(line.startswith("      ") and line[6] != " " for line in lines[note:])
    out = io.StringIO()
    plain = PlainScreen(out=out, err=out, stdin=io.StringIO(), interactive=False)
    plain.item("+", "one line, however long it is")
    plain.panel("Ready", [("chat", "asble remote chat"), ("", ""), ("update", "asble vps setup")])
    assert out.getvalue().splitlines() == ["  + one line, however long it is", "Ready", "  chat    asble remote chat", "",
                                           "  update  asble vps setup"]

"""Every command group has examples (backlog: command examples), and every example is a command that
its group's own parser accepts, so an example cannot go stale when an option is renamed or removed."""

from __future__ import annotations

import shlex

import pytest

from foundation_model.app.groups import (
    EXAMPLES,
    GROUPS,
    _parser,
    dispatch,
    examples_text,
    group_help,
    group_names,
    parse_command,
)

EXAMPLE_COMMANDS = [(name, command) for name, rows in EXAMPLES.items() for command, _ in rows]


def test_every_group_has_examples_that_say_what_they_do() -> None:
    assert set(EXAMPLES) == {g.name for g in GROUPS if g.build is not None}
    for name, rows in EXAMPLES.items():
        assert rows, name
        for command, what in rows:
            assert command.strip() == command and what and not what.endswith("."), (name, command)


@pytest.mark.parametrize(("name", "command"), EXAMPLE_COMMANDS, ids=[c for _, c in EXAMPLE_COMMANDS])
def test_each_example_is_a_command_its_group_accepts(name: str, command: str) -> None:
    words = shlex.split(command)
    if words[0] == "sudo":  # run as root on the server; the command is the same
        words = words[1:]
    assert words[0] == "asble"
    group = group_names()[words[1]]
    assert group.name == name
    args = parse_command(_parser(group), group, words[2:])  # an unknown option or a missing argument exits here
    assert callable(getattr(args, "func", None)), "the example names a group or a command group, not a command"


def test_the_help_shows_the_examples(capsys: pytest.CaptureFixture[str]) -> None:
    text = group_help("remote")
    assert text.index("Commands:") < text.index("Examples:")
    assert "Examples:\n  asble remote add vps http://127.0.0.1:8000\n      add your server" in text
    assert text.count("Examples:") == 1

    with pytest.raises(SystemExit) as stopped:
        dispatch(["tools", "--help"])
    assert stopped.value.code == 0
    out = capsys.readouterr().out
    assert examples_text(next(g for g in GROUPS if g.name == "tools")) in out
    assert "  asble tools run calculator --args '{\"expression\": \"17*23\"}'\n      run a tool yourself\n" in out

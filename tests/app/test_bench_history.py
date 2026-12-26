"""asble bench --save and --history: saved speed results, compared with the last one measured the same way."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from foundation_model.app import benchmarks
from foundation_model.app.cli import main
from foundation_model.app.commands import BENCH_TEXT
from foundation_model.app.system import Machine

HOST = Machine("Linux 6.0", "test CPU", 4, 16 * 1024**3, 8 * 1024**3, ["avx2"])


def _measured(writing: float, reading: float = 100.0) -> dict[str, Any]:
    return {"prompt_tokens": 16, "new_tokens": 4, "written_tokens": 4, "reading_seconds": 0.16,
            "writing_seconds": 4 / writing, "reading_tokens_per_second": reading, "writing_tokens_per_second": writing}


def _model(precision: str = "bf16", adapter: str | None = None) -> Any:
    return SimpleNamespace(name="qwen3-0.6b", precision=precision, adapter={"name": adapter} if adapter else None)


def test_a_result_is_saved_and_compared_with_the_last_one_measured_the_same_way(tmp_path: Path) -> None:
    when = datetime(2026, 12, 24, 20, 0, tzinfo=timezone.utc)
    first = benchmarks.record(_measured(20.0), model=_model(), host=HOST, threads=4, label="laptop", when=when)
    assert first["machine_name"] == "laptop" and first["time"] == "2026-12-24T20:00:00+00:00"
    assert first["machine"] == {"system": "Linux 6.0", "cpu": "test CPU", "cores": 4,
                                "memory_total_bytes": 16 * 1024**3, "features": ["avx2"]}
    path = benchmarks.save(tmp_path, first)
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    other = benchmarks.record(_measured(5.0), model=_model("int8"), host=HOST, threads=4, label="laptop")
    benchmarks.save(tmp_path, other)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{half a line\n")  # a broken line hides nothing else
    second = benchmarks.record(_measured(25.0, 90.0), model=_model(), host=HOST, threads=4, label="laptop")
    saved = benchmarks.load(tmp_path)
    assert len(saved) == 2 and benchmarks.previous(saved, second) == first  # not the int8 one
    assert benchmarks.describe_change(second, first) == ("reading -10%, writing +25% against the result saved "
                                                         "2026-12-24 20:00 UTC")
    assert benchmarks.previous(saved, {**second, "threads": 2}) is None
    assert benchmarks.previous(saved, {**second, "machine_name": "vps"}) is None
    assert "with version 0.0.1" in benchmarks.describe_change(second, {**first, "asble_version": "0.0.1"})
    assert benchmarks.matching(saved, "qwen3-0.6b", "laptop") == saved and benchmarks.matching(saved, None, "x") == []


def test_the_cli_saves_lists_and_compares_results(tiny_store: Any, capsys: pytest.CaptureFixture[str],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    home = str(tiny_store.home)
    bench = ["--home", home, "bench", "think", "--plain", "--prompt-tokens", "16", "--new-tokens", "4",
             "--threads", "1", "--label", "testbox"]
    assert main([*bench, "--save"]) == 0
    out = capsys.readouterr().out
    assert "Saved as testbox" in out and "against the result saved" not in out  # nothing to compare with yet
    assert main([*bench, "--save"]) == 0
    assert "Same machine, model, precision, adapter and threads:" in capsys.readouterr().out
    assert main([*bench]) == 0  # without --save, nothing is kept
    capsys.readouterr()
    text = benchmarks.history_path(tiny_store.home).read_text(encoding="utf-8")
    assert text.count("\n") == 2
    assert "quick brown fox" not in text and BENCH_TEXT.split()[1] not in text  # no prompt text, only counts
    assert main(["--home", home, "bench", "--history", "--plain"]) == 0
    out = capsys.readouterr().out
    assert out.count("testbox") == 2 and "qwen3-1.7b" in out and "2 results in" in out
    assert main(["--home", home, "bench", "--history", "--json"]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert [e["model"] for e in entries] == ["qwen3-1.7b", "qwen3-1.7b"] and entries[0]["threads"] == 1
    assert entries[0]["prompt_tokens"] == 16 and entries[0]["written_tokens"] == 4
    assert main(["--home", home, "bench", "--history", "medium", "--plain"]) == 0  # an alias, as everywhere
    assert "No saved results for model qwen2.5-1.5b yet" in capsys.readouterr().out
    assert main(["--home", home, "bench", "--history", "--label", "elsewhere", "--plain"]) == 0
    assert "machine elsewhere" in capsys.readouterr().out
    assert main(["--home", home, "bench", "--history", "--save", "--plain"]) == 2
    assert "one at a time" in capsys.readouterr().err
    assert main([*bench, "--json"]) == 0
    measured = json.loads(capsys.readouterr().out)
    assert measured["machine_name"] == "testbox" and measured["writing_tokens_per_second"] > 0
    assert os.name != "posix" or measured["peak_memory_bytes"] > 0  # memory next to speed
    assert measured["estimated_memory_bytes"] > 0  # and the estimate the server loads models by
    assert main([*bench]) == 0
    out = capsys.readouterr().out
    assert "estimated" in out and "for these 20 tokens" in out
    assert os.name != "posix" or ("GiB at most for this process (model loaded)" in out and "of it)" in out)
    assert main(["--home", home, "bench", "--history", "--plain"]) == 0
    assert "GiB peak/est." in capsys.readouterr().out


def test_the_estimate_stands_next_to_the_measured_peak() -> None:
    from foundation_model.app.catalog import find
    from foundation_model.app.commands import _memory_pair, _memory_row
    from foundation_model.app.system import RUNTIME_OVERHEAD_BYTES, estimated_memory, memory_needed

    entry = find("qwen3-0.6b")
    assert entry is not None
    assert estimated_memory(entry, "bf16", 1, 576) == memory_needed(entry, "bf16", 576)  # the catalog's figures
    assert estimated_memory(None, "bf16", 10**9, 576) == 115 * 10**7 + RUNTIME_OVERHEAD_BYTES  # outside it
    sizes = {"peak_memory_bytes": 3 * 2**30, "estimated_memory_bytes": 2 * 2**30, "prompt_tokens": 512, "new_tokens": 64}
    assert _memory_row(sizes) == ("3.0 GiB at most for this process (model loaded); estimated 2.0 GiB for these 576 "
                                  "tokens (measured: 150% of it)")
    assert _memory_row({**sizes, "peak_memory_bytes": None}) == ("not measured on this system; estimated 2.0 GiB for "
                                                                 "these 576 tokens")
    assert _memory_pair(sizes) == "3.0/2.0" and _memory_pair({"peak_memory_bytes": 2**30}) == "1.0"
    assert _memory_pair({}) == "?"  # results saved before the estimate was recorded


def test_a_peak_above_the_estimate_is_pointed_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from foundation_model.app import commands

    shown: dict[str, Any] = {}
    measured = {**_measured(10.0), "peak_memory_bytes": 3 * 2**30, "estimated_memory_bytes": 2 * 2**30}
    monkeypatch.setattr(commands, "measure", lambda screen, app_open, **options: measured)
    monkeypatch.setattr(commands, "_threads", lambda: 4)
    screen = SimpleNamespace(panel=lambda title, rows, notes=(): shown.update(rows=dict(rows), notes=list(notes)))
    model = SimpleNamespace(name="qwen3-0.6b", label="light", title="Qwen3 0.6B", precision="bf16", adapter=None)
    assert commands.bench(screen, SimpleNamespace(model=model)) == 0
    assert shown["rows"]["memory"].endswith("estimated 2.0 GiB for these 20 tokens (measured: 150% of it)")
    assert any("used 50% more memory than the estimate the server loads models by" in n for n in shown["notes"])
    measured["peak_memory_bytes"] = 2 * 2**30  # within 10%: nothing to point out
    assert commands.bench(screen, SimpleNamespace(model=model)) == 0
    assert not any("more memory than the estimate" in n for n in shown["notes"])


def test_profile_list_shows_the_newest_speed_measured_for_each_profile(tmp_path: Path,
                                                                       capsys: pytest.CaptureFixture[str]) -> None:
    from foundation_model.app.groups import dispatch

    home = tmp_path / "home"
    assert dispatch(["profile", "list", "--home", str(home)]) == 0
    assert "none measured yet; asble bench --save NAME" in capsys.readouterr().out
    day = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
    older = benchmarks.record(_measured(5.0, 300.0), model=_model(), host=HOST, threads=4, label="vps", when=day)
    newer = benchmarks.record(_measured(8.6, 484.0), model=_model(), host=HOST, threads=1, label="vps",
                              when=day.replace(day=26))
    pro_int8 = benchmarks.record(_measured(3.0), host=HOST, threads=4, label="vps", when=day,
                                 model=SimpleNamespace(name="qwen2.5-1.5b", precision="int8", adapter=None))
    for entry in (older, newer, pro_int8):
        benchmarks.save(home, entry)
    assert dispatch(["profile", "list", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    light = next(line for line in out.splitlines() if "ASBLE AI LIGHT" in line)
    assert light.endswith("484 / 8.6 (bf16, 1 thread, vps, 2026-12-26)")  # the newest, not the first
    pro = next(line for line in out.splitlines() if "ASBLE AI PRO" in line)
    assert pro.rstrip().endswith("-")  # pro runs bf16: an int8 result is not its speed
    assert "Speeds: the newest asble bench --save result for the profile's model" in out
    assert dispatch(["profile", "list", "--json", "--home", str(home)]) == 0
    listed = {p["name"]: p["measured"] for p in json.loads(capsys.readouterr().out)}
    assert listed["light"] == benchmarks.summary(newer) and listed["pro"] is None and listed["max"] is None
    assert benchmarks.newest([older, newer, pro_int8], "qwen2.5-1.5b", "auto") == pro_int8  # auto takes any precision

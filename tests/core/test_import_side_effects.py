"""Importing the package does nothing: no training, no files, no threads, no network.

Each check runs in a fresh interpreter, so modules imported by other tests cannot hide an
import-time side effect.  The subprocess runs with the same locked environment as the suite.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

IMPORT_EVERYTHING = r"""
import importlib, json, os, pkgutil, sys, threading
threads_before = threading.active_count()
files_before = sorted(os.listdir("."))
import foundation_model
names = sorted(m.name for m in pkgutil.walk_packages(foundation_model.__path__, "foundation_model.")
               if not m.name.endswith("__main__"))  # __main__ runs the CLI by design
for name in names:
    importlib.import_module(name)
from foundation_model.training.approval import training_runs_started
print(json.dumps({
    "modules": len(names),
    "runs_started": training_runs_started(),
    "new_threads": threading.active_count() - threads_before,
    "new_files": sorted(set(os.listdir(".")) - set(files_before)),
}))
"""

CORE_ONLY = r"""
import json, sys
import foundation_model.core.config, foundation_model.core.flags, foundation_model.training.approval
print(json.dumps({"torch_imported": "torch" in sys.modules}))
"""


def _run(code: str, cwd: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_ENABLED")}
    env.update({"PYTHONPATH": str(SRC), "FM_TEST_MODE": "1", "FM_TRAINING_HARD_LOCK": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    result = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True, timeout=300, check=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_importing_every_module_has_no_side_effects(tmp_path: Path) -> None:
    report = _run(IMPORT_EVERYTHING, tmp_path)
    assert report["modules"] > 50
    assert report["runs_started"] == 0
    assert report["new_threads"] == 0
    assert report["new_files"] == []
    assert list(tmp_path.iterdir()) == []


def test_configuration_and_the_approval_gate_do_not_need_torch(tmp_path: Path) -> None:
    assert _run(CORE_ONLY, tmp_path) == {"torch_imported": False}

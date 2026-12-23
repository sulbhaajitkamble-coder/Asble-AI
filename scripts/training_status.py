#!/usr/bin/env python3
"""Show whether training is locked and what each training stage would need.  Never trains.

Equivalent to ``fm train status`` followed by ``fm train stages``.  The five enable-flags
are read from the environment exactly as the gate reads them (only the literal ``true``
enables a flag); even with every flag set, a run additionally needs the CLI approval flag,
a matching run id, an owner-signed approval record, a hardware budget, a dataset manifest
and a passing validation report (docs/TRAINING_GUIDE.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from foundation_model.cli import main as fm_main

    if argv:
        print("training_status.py takes no arguments", file=sys.stderr)
        return 2
    code = fm_main(["train", "status"])
    print()
    return code or fm_main(["train", "stages"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

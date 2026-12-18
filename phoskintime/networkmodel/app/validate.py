"""``python -m phoskintime.networkmodel.app.validate CONFIG OUT.json``: ``phoskintime.networkmodel.run.api.validate_inputs(CONFIG)`` written as
JSON (the app runs it in a subprocess: the network model's modules are configured at import time)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m phoskintime.networkmodel.app.validate CONFIG OUT.json", file=sys.stderr)
        return 2
    from phoskintime.networkmodel.run import api
    report = api.validate_inputs(argv[0])
    out = {"ok": bool(report.ok), "errors": [str(e) for e in report.errors],
           "warnings": [str(w) for w in report.warnings], "counts": report.counts}
    Path(argv[1]).write_text(json.dumps(out, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

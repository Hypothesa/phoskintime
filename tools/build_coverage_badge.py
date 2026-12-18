#!/usr/bin/env python3
"""Write the coverage badge, ``docs/assets/badges/coverage.json``, from a coverage report. Standard library only.

The badge is a shields.io *endpoint* badge, the same kind as the README's pixi badge: shields.io reads this JSON at
view time and draws it in the style of the other badges, so nothing is generated as an image and no third-party
service, account or token is involved. The README and ``docs/index.md`` point at the copy on ``main``.

The ``coverage-badge`` package this replaces does not run on Python 3.14 (removed in v0.7.1).

Usage::

    pixi run -e dev coverage-badge                       # measure, then write the badge
    python tools/build_coverage_badge.py coverage.json   # from an existing report (coverage json / --cov-report=json)

The number is the report's ``totals.percent_covered`` -- the same figure ``pytest --cov`` prints as TOTAL, over the
files ``[tool.coverage.report] include`` names in pyproject.toml.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BADGE = ROOT / "docs" / "assets" / "badges" / "coverage.json"
#: (lowest percentage, shields.io colour), checked in order.
COLOURS = ((95.0, "brightgreen"), (90.0, "green"), (80.0, "yellowgreen"), (70.0, "yellow"), (60.0, "orange"),
           (0.0, "red"))


def colour(percent: float) -> str:
    """The badge colour of a coverage percentage."""
    for lowest, name in COLOURS:
        if percent >= lowest:
            return name
    return "red"


def shown(percent: float) -> float:
    """The figure the badge prints: one decimal, rounded **down**. Rounding to nearest would print 94.96 as 95.0, a
    target not reached; pytest-cov's integer TOTAL overstates in the same way."""
    return math.floor(float(percent) * 10.0) / 10.0


def badge(percent: float) -> dict:
    """The shields.io endpoint document for a coverage percentage."""
    return {"schemaVersion": 1, "label": "coverage", "message": f"{shown(percent):.1f}%", "color": colour(percent)}


def percent_covered(report: Path) -> float:
    """``totals.percent_covered`` of a coverage.py JSON report.

    Raises:
        SystemExit: If the file is missing or is not a coverage.py JSON report.
    """
    try:
        data = json.loads(Path(report).read_text(encoding="utf-8"))
        return float(data["totals"]["percent_covered"])
    except FileNotFoundError:
        raise SystemExit(f"{report}: no such report; run `pixi run -e dev coverage-badge` to measure first")
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"{report}: not a coverage.py JSON report ({exc})")


def main(argv=None) -> int:
    """Write the badge; print the figure."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("report", nargs="?", default="coverage.json", type=Path, help="coverage.py JSON report")
    ap.add_argument("--out", type=Path, default=BADGE, help="badge file to write")
    args = ap.parse_args(argv)
    percent = percent_covered(args.report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(badge(percent), indent=2) + "\n", encoding="utf-8")
    print(f"coverage {percent:.2f}% -> {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

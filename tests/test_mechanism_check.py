"""`phoskintime mechanism check|explain` and file:line in mechanism-file errors (model.toml_lines, model.explain)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from phoskintime.config.cli import app
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.explain import check, explain
from phoskintime.networkmodel.model.toml_lines import locate_message, scan

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "models" / "distributive.toml"
EXAMPLES = sorted((ROOT / "models" / "examples").glob("*.toml"))


def _edit(tmp_path, line_no: int, new: str, name="bad.toml") -> Path:
    lines = SHIPPED.read_text(encoding="utf-8").split("\n")
    lines[line_no - 1] = new
    out = tmp_path / name
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _line_of(pattern: str, nth: int = 1) -> int:
    hits = [i for i, s in enumerate(SHIPPED.read_text(encoding="utf-8").split("\n"), start=1) if re.match(pattern, s)]
    return hits[nth - 1]


def test_scan_finds_tables_entries_and_keys():
    text = SHIPPED.read_text(encoding="utf-8")
    lines = scan(text)
    assert lines.tables["ptm"] == _line_of(r"^\[ptm\]")
    assert lines.entries[("reactions", 1)] == _line_of(r"^\[\[reactions\]\]")
    assert lines.entries[("reactions", 3)] == _line_of(r"^\[\[reactions\]\]", 3)
    assert lines.keys[(("reactions", 3), "rate")] == _line_of(r"^rate\s*=", 3)
    assert lines.keys[("ptm", "modification")] == _line_of(r"^modification\s*=")
    assert lines.keys[(None, "format")] == _line_of(r"^format\s*=")
    assert locate_message(lines, "[[reactions]] #3 (translation): unknown symbol(s) ['x'] in rate") == \
        _line_of(r"^rate\s*=", 3)
    assert locate_message(lines, "nothing to point at") is None


def test_an_error_in_a_rate_law_names_file_and_line(tmp_path):
    # the shipped file takes the skeleton preset: its third own reaction (phospho_decay) is #7 of the merged list
    # (the preset's four first), and the line is the file's own
    n = _line_of(r"^rate\s*=", 3)
    bad = _edit(tmp_path, n, 'rate = "{E} * {X} * {nope}"')
    with pytest.raises(M.MechanismError,
                       match=rf"^{re.escape(str(bad))}:{n}: \[\[reactions\]\] #7 \(phospho_decay\): .*nope.*allowed"):
        M.load(bad)


def test_an_error_in_a_preset_entry_points_at_the_skeleton_line(tmp_path):
    from phoskintime.networkmodel.model.mechanism import with_line

    text = SHIPPED.read_text(encoding="utf-8")
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    line = _line_of(r"^skeleton\s*=")
    msg = f"{path}: [[reactions]] #2 (mrna_decay): rate must be a string"
    assert with_line(path, msg) == f"{path}:{line}: [[reactions]] #2 (mrna_decay): rate must be a string"
    # an own entry of the file: its own line (the first own reaction, #5 of the merged list)
    assert with_line(path, f"{path}: [[reactions]] #5 (phosphorylation): x") == \
        f"{path}:{_line_of(r'^\[\[reactions\]\]')}: [[reactions]] #5 (phosphorylation): x"


def test_an_error_in_a_table_key_names_its_line(tmp_path):
    n = _line_of(r"^modification\s*=")
    bad = _edit(tmp_path, n, "modification = 3")
    with pytest.raises(M.MechanismError, match=rf"^{re.escape(str(bad))}:{n}: \[ptm\] modification"):
        M.load(bad)


def test_a_toml_syntax_error_names_its_line(tmp_path):
    n = _line_of(r"^rate\s*=", 3)
    bad = _edit(tmp_path, n, 'rate = "{C} * {R}" junk')
    with pytest.raises(M.MechanismError, match=rf"^{re.escape(str(bad))}:{n}: not a TOML file"):
        M.load(bad)


@pytest.mark.parametrize("path", [SHIPPED, *(ROOT / "models" / f"{m}.toml" for m in
                                             ("sequential", "saturation", "combinatorial")), *EXAMPLES],
                         ids=lambda p: p.stem)
def test_every_shipped_and_example_file_checks_and_explains(path):
    mech, found = check(path)
    assert mech is not None and not [f for f in found if f.level == "error"]
    text = explain(path)
    for section in ("## States of a protein", "## Reactions", "## Parameters", "## Layers and observables",
                    "## Inputs", "## Experimental conditions"):
        assert section in text
    for g in M.parameter_groups_of(mech):
        assert f"\n{g.id} | " in text


def test_check_warns_about_a_group_no_rate_law_reads(tmp_path):
    from tests.mechanism_files import t3_with_unread_group

    path = t3_with_unread_group(tmp_path)
    _, found = check(path)
    warn = [f for f in found if f.level == "warning"]
    assert len(warn) == 1 and "'tf_scale'" in warn[0].message
    line = int(warn[0].where.rsplit(":", 1)[1])
    assert path.read_text(encoding="utf-8").split("\n")[line - 1].strip() == "[[parameters]]"
    assert any(f.level == "note" and "'A_i' is derived" in f.message for f in found)


def test_cli_check_and_explain(tmp_path):
    r = CliRunner().invoke(app, ["mechanism", "check", str(SHIPPED)])
    assert r.exit_code == 0 and "ok (7 reactions, 0 warning(s))" in r.output
    from tests.mechanism_files import t3_with_unread_group

    r = CliRunner().invoke(app, ["mechanism", "check", "--strict", str(t3_with_unread_group(tmp_path))])
    assert r.exit_code == 1 and "tf_scale" in r.output
    bad = _edit(tmp_path, _line_of(r"^modification\s*="), "modification = 3")
    r = CliRunner().invoke(app, ["mechanism", "check", str(bad)])
    assert r.exit_code == 1 and "error: [ptm] modification" in r.output and "fix:" in r.output
    r = CliRunner().invoke(app, ["mechanism", "explain", str(SHIPPED)])
    assert r.exit_code == 0 and "# distributive" in r.output
    r = CliRunner().invoke(app, ["mechanism", "explain", str(bad)])
    assert r.exit_code == 1 and f"{bad}:" in r.output

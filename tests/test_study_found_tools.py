"""Approved change P7 (owner, 2026-12-24): a study that names no KinOpt or TFOpt result uses the newest one in its
results_kinopt/ or results_tfopt/, with the same network check, and records that it was found. A named one always
wins; with none, nothing changes."""
from __future__ import annotations

import os
import shutil
import tomllib

import pytest

from phoskintime.study import load
from phoskintime.study.materialize import materialize
from tests.study_synthetic import write_study


@pytest.fixture(scope="module")
def workbook(tmp_path_factory):
    from phoskintime.networkmodel.run import api

    ex = api.write_example(tmp_path_factory.mktemp("ex") / "ex", n_starts=1, cores=1)
    return (ex if ex.is_dir() else ex.parent) / "data" / "kinopt_results.xlsx"


def _kinopt_of(conf) -> str:
    return tomllib.loads(conf.read_text())["networkmodel"]["kinopt"]


def test_none_found_nothing_changes(tmp_path):
    root = write_study(tmp_path / "s")
    st = load(root)
    assert "kinopt" not in st.tools and "tools_found" not in st.record()
    assert _kinopt_of(materialize(st, tmp_path / "run")) == ""


def test_the_newest_result_is_found_and_recorded(tmp_path, workbook):
    root = write_study(tmp_path / "s")
    old, new = root / "results_kinopt" / "a", root / "results_kinopt" / "b"
    for d in (old, new):
        d.mkdir(parents=True)
        shutil.copy(workbook, d / "kinopt_results.xlsx")
    os.utime(old / "kinopt_results.xlsx", (1_000_000_000, 1_000_000_000))
    st = load(root)
    assert st.tools["kinopt"] == new / "kinopt_results.xlsx"
    rec = st.record()["tools_found"]["kinopt"]
    assert rec["path"] == "results_kinopt/b/kinopt_results.xlsx" and rec["how"] == "found" and len(rec["sha256"]) == 64
    assert any("found in results_kinopt/" in w for w in st.warnings)
    assert st.tool_networks["kinopt"]["status"] in ("match", "not_compared", "no_network")  # today's check ran
    assert _kinopt_of(materialize(st, tmp_path / "run")) == str(new / "kinopt_results.xlsx")


def test_a_named_result_wins(tmp_path, workbook):
    root = write_study(tmp_path / "s")
    shutil.copy(workbook, root / "kinopt_results.xlsx")
    (root / "results_kinopt").mkdir()
    shutil.copy(workbook, root / "results_kinopt" / "kinopt_results.xlsx")
    cfg = root / "config.toml"
    cfg.write_text(cfg.read_text().replace("[study]\n", '[study]\nkinopt = "kinopt_results.xlsx"\n', 1))
    st = load(root)
    assert st.tools["kinopt"] == root / "kinopt_results.xlsx" and "tools_found" not in st.record()

"""networkpruning writes its tables and plots even without the result-directory layout, and says where in the log."""
import logging

import pytest

import phoskintime.common.results as results
from phoskintime.networkpruning import export, plotting


@pytest.mark.parametrize("module, fn, expect", [(export, "_base", "tables go to"), (plotting, "_plot_dir", "plots go to")])
def test_a_folder_without_the_layout_is_used_and_logged(tmp_path, monkeypatch, caplog, module, fn, expect):
    def broken(_):
        raise OSError("no layout here")

    monkeypatch.setattr(results, "ensure_result_dir", broken)
    with caplog.at_level(logging.WARNING, logger=module.__name__):
        root = getattr(module, fn)(tmp_path)
    assert root.is_dir() and str(root).startswith(str(tmp_path))
    assert any(expect in r.getMessage() and "no layout here" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("module, fn, part", [(export, "_base", "tables"), (plotting, "_plot_dir", "plots")])
def test_with_the_layout_nothing_is_logged(tmp_path, caplog, module, fn, part):
    with caplog.at_level(logging.WARNING, logger=module.__name__):
        root = getattr(module, fn)(tmp_path)
    assert part in root.parts and not caplog.records

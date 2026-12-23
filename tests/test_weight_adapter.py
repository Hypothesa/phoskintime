"""The network-weight adapter (data.weight_adapter; no-hardcoding run, phase 4): the one place between the external
network-weight results and the model, per built-in edge set."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from phoskintime.common.external_results import KINOPT, TFOPT
from phoskintime.networkmodel.data import weight_adapter as A


def test_the_adapter_supplies_beta_per_edge_set(tmp_path):
    wb = tmp_path / "k.xlsx"
    wb.write_bytes(b"not a real workbook: only hashed here")
    args = SimpleNamespace(kinopt=str(wb), tfopt="")
    w = A.from_load(args, source_beta={"site_kinases": {"K1": 0.4}, "regulators": {"T1": -0.2}},
                    site_beta={"site_kinases": {("K1", "S_1"): 0.6}, "regulators": {("T1", "S_9"): 1.2}})
    assert w.source_beta("site_kinases") == {"K1": 0.4}
    assert w.source_beta("regulators") == {"T1": -0.2}
    assert w.site_beta("site_kinases") == {("K1", "S_1"): 0.6}
    assert w.site_beta("regulators") == {("T1", "S_9"): 1.2}  # TFOpt's TF-site β (#87)
    # the tool names come from the file contract, not from this code
    assert w.of("site_kinases").tool == KINOPT.tool and w.of("regulators").tool == TFOPT.tool
    assert w.provenance("site_kinases") == {"tool": KINOPT.tool, "sheet": "Beta Values",
                                            "sha256": hashlib.sha256(wb.read_bytes()).hexdigest()}
    assert w.provenance("regulators") is None  # absent
    rec = w.record()
    assert rec["site_kinases"]["role"] == "kinopt" and rec["regulators"]["n_source_beta"] == 1
    with pytest.raises(KeyError, match="own edge set"):
        w.of("ligand_receptor")

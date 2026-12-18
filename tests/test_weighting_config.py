"""N4: uniform weighting is the only weighting. The weighting_method_* config keys were removed in v0.7.0 (owner
decision 2026-12-02): an old config that still sets one loads, and the key is ignored."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_uniform_accepted():
    from phoskintime.networkmodel.fit.posterior_objective import build_weight_functions

    assert build_weight_functions("uniform", "uniform")["protein"] == "uniform"


@pytest.mark.parametrize("prot,rna", [("inverse", "uniform"), ("uniform", "early_emphasis")])
def test_other_methods_rejected(prot, rna):
    from phoskintime.networkmodel.fit.posterior_objective import build_weight_functions

    with pytest.raises(ValueError, match="N4"):
        build_weight_functions(prot, rna)


def test_an_old_weighting_key_is_ignored(tmp_path):
    from phoskintime.config_loader import load_config_toml

    src = (ROOT / "configs" / "config.toml").read_text()
    p = tmp_path / "c.toml"
    p.write_text(src.replace("[networkmodel]\n", '[networkmodel]\nweighting_method_rna = "inverse"\n', 1))
    assert not hasattr(load_config_toml(p), "weighting_method_rna")

"""The posterior and analysis sections (phoskintime.networkmodel.run.sections; UPSTREAM_ZEUS_MCMC_PLAN section 2): config.toml documents
every key with the code's default, unknown keys and invalid values are refused."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from phoskintime.networkmodel.run import sections as S

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.toml"


def test_config_toml_holds_every_key_with_the_codes_default():
    doc = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    tables = {"posterior": doc["networkmodel"]["posterior"], "mcmc": doc["networkmodel"]["posterior"]["mcmc"],
              "ensemble": doc["analysis"]["ensemble"], "design": doc["analysis"]["design"]}
    schemas = {"posterior": S.POSTERIOR, "mcmc": S.MCMC, "ensemble": S.ENSEMBLE, "design": S.DESIGN}
    # [analysis.cbc_dec_26] left config.toml in v0.7.0: its defaults are the tool's, and reading the file gives them
    assert "cbc_dec_26" not in doc["analysis"]
    assert S.read(CONFIG)["cbc_dec_26"] == {k: key.default for k, key in S.CBC_DEC_26.items()}
    for name, schema in schemas.items():
        table = {k: v for k, v in tables[name].items() if k != "mcmc"}
        assert set(table) == set(schema), name
        for k, key in schema.items():
            assert table[k] == key.default, (name, k)
    text = CONFIG.read_text(encoding="utf-8")
    for schema in schemas.values():  # every key has its comment
        for key in schema.values():
            assert key.help.split(" ")[0] in text


@pytest.mark.parametrize("doc, message", [
    ({"networkmodel": {"posterior": {"methd": "laplace"}}}, "unknown key"),
    ({"networkmodel": {"posterior": {"method": "nuts"}}}, "must be one of"),
    ({"networkmodel": {"posterior": {"mcmc": {"walkers_per_dim": 0}}}}, "must be in"),
    ({"networkmodel": {"posterior": {"mcmc": {"proteins": []}}}}, "non-empty list"),
    ({"analysis": {"ensemble": {"outputs": ["bands", "movie"]}}}, "non-empty list of"),
    ({"analysis": {"posters": {}}}, "unknown section"),
    ({"analysis": {"cbc_dec_26": {"dense_points": 2.5}}}, "integer"),
    ({"analysis": {"design": {"early_times": []}}}, "auto\" or a non-empty list"),
    ({"analysis": {"design": {"late_times": [-1.0]}}}, "times must be >= 0"),
    ({"analysis": {"design": {"designs": ["D7"]}}}, "non-empty list of"),
    ({"analysis": {"design": {"perturbation_factor": 1.0}}}, "must be in"),
])
def test_invalid_sections_are_refused(doc, message):
    with pytest.raises(S.SectionError, match=message):
        S.from_toml(doc)


def test_defaults_fill_missing_keys():
    out = S.from_toml({"networkmodel": {"posterior": {"method": "mcmc", "mcmc": {"proteins": "all"}}}})
    assert out["posterior"] == {"method": "mcmc", "laplace_draws": 1000}
    assert out["mcmc"]["proteins"] == "all" and out["mcmc"]["chains"] == 2
    assert out["ensemble"]["horizon_h"] == 72.0


def test_design_times_are_auto_or_sorted_unique():
    assert S.from_toml({})["design"]["early_times"] == "auto"
    assert S.from_toml({"analysis": {"design": {"late_times": [2880, 1440, 1440]}}})["design"]["late_times"] == [
        1440.0, 2880.0]

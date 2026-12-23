"""PhosKinTime ships no dataset: the config names no data file, an absent input is refused, an unknown model is refused."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from phoskintime.config_loader import load_config_toml
from phoskintime.networkmodel.data import io as nm_io
from phoskintime.networkmodel.data.dataset import REQUIRED_INPUTS, DatasetSpec, load_dataset
from phoskintime.networkmodel.model import families

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "configs" / "config.toml"


def test_the_shipped_config_names_no_dataset():
    text = SHIPPED.read_text(encoding="utf-8")
    for pattern in (r"\.\./data/", r"\.\./results", r"results_\w+\"", r"processing/", r"input[1-4]", r"(?i)tnbc",
                    r"ABL2", r"EGFR"):
        assert not re.search(pattern, text), pattern
    nm = tomllib.loads(text)["networkmodel"]
    for key in ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt", "collectri"):
        assert nm[key] == "", key
    assert all(nm["timepoints"][k] == [] for k in ("protein", "phospho_protein", "rna"))


def test_the_shipped_analysis_sections_take_every_protein():
    cfg = load_config_toml(SHIPPED)
    assert cfg.sections["mcmc"]["proteins"] == "all"
    assert cfg.sections["ensemble"]["proteins"] == "all"


def test_an_absent_input_key_has_no_default_file(tmp_path):
    conf = tmp_path / "config.toml"
    conf.write_text("[networkmodel]\ntime_unit = \"min\"\n", encoding="utf-8")
    cfg = load_config_toml(conf)
    for value in (cfg.kinase_net, cfg.tf_net, cfg.ms_data, cfg.rna_data, cfg.kinopt_results, cfg.tfopt_results):
        assert value == ""
    assert Path(cfg.results_dir) == tmp_path / "results"


def _spec(**kw):
    base = dict(kinase_net="k.csv", tf_net="t.csv", ms="ms.csv", rna="", time_points={"protein": (0.0, 5.0),
                                                                                      "rna": ()},
                options={"time_unit": "min"})
    base.update(kw)
    return DatasetSpec(**base)


@pytest.mark.parametrize("key", REQUIRED_INPUTS)
@pytest.mark.parametrize("value", ["", None, "NA", "-"])
def test_a_required_input_that_is_not_set_is_refused(key, value):
    with pytest.raises(nm_io.InputError, match=rf"\[networkmodel\] {key} not set"):
        load_dataset(_spec(**{key: value}))


def test_an_empty_protein_grid_is_refused():
    with pytest.raises(nm_io.InputError, match=r"\[networkmodel.timepoints\] protein is empty"):
        load_dataset(_spec(time_points={"protein": (), "rna": ()}))


def test_an_empty_rna_grid_is_refused_only_when_rna_is_set():
    with pytest.raises(nm_io.InputError, match=r"\[networkmodel.timepoints\] rna is empty"):
        load_dataset(_spec(rna="rna.csv"))
    with pytest.raises(FileNotFoundError):  # rna not set: the check passes and the reader looks for k.csv
        load_dataset(_spec())


@pytest.mark.parametrize("name, code", [("distributive", 0), ("Sequential", 1), (" successive ", 1),
                                        ("combinatorial", 2), ("saturation", 4), ("SATURATING", 4), (2, 2)])
def test_the_families_and_their_aliases(name, code):
    assert families.model_code(name) == code
    assert families.family(name) == families.MODEL_NAMES[code]


@pytest.mark.parametrize("bad", ["distributiv", "", "custom", 3, -1, True, None])
def test_an_unknown_model_is_refused(bad):
    with pytest.raises(ValueError, match="unknown model"):
        families.model_code(bad)


def test_an_unknown_default_model_is_refused_with_the_file_and_key(tmp_path):
    conf = tmp_path / "config.toml"
    conf.write_text("[networkmodel]\n[networkmodel.models]\ndefault_model = \"distributiv\"\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"config.toml \[networkmodel.models\] default_model: unknown model"):
        load_config_toml(conf)


def test_a_config_without_default_model_takes_the_shipped_default(tmp_path):
    conf = tmp_path / "config.toml"
    conf.write_text("[networkmodel]\n", encoding="utf-8")
    assert load_config_toml(conf).model == tomllib.loads(SHIPPED.read_text())["networkmodel"]["models"]["default_model"]


def _mech_config(tmp_path, mechanism, models=""):
    conf = tmp_path / "config.toml"
    conf.write_text(f'[networkmodel]\ntime_unit = "min"\nmechanism = "{mechanism}"\n{models}', encoding="utf-8")
    return conf


def test_a_named_mechanism_file_is_the_model(tmp_path, recwarn):
    """v0.7.4: default_model only chooses PhosKinTime's own file when mechanism is empty."""
    seq = ROOT / "models" / "sequential.toml"
    assert load_config_toml(_mech_config(tmp_path, seq)).model == "sequential"
    assert not [w for w in recwarn if "is ignored" in str(w.message)]
    with pytest.warns(UserWarning, match="default_model = 'distributive' is ignored"):
        cfg = load_config_toml(_mech_config(tmp_path, seq, '[networkmodel.models]\ndefault_model = "distributive"\n'))
    assert cfg.model == "sequential"
    # a family label of the file's own: the run's family stays the record (default_model); the file is the model
    own = ROOT / "models" / "examples" / "kinase_complex.toml"
    assert load_config_toml(_mech_config(tmp_path, own)).model == "distributive"
    assert load_config_toml(_mech_config(tmp_path, "")).model == "distributive"

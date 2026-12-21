"""Structural checks on the shipped config.toml (X8: inference keys under [networkmodel]; misplaced keys warn)."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

CONFIG_TOML = Path(__file__).resolve().parents[1] / "configs" / "config.toml"

# Keys that phoskintime.config_loader.load_config_toml reads from the [networkmodel] table.
NETWORKMODEL_INFERENCE_KEYS = (
    "n_starts",
    "profile_likelihood",
    "profile_indices",
)


def test_networkmodel_inference_keys_are_not_under_hyperedge_preprocessing():
    """None of the networkmodel inference keys may sit under [networkmodel.hyperedge_preprocessing]."""
    with CONFIG_TOML.open("rb") as fh:
        cfg = tomllib.load(fh)
    hyperedge = cfg.get("networkmodel", {}).get("hyperedge_preprocessing", {})

    misplaced = [key for key in NETWORKMODEL_INFERENCE_KEYS if key in hyperedge]

    assert misplaced == []


def test_misplaced_known_key_warns(tmp_path):
    from phoskintime.config_loader import load_config_toml

    src = CONFIG_TOML.read_text()
    p = tmp_path / "c.toml"
    p.write_text(src.replace("[networkmodel.hyperedge_preprocessing]\n",
                             "[networkmodel.hyperedge_preprocessing]\nn_starts = 3\n", 1))
    # round 4: under strict inputs (the default) a misplaced key is an error, under lenient ones a warning
    with pytest.raises(ValueError, match=r"n_starts: not a key of this table \(it is read from \[networkmodel\]\)"):
        load_config_toml(p)
    p.write_text(p.read_text().replace("[networkmodel]\n", '[networkmodel]\ninput_strictness = "lenient"\n', 1))
    with pytest.warns(UserWarning, match="X8"):
        load_config_toml(p)


def test_shipped_config_loads_without_misplaced_key_warning(recwarn):
    from phoskintime.config_loader import load_config_toml

    cfg = load_config_toml(CONFIG_TOML)
    assert cfg.n_starts == 20  # owner decision 2026-12-02 (Part E)
    assert not [w for w in recwarn if "X8" in str(w.message)]


@pytest.mark.parametrize("key, value", [("optimizer", '"lbfgsb"'), ("max_iter", "200"), ("posterior_sampling", "true"),
                                        ("bayes_chains", "4"), ("bayes_sigma_prior_sd", "1.0"),
                                        ("observable_scaling", '"analytic_scale"'), ("bayes_pooling", '"none"'),
                                        ("hyperparam_scan", "false"), ("profile_grid_size", "10")])
def test_keys_removed_in_v070_are_refused_with_the_reason(tmp_path, key, value):
    """A config that sets a key removed in v0.7.0 (phoskintime.config_loader.RETIRED_KEYS) is refused, naming the key and why."""
    from phoskintime.config_loader import RETIRED_KEYS, load_config_toml

    p = tmp_path / "c.toml"
    p.write_text(CONFIG_TOML.read_text().replace("[networkmodel]\n", f"[networkmodel]\n{key} = {value}\n", 1))
    with pytest.raises(ValueError, match="removed in v0.7.0") as exc:
        load_config_toml(p)
    assert key in str(exc.value) and RETIRED_KEYS[key] in str(exc.value)


def test_the_shipped_config_sets_no_retired_key():
    from phoskintime.config_loader import RETIRED_KEYS

    with CONFIG_TOML.open("rb") as fh:
        nm = tomllib.load(fh)["networkmodel"]
    assert not set(nm) & set(RETIRED_KEYS)


def test_fit_engine_jax_is_refused_and_pypesto_accepted(tmp_path):
    from phoskintime.config_loader import load_config_toml

    src = CONFIG_TOML.read_text()
    assert '\nfit_engine = "sbmlsim"\n' in src
    p = tmp_path / "c.toml"
    p.write_text(src.replace('\nfit_engine = "sbmlsim"\n', '\nfit_engine = "jax"\n'))
    with pytest.raises(ValueError, match="removed in v0.7.0"):
        load_config_toml(p)
    p.write_text(src.replace('\nfit_engine = "sbmlsim"\n', '\nfit_engine = "pypesto"\n'))
    assert load_config_toml(p).options["fit_engine"] == "pypesto"


def test_fit_tolerance_reaches_sbmlsims_least_squares():
    """Part E (owner decision 2026-12-02): fit_tolerance (default 1e-12) is ftol/xtol/gtol of every sbmlsim fit; runs
    recorded before the option assume sbmlsim's former default 1e-8."""
    from phoskintime.networkmodel.fit.fit_sbmlsim import lsq_options
    from phoskintime.networkmodel.run.options import BY_KEY

    assert BY_KEY["fit_tolerance"].default == 1e-12
    assert lsq_options({"options": {"fit_tolerance": 1e-11}}) == {"ftol": 1e-11, "xtol": 1e-11, "gtol": 1e-11}
    assert lsq_options({})["ftol"] == 1e-8  # a run without the option: the value its fit used

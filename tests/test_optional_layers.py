"""A layer without an [[observables]] entry is not observed (no-hardcoding phase 2, step 4: mRNA optional).

``models/examples/no_mrna_layer.toml`` observes protein and phospho only: the mRNA data of the example project are
not fitted (data mode, loss data, likelihood rows), not exported to PEtab and not in the trajectories; the protein
and phospho rows are the distributive preset's, bit for bit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phoskintime.networkmodel.model import mechanism as M

EXAMPLE = M.MODELS_DIR / "examples" / "no_mrna_layer.toml"


def _problem(tmp_path, *extra):
    from phoskintime.networkmodel.run import api

    conf = api.write_example(tmp_path / "proj")
    return api.problem(conf, list(extra), work_dir=tmp_path / "w")


def test_the_mrna_layer_is_left_out(tmp_path):
    from phoskintime.networkmodel.exchange.petab import export_problem
    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.sim.trajectory import measure_trajectory

    full = _problem(tmp_path / "full")
    part = _problem(tmp_path / "part", "--mechanism", str(EXAMPLE))
    assert full.data_mode.fit_mrna and not part.data_mode.fit_mrna
    assert part.data_mode.available_layers == ("protein", "phospho")
    assert len(part.loss_data["obs_rna"]) == 0 and len(full.loss_data["obs_rna"]) > 0
    assert list(part.parameter_names) == list(full.parameter_names)  # the model itself is the preset's
    theta = np.asarray(full.theta_start, float)
    assert np.array_equal(theta, np.asarray(part.theta_start, float))
    _, Yf = full.numpy_objective().trajectory(theta)
    _, Yp = part.numpy_objective().trajectory(theta)
    assert np.array_equal(Yf, Yp)
    pf = predict_observables(Yf, full.loss_data, full.data_mode)
    pp = predict_observables(Yp, part.loss_data, part.data_mode)
    assert set(pp) == {"protein", "phospho"}
    for m in pp:  # the observed layers' rows are the preset's, bit for bit
        for a, b in zip(pf[m], pp[m]):
            assert np.array_equal(a, b), m
    # the objective is the preset's minus its mRNA term (linear_fc_mse: λ_m MSE_m per layer)
    tf, tp = full.terms(theta), part.terms(theta)
    assert "mrna" not in tp["breakdown"]
    assert np.isclose(tp["data_term"], tf["data_term"] - full.lambdas["rna"] * tf["breakdown"]["mrna"], rtol=1e-14)
    export_problem(part, theta, tmp_path / "petab", eff=part.settings)
    obs = pd.read_csv(tmp_path / "petab" / "observables.tsv", sep="\t")
    assert not obs["observableId"].str.startswith("obs_mrna").any()
    tp_ = part.settings["time_points"]
    _, r, _ = measure_trajectory(Yp, part.sys.idx, part.numpy_objective().time_grid, tp_["protein"], tp_["rna"],
                                 tp_["phospho"], baseline_times=part.sys.baseline_times)
    assert r.empty


def test_explain_names_the_unobserved_layer():
    from phoskintime.networkmodel.model.explain import explain

    text = explain(EXAMPLE)
    assert "mrna: not observed" in text

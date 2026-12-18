"""S7: one seed is threaded through the networkmodel sensitivity
analysis (sampling AND the bootstrap confidence intervals of SALib's analyze), honouring --seed."""
import inspect

import numpy as np

def test_salib_morris_is_deterministic_for_a_fixed_seed():
    from SALib.analyze import morris as ma
    from SALib.sample import morris as ms

    problem = {"num_vars": 3, "names": ["a", "b", "c"], "bounds": [[0, 1]] * 3}

    def run(seed):
        X = ms.sample(problem, N=6, num_levels=4, local_optimization=True, seed=seed)
        Y = X @ np.array([1.0, 2.0, 0.5]) + np.sin(X[:, 0])
        return X, ma.analyze(problem, X, Y, num_levels=4, seed=seed)

    (X1, S1), (X2, S2) = run(5), run(5)
    np.testing.assert_array_equal(X1, X2)
    for key in ("mu", "mu_star", "sigma", "mu_star_conf"):
        np.testing.assert_array_equal(np.asarray(S1[key]), np.asarray(S2[key]))


def test_networkmodel_sensitivity_takes_the_run_seed():
    import phoskintime.networkmodel.uncertainty.sensitivity as ns

    assert "seed" in inspect.signature(ns.run_sensitivity_analysis).parameters
    src = inspect.getsource(ns.run_sensitivity_analysis)
    assert "seed=seed" in src.split("morris.sample(")[1].split("\n    )")[0]
    assert "seed=seed" in src.split("analyze(")[1].split("\n    )")[0]
    runner_src = inspect.getsource(__import__("phoskintime.networkmodel.run.runner", fromlist=["main"]).main)
    call = runner_src.split("run_sensitivity_analysis(")[1].split("\n        )")[0]
    assert "seed=args.seed" in call

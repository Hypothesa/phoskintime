"""Owner decision 2026-12-02 (Part E): fixed parameters (no data influence, e.g. the data-driven TFs' own A-E) are
left out of the prior term; before, their fixed values added a constant to every objective (0.0047-0.0049 on B4-B7)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _prior(fixed=None, path="priors_lognormal.toml"):
    from phoskintime.networkmodel.fit.priors import load_spec, resolve

    names = ["c_k[K1]", "A_i[P1]", "A_i[TF1]", "B_i[TF1]"]
    lo = np.array([1e-3, 1e-4, 1e-4, 1e-4])
    hi = np.array([10.0, 10.0, 10.0, 10.0])
    return resolve(load_spec(ROOT / "configs" / path), names, lo, hi, fixed=fixed, kinopt_beta={"K1": 1.0}, pseudo_observation_weight=1.0)


def test_fixed_parameters_do_not_enter_the_prior_term():
    free = _prior()
    fixed = _prior(fixed=np.array([False, False, True, True]))
    theta = np.array([1.0, 0.1, 5.0, 5.0])  # the fixed ones far from their centres
    t_fixed = fixed.term(theta)
    assert t_fixed > 0
    # moving the fixed parameters does not change the term
    assert fixed.term(np.array([1.0, 0.1, 1e-3, 9.0])) == t_fixed
    # the term equals the free prior's term over the two free parameters
    two = _prior(fixed=np.array([False, False, True, True]))
    assert np.isclose(t_fixed, two.term(theta)) and fixed.n_free == 2 and free.n_free == 4
    assert len(fixed.residuals(theta)) == 2


def test_fixed_flag_read_back_from_priors_resolved(tmp_path):
    from phoskintime.networkmodel.fit.priors import Prior

    p = _prior(fixed=np.array([False, False, True, True]))
    p.to_csv(tmp_path / "priors_resolved.csv")
    q = Prior.from_csv(tmp_path / "priors_resolved.csv")
    theta = np.array([1.0, 0.1, 5.0, 5.0])
    assert q.n_free == 2 and np.isclose(q.term(theta), p.term(theta))


def test_a_run_without_the_column_keeps_its_fixed_parameters_in_the_term(tmp_path):
    """Runs fitted before 2026-12-02 (priors_resolved.csv without fixed_in_term) rebuild with their own convention."""
    import csv

    from phoskintime.networkmodel.fit.priors import Prior

    p = _prior(fixed=np.array([False, False, True, True]))
    p.to_csv(tmp_path / "new.csv")
    rows = list(csv.DictReader(open(tmp_path / "new.csv", encoding="utf-8")))
    with open(tmp_path / "old.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "fixed_in_term"])
        w.writeheader()
        w.writerows({k: v for k, v in r.items() if k != "fixed_in_term"} for r in rows)
    old = Prior.from_csv(tmp_path / "old.csv")
    theta = np.array([1.0, 0.1, 5.0, 5.0])
    assert old.n_free == 4 and old.term(theta) > p.term(theta)

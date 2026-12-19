"""Experiment design analysis (T1.6, report only): which additional data would constrain the flat directions (N27)?

Candidate designs add rows (or a second condition) to the current design and are scored with the Fisher information of
the standardised observables (phoskintime.networkmodel.uncertainty.sensitivity_matrix), all computed on the run's SBML model (its drive,
observables and initial state) with central-difference Jacobians:

- D1 denser early sampling: protein and phospho at 1.5, 3, 6, 12, 20, 45 min (the measured series);
- D2 later times: every measured series at 1440 and 2880 min (assumes the drive's extrapolation, "hold" by default);
- D3 an RNA value at t = 0 (the RNA reference stays the first RNA time);
- D4 absolute levels: ln mRNA and ln total protein (not fold changes) at the measured times;
- D5 perturbations as a second condition at the measured times: each kinase inhibited to 50 % (c_k × 0.5) and each
  TF target's transcription halved (A_i × 0.5) — the single perturbation with the largest Δ log det over both
  kinds is reported;
- D6 replicates: the current rows measured twice (σ/√2; the trivial baseline any design must beat).

Score per design: numerical rank of S, Δ log det F_post against the current design (D-optimality), the smallest
eigenvalue of F_post restricted to the current design's near-null subspace (E-optimality on the flat directions), the
number of predicted two-sided parameters, and which named near-null combinations get resolved. Entry point:
`score_designs`.

References:
    - D-optimality (maximise log det of the Fisher information): Kiefer J., Wolfowitz J. (1960) The equivalence of
      two extremum problems. Canadian Journal of Mathematics 12: 363–366. https://doi.org/10.4153/CJM-1960-030-4
    - D- and E-optimality and the other criteria: Atkinson A.C., Donev A.N., Tobias R.D. (2007) Optimum
      Experimental Designs, with SAS. Oxford University Press. https://doi.org/10.1093/oso/9780199296590.001.0001
"""
from __future__ import annotations

import numpy as np

D1_TIMES = (1.5, 3.0, 6.0, 12.0, 20.0, 45.0)
D2_TIMES = (1440.0, 2880.0)


def _series(problem):
    """Return the measured series of the current design, sorted: ``[(modality, protein index, site index or -1)]``."""
    ld = problem.loss_data
    out = set()
    for m, key in (("protein", "prot"), ("mrna", "rna"), ("phospho", "pho")):
        if not getattr(problem.data_mode, f"fit_{m}", False):
            continue
        p = np.asarray(ld[f"p_{key}"])
        s = np.asarray(ld["s_pho"]) if m == "phospho" else np.full(p.size, -1)
        out |= {(m, int(a), int(b)) for a, b in zip(p, s)}
    return sorted(out)


def design_rows_function(problem, rows, grid, *, absolute=False, hook=None):
    """Build f(raw) -> model values of ``rows`` on ``grid``.

    Values are fold changes against the run's baseline times (the nearest grid times), ln under the log model, or ln
    absolute levels (``absolute``). Logs are taken of values floored at ``FC_FLOOR``.

    Args:
        problem (phoskintime.networkmodel.fit.problem.Problem): The run's problem.
        rows (list): ``[(modality, protein, site, time)]``, modality "protein", "mrna" or "phospho", site -1 for none;
            every time must be on ``grid``.
        grid (array-like): Solver time grid.
        absolute (bool): Unnormalised levels (always on the ln scale) instead of fold changes.
        hook (Callable | None): Called after every parameter update (a condition's perturbations,
            ``sensitivity_matrix.solve``); None for the run's own condition.

    Returns:
        Callable: ``f(raw) -> np.ndarray`` with one value per row.
    """
    from phoskintime.networkmodel.data.baselines import fc_floor_of
    from phoskintime.networkmodel.fit.objective_np import _observable
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import solve

    ld = problem.loss_data
    FC_FLOOR = fc_floor_of(ld)  # noqa: N806 (the run's fc_floor)
    pm = np.asarray(ld["prot_map"], dtype=np.int64).reshape(-1, 2)
    offsets, counts = pm[:, 0], pm[:, 1]
    n_sites = np.asarray(ld.get("n_sites", counts), dtype=np.int64)
    layout = str(ld.get("state_layout", "standard"))
    from phoskintime.networkmodel.fit.objective_np import _forms_of, _observables_of

    forms, observables = _forms_of(ld), _observables_of(ld)
    tables = ld.get("form_tables")  # a generated form table per protein (model.form_table)
    if observables.scale_offset_groups:
        raise NotImplementedError("the experiment design's observables have no scale / offset; this model's "
                                  f"[[observables]] declare {observables.scale_offset_groups}")
    grid = np.asarray(grid, dtype=float)
    bt = getattr(problem.sys, "baseline_times", None) or {}
    base = {m: int(np.argmin(np.abs(grid - float(bt.get(k, grid[0]))))) for m, k in
            (("protein", "protein"), ("mrna", "rna"), ("phospho", "phospho"))}
    tidx = {float(t): k for k, t in enumerate(grid)}
    from phoskintime.networkmodel.fit.noise import gaussian_log_model

    log_model = gaussian_log_model(problem, "the experiment design") or absolute

    def f(raw):
        Y = solve(problem, raw, grid, hook=hook)
        vals = []
        for m, p, s, t in rows:
            h = _observable(Y, int(offsets[p]), int(counts[p]), int(n_sites[p]), tidx[float(t)], base[m], layer=m,
                            site=max(int(s), 0), layout=layout, normalise=not absolute, forms=forms,
                            observables=observables, floor=FC_FLOOR,
                            table=tables[p] if tables is not None else None)
            vals.append(np.log(max(float(h), FC_FLOOR)) if log_model else float(h))
        return np.asarray(vals, dtype=float)

    return f


def extra_rows(problem, design: str) -> tuple[list, np.ndarray, bool]:
    """Return the extra rows of design D1, D2, D3 or D4, with the grid to solve on.

    Args:
        problem (phoskintime.networkmodel.fit.problem.Problem): The run's problem.
        design (str): "D1", "D2", "D3" or "D4".

    Returns:
        tuple[list, np.ndarray, bool]: (rows, grid, absolute); ``absolute`` is True for D4.

    Raises:
        ValueError: Unknown ``design``.
    """
    series = _series(problem)
    tp = {m: np.asarray(v, dtype=float) for m, v in (getattr(problem.sys, "_time_points", None) or {}).items()}
    grid0 = np.asarray(problem.solver_times, dtype=float)
    if design == "D1":
        rows = [(m, p, s, t) for (m, p, s) in series if m in ("protein", "phospho") for t in D1_TIMES]
        return rows, np.unique(np.concatenate([grid0, D1_TIMES])), False
    if design == "D2":
        rows = [(m, p, s, t) for (m, p, s) in series for t in D2_TIMES]
        return rows, np.unique(np.concatenate([grid0, D2_TIMES])), False
    if design == "D3":
        rows = [(m, p, s, 0.0) for (m, p, s) in series if m == "mrna"]
        return rows, np.unique(np.concatenate([grid0, [0.0]])), False
    if design == "D4":
        times = tp.get("protein", grid0)
        rows = [(m, p, s, float(t)) for (m, p, s) in series if m in ("protein", "mrna") for t in times
                if float(t) in set(grid0.tolist())]
        return rows, grid0, True
    raise ValueError(f"unknown design {design!r}")


def score_designs(problem, theta_raw, sigma: dict, *, names=None, prior_precision=None, rank_tol=1e-6,
                  designs=("D1", "D2", "D3", "D4", "D5", "D6")) -> dict:
    """Score the designs at raw θ (see the module docstring).

    The current design's summary comes from `fisher_summary`; each design's S rows are appended and summarised with
    the extra keys ``flat_min_eigenvalue``, ``delta_log_det``, ``two_sided`` and ``design``. A design that fails is
    reported as ``{"design", "failed"}``; one without rows as ``{"design", "skipped"}``.

    Args:
        problem (phoskintime.networkmodel.fit.problem.Problem): The run's problem.
        theta_raw (array-like): Raw parameter vector.
        sigma (dict): Per-modality noise of the standardised rows (their mean is used for modalities not listed).
        names (list[str] | None): Names of all parameters (restricted to the free ones).
        prior_precision (array-like | None): Diagonal prior precision of all parameters.
        rank_tol (float): Relative singular-value threshold.
        designs (Iterable[str]): Designs to score.

    Returns:
        dict: ``current`` (with ``two_sided`` and ``flat_dimension``) and one entry per design.
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import central_jacobian, fisher_summary, sensitivity_matrix

    theta_raw = np.asarray(theta_raw, dtype=float)
    base = sensitivity_matrix(problem, theta_raw, sigma)
    free = base["free"]
    names = [n for n, f in zip(names, free) if f] if names is not None else None
    theta_phys = np.asarray(P.to_physical_np(theta_raw), dtype=float)[free]
    lo = np.asarray(P.to_physical_np(problem.lower), dtype=float)[free]
    hi = np.asarray(P.to_physical_np(problem.upper), dtype=float)[free]
    pp = None if prior_precision is None else np.asarray(prior_precision, dtype=float)[free]
    current = fisher_summary(base["S"], prior_precision=pp, names=names, rank_tol=rank_tol, theta=theta_phys,
                             lower=lo, upper=hi)
    _, _, Vt = np.linalg.svd(base["S"], full_matrices=False)
    rel = np.asarray(current["relative"])
    flat = Vt[rel <= max(rank_tol, 1e-3)] if rel.size else np.zeros((0, base["S"].shape[1]))

    def jac(fun):
        return central_jacobian(fun, theta_raw, free)

    def summarise(S_new, label):
        out = fisher_summary(S_new, prior_precision=pp, names=names, rank_tol=rank_tol, theta=theta_phys, lower=lo,
                             upper=hi)
        F = S_new.T @ S_new + (np.diag(pp) if pp is not None else 0.0)
        out["flat_min_eigenvalue"] = float(np.linalg.eigvalsh(flat @ F @ flat.T).min()) if len(flat) else float("nan")
        out["delta_log_det"] = out["log_det_F"] - current["log_det_F"]
        out["two_sided"] = sum(lab.startswith("two-sided") for lab in out["labels"])
        out["design"] = label
        return out

    sig_mean = float(np.mean(list(sigma.values())))
    results = {"current": {**current, "two_sided": sum(lab.startswith("two-sided") for lab in current["labels"]),
                           "flat_dimension": int(len(flat))}}
    for d in designs:
        try:
            if d == "D6":
                results[d] = summarise(np.vstack([base["S"], base["S"]]), "replicates (σ/√2)")
            elif d == "D5":
                best = None
                for kind, grp in (("kinase inhibition c_k × 0.5", "c_k"), ("knock-down A_i × 0.5", "A_i")):
                    sl = problem.layout.get(grp)
                    if sl is None:
                        continue
                    for j in range(sl.start, sl.stop):
                        if not free[j]:
                            continue
                        rows = [(m, p, s, float(t)) for (m, p, s) in _series(problem)
                                for t in np.asarray(problem.solver_times)]
                        f = design_rows_function(problem, rows, np.asarray(problem.solver_times))

                        def cond(raw, j=j):  # the second condition: parameter j halved
                            raw = np.asarray(raw, dtype=float).copy()
                            phys = float(np.asarray(P.to_physical_np(raw[j:j + 1], index=[j]))[0])
                            raw[j] = float(np.asarray(P.to_raw_np(np.asarray([0.5 * phys]), index=[j]))[0])
                            return f(raw)

                        sig_rows = np.asarray([sigma.get(m, sig_mean) for m, *_ in rows])[:, None]
                        S_new = np.vstack([base["S"], jac(cond) / sig_rows])
                        sc = summarise(S_new, f"{kind}: {names[int(np.sum(free[:j]))] if names else j}")
                        if best is None or sc["delta_log_det"] > best["delta_log_det"]:
                            best = sc
                if best is not None:
                    results[d] = best
            else:
                rows, grid, absolute = extra_rows(problem, d)
                if not rows:
                    results[d] = {"design": d, "skipped": "no rows"}
                    continue
                f = design_rows_function(problem, rows, grid, absolute=absolute)
                S_extra = jac(f) / np.asarray([sigma.get(m, sig_mean) for m, *_ in rows])[:, None]
                results[d] = summarise(np.vstack([base["S"], S_extra]), d)
        except Exception as exc:  # reported per design, not hidden
            results[d] = {"design": d, "failed": repr(exc)}
    return results

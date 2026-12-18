"""Uncertain input drives after the last data point: Gaussian-process continuations for the Explorer.

Every kinase drive ``K_<kinase>`` and data-driven TF drive ``TFD_<tf>`` of a run's model is a piecewise curve through
the measured fold changes that holds its last value ``v`` after the last data time ``t_last``. Here that held value
becomes a smooth continuation

    K(t) = v · exp(Σ_j a_j · g_j(t)),    g_j(t) = b_j(t) − b_j(t_last),    b_j(t) = exp(−((log(1 + t) − c_j) / w)²)

with bumps ``b_j`` evenly spaced in log time between ``t_last`` and the end of the simulation. The bumps ``g_j`` are
shared by every drive (one assignment rule each), each drive's continuation is one rule ``gpt_<drive>`` and its
coefficients ``gpa_<drive>_<j>`` are parameters. The model is therefore compiled once, and a draw is only a set of
parameter values: all draws run as one parallel scan. There is no switch point beyond the one each drive already
has at ``t_last``.

The coefficients come from one Gaussian process per drive, fitted to the log of its measured values against
``log(1 + t)`` (prior mean 0: fold change 1, the unstimulated level; Matérn ν = 5/2 with a length scale of at least
``LS_MIN``, the spacing of the measurements). Each draw of the GP after ``t_last``, pinned to the last measured value,
is projected onto the bumps. The SBML holds the coefficients of the GP mean, so the model as written follows the
mean continuation; a draw overrides them.

Only the Explorer's simulations use this; the fit and the run's model are not changed.
"""
from __future__ import annotations

import re
import warnings
from functools import lru_cache

import numpy as np

LS_MIN = 0.5  # shortest GP length scale, in log(1 + t / min): about the spacing of the measurements
N_NODES = 40  # times after t_last at which a GP draw is evaluated before its projection on the bumps
MIN_SPREAD = 1e-3  # a drive whose drawn log paths differ less than this (standard deviation) is not varied
WIDTH = 1.2  # bump width, in bump spacings
_LAST = re.compile(r"time\s*<=?\s*([0-9.eE+-]+)")


def drive_tails(doc) -> list[tuple]:
    """``[(rule, var, t_last, v_last, knots)]`` of every drive rule of a libSBML document that holds a plain number
    after its last data time (``knots``: its measured points, (time, value))."""
    import libsbml

    from phoskintime.networkmodel.app.explorer import _knots

    out = []
    for r in doc.getModel().getListOfRules():
        var = r.getVariable() if r.isAssignment() else ""
        if not (var.startswith("K_") or var.startswith("TFD_")):
            continue
        node = r.getMath()
        n = node.getNumChildren()
        if node.getType() != libsbml.AST_FUNCTION_PIECEWISE or n < 3 or n % 2 == 0 or not node.getChild(n - 1).isNumber():
            continue
        last = _LAST.search(libsbml.formulaToL3String(node.getChild(n - 2)))
        if not last:
            continue
        out.append((r, var, float(last.group(1)), float(node.getChild(n - 1).getValue()), tuple(_knots(node, libsbml))))
    return out


def basis(t_last: float, t_end: float) -> tuple[np.ndarray, float]:
    """(centres in log(1 + t), width) of the bumps between ``t_last`` and ``t_end``: two per ``LS_MIN``."""
    u0, u1 = np.log1p(t_last), np.log1p(max(t_end, t_last * (1 + 1e-6) + 1e-6))
    n = int(np.ceil((u1 - u0) / (LS_MIN / 2))) + 1
    centres = np.linspace(u0, u1, n)
    return centres, float((u1 - u0) / max(n - 1, 1) * WIDTH)


def _bumps(t, centres, width) -> np.ndarray:
    return np.exp(-((np.log1p(np.asarray(t, float))[:, None] - centres[None, :]) / width) ** 2)


@lru_cache(maxsize=8192)
def _gp(knots: tuple, t_last: float) -> tuple:
    """(kernel without noise, training x, log values, K⁻¹ y, Cholesky of K) of one drive's GP (fitted once per
    drive and kept)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    pts = [(t, v) for t, v in knots if t <= t_last + 1e-9]
    x = np.log1p(np.array([t for t, _ in pts], float))[:, None]
    y = np.log(np.maximum(np.array([v for _, v in pts], float), 1e-6))
    kernel = ConstantKernel(0.05, (1e-6, 10.0)) * Matern(1.0, (LS_MIN, 20.0), nu=2.5) + WhiteKernel(1e-4, (1e-9, 1e-1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=1, random_state=0).fit(x, y)
    K = gp.kernel_(x) + 1e-10 * np.eye(len(x))
    L = np.linalg.cholesky(K)
    return gp.kernel_.k1, x, y, np.linalg.solve(K, y), L


def _posterior(knots: tuple, t_last: float, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and a square root of the covariance of the smooth log drive at ``nodes`` (the GP without its noise)."""
    latent, x, _y, alpha, L = _gp(knots, t_last)
    xs = np.log1p(nodes)[:, None]
    Ks = latent(xs, x)
    mean = Ks @ alpha
    V = np.linalg.solve(L, Ks.T)
    cov = latent(xs) - V.T @ V
    w, U = np.linalg.eigh((cov + cov.T) / 2)
    return mean, U * np.sqrt(np.clip(w, 0, None))[None, :]


def continuation(sbml: str, t_end: float, n_draws: int = 0, seed: int = 0,
                 scheme: str = "per_drive") -> tuple[str, dict, dict]:
    """The model with GP continuations after the last data point, and ``n_draws`` draws of them.

    Returns ``(sbml, draws, report)``: the SBML (coefficients at the GP mean; it does not depend on the draws),
    ``draws`` = ``{parameter id: array of n_draws values}`` (empty for ``n_draws = 0``; drives whose draws hardly
    differ, ``MIN_SPREAD``, keep their mean and are left out) and ``report`` = ``{"drives", "varied", "coefficients",
    "t_last", "projection_error", "graph"}`` (the projection error: per draw, the largest difference between the drawn
    path and its bump form relative to the last value, median and 95th percentile; ``graph``: what each state and rule
    depends on, see ``vary``). The extended model is kept per model, end time and scheme, the draws per number and
    seed. ``scheme``: how the GPs' hyperparameters are fitted, see ``SCHEMES``.
    """
    ext = extend(sbml, t_end, scheme)
    key = (ext["key"], int(n_draws), int(seed))
    if key not in _DRAWS:
        _DRAWS[key] = _draw(ext, int(n_draws), int(seed))
        while len(_DRAWS) > 8:
            _DRAWS.pop(next(iter(_DRAWS)))
    draws, varied, err = _DRAWS[key]
    report = {**ext["report"], "varied": varied,
              "projection_error": (float(np.median(err)), float(np.percentile(err, 95))) if err.size else None}
    return ext["sbml"], draws, report


_EXT: dict = {}
_DRAWS: dict = {}


def extend(sbml: str, t_end: float, scheme: str = "per_drive") -> dict:
    """``_extend``, kept for the last few models, end times and schemes (rewriting a large SBML takes seconds)."""
    import hashlib

    if scheme not in SCHEMES:
        raise ValueError(f"GP scheme: one of {', '.join(SCHEMES)}")
    key = (hashlib.sha256(sbml.encode()).hexdigest(), float(t_end), scheme)
    if key not in _EXT:
        _EXT[key] = {**_extend(sbml, float(t_end), scheme), "key": key}
        while len(_EXT) > 4:
            _EXT.pop(next(iter(_EXT)))
    return _EXT[key]


def _extend(sbml: str, t_end: float, scheme: str = "per_drive") -> dict:
    """The SBML with GP continuations at the GP mean, and per drive what its draws need: ``{"sbml", "report",
    "drives": [(coefficient ids, posterior mean, covariance root, projection, bump values)]}``."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    tails = drive_tails(doc)
    hyper = fit_hyper(tails, scheme) if scheme != "per_drive" else None
    n_before, n_bumps = m.getNumParameters(), 0
    drives = []
    by_last: dict = {}
    for tail in tails:
        by_last.setdefault(tail[2], []).append(tail)
    for g, (t_last, group) in enumerate(sorted(by_last.items())):
        centres, width = basis(t_last, t_end)
        nodes = np.expm1(np.linspace(np.log1p(t_last), np.log1p(max(t_end, t_last + 1e-6)), N_NODES))
        B = _bumps(nodes, centres, width) - _bumps([t_last], centres, width)  # 0 at t_last
        P = np.linalg.pinv(B[1:])  # the first node is t_last itself (all zeros)
        b_last = _bumps([t_last], centres, width)[0]
        bump_ids = []
        for j, (c, bl) in enumerate(zip(centres, b_last)):
            pid = f"gpb_{g}_{j}"
            p = m.createParameter(); p.setId(pid); p.setConstant(False); p.setUnits("dimensionless")
            rule = m.createAssignmentRule(); rule.setVariable(pid)
            rule.setMath(_parse(f"exp(-((ln(1 dimensionless + time / 1 min) - {float(c)!r} dimensionless) / "
                                f"{width!r} dimensionless)^2) - {float(bl)!r} dimensionless", m))
            bump_ids.append(pid)
            n_bumps += 1
        for r, var, _t, v_last, knots in group:
            mean, root = _posterior(knots, t_last, nodes) if hyper is None else _posterior_of(hyper[var], nodes)
            coef_mean = P @ (mean[1:] - mean[0])
            ids = []
            for j, a in enumerate(coef_mean):
                pid = f"gpa_{var}_{j}"
                p = m.createParameter(); p.setId(pid); p.setConstant(True); p.setUnits("dimensionless")
                p.setValue(float(a))
                ids.append(pid)
            tid = f"gpt_{var}"
            p = m.createParameter(); p.setId(tid); p.setConstant(False); p.setUnits("dimensionless")
            rule = m.createAssignmentRule(); rule.setVariable(tid)
            rule.setMath(_parse(f"{v_last!r} dimensionless * exp({' + '.join(f'{a} * {b}' for a, b in zip(ids, bump_ids))})", m))
            node = r.getMath().deepCopy()
            node.replaceChild(node.getNumChildren() - 1, _parse(tid, m))
            r.setMath(node)
            drives.append((tuple(ids), mean, root, P, B[1:]))
    report = {"drives": len(tails), "coefficients": m.getNumParameters() - n_before - len(tails) - n_bumps,
              "t_last": sorted(by_last), "graph": dependencies(m), "scheme": scheme,
              "shared": {k: v for k, v in (_SHARED_REPORT.get(scheme) or {}).items()}}
    return {"sbml": libsbml.writeSBMLToString(doc), "report": report, "drives": drives}


def _draw(ext: dict, n_draws: int, seed: int) -> tuple[dict, int, np.ndarray]:
    """(draws {coefficient id: values}, drives varied, projection errors) of ``n_draws`` GP draws per drive."""
    rng = np.random.default_rng(seed)
    draws: dict = {}
    errors = []
    varied = 0
    if n_draws:
        for ids, mean, root, P, B in ext["drives"]:
            logs = mean[None, :] + rng.standard_normal((n_draws, root.shape[1])) @ root.T
            delta = logs[:, 1:] - logs[:, :1]
            if np.std(delta, axis=0).max() < MIN_SPREAD:
                continue  # its band is narrower than the line: it keeps the mean
            coef = delta @ P.T  # (draws, bumps)
            varied += 1
            for j, pid in enumerate(ids):
                draws[pid] = coef[:, j]
            errors.append(np.abs(np.exp(coef @ B.T) - np.exp(delta)).max(axis=1))
    return draws, varied, np.concatenate(errors) if errors else np.zeros(0)


def prepare_fits(sbml: str) -> int:
    """Fit the GP of every drive of a model, for every scheme (kept; the slow part of preparing the uncertain
    continuation). Returns the number of drives."""
    import libsbml

    tails = drive_tails(libsbml.readSBMLFromString(sbml))
    for scheme in SCHEMES:
        if scheme != "per_drive":
            fit_hyper(tails, scheme)
    for _r, _var, t_last, _v, knots in tails:
        _gp(knots, t_last)
    return len(tails)


# ---------------------------------------------------------------------------------------------------------------------
# batched exact GPs (the schemes other than "per_drive")

#: how the hyperparameters of the drives' GPs are fitted: "per_drive" (scikit-learn, every drive its own amplitude,
#: length scale and noise) and "mixed" (experimental: kinase drives per drive; the TF drives of one time grid share
#: one length scale and one noise level, fitted jointly by maximum marginal likelihood, with an amplitude each)
SCHEMES = {"per_drive": "GP settings per drive",
           "mixed": "kinase drives per drive; TF drives share length scale and noise (experimental)"}
_A2 = (1e-6, 10.0)  # amplitude² bounds, as in _gp
_SN = (1e-9, 1e-1)  # noise variance bounds, as in _gp
_JIT = 1e-10  # as scikit-learn's alpha
_S5 = np.sqrt(5.0)
_HYPER: dict = {}
_SHARED_REPORT: dict = {}


def _matern(R, ell):
    """Matérn-5/2 correlation and its derivative by log ℓ."""
    s = _S5 * R / ell
    e = np.exp(-s)
    return (1 + s + s * s / 3) * e, (s * s / 3) * (1 + s) * e


def _nll(log_a2, log_l, log_sn, R, Y):
    """Negative log marginal likelihood per drive (V,) and its gradients by the log hyperparameters, batched over
    the drives of one time grid."""
    n = Y.shape[1]
    a2, ell, sn = np.exp(log_a2), np.exp(log_l), np.exp(log_sn)
    M, dM = _matern(R[None], ell[:, None, None])
    eye = np.eye(n)[None]
    K = a2[:, None, None] * M + (sn[:, None, None] + _JIT) * eye
    L = np.linalg.cholesky(K)
    Kinv = np.linalg.inv(K)
    alpha = np.einsum("vij,vj->vi", Kinv, Y)
    nll = (0.5 * np.einsum("vi,vi->v", Y, alpha) + np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
           + 0.5 * n * np.log(2 * np.pi))
    W = np.einsum("vi,vj->vij", alpha, alpha) - Kinv
    return (nll, -0.5 * np.einsum("vij,vij->v", W, a2[:, None, None] * M),
            -0.5 * np.einsum("vij,vij->v", W, a2[:, None, None] * dM),
            -0.5 * np.einsum("vij,vij->v", W, sn[:, None, None] * eye))


def _start(X, Y):
    """Data-based start: amplitude² from the values' second moment (the prior mean is 0), length scale from the time
    spacing, a small noise."""
    a2 = np.clip(np.mean(Y ** 2, axis=1), *_A2)
    return a2, float(np.clip(2.0 * np.median(np.diff(X)), LS_MIN, 20.0)), np.clip(1e-2 * a2, *_SN)


def _fit_independent(X, Y):
    """Per drive (a², ℓ, σ²): one batched L-BFGS-B from two data-based starts (short and long ℓ), the better per drive."""
    from scipy.optimize import minimize

    V = len(Y)
    R = np.abs(X[:, None] - X[None, :])
    a2, ell0, sn = _start(X, Y)
    bounds = [np.log(_A2)] * V + [np.log((LS_MIN, 20.0))] * V + [np.log(_SN)] * V

    def f(p):
        nll, ga, gl, gs = _nll(p[:V], p[V:2 * V], p[2 * V:], R, Y)
        return nll.sum(), np.concatenate([ga, gl, gs])

    best, best_nll = None, None
    for ell in (ell0, 5.0):
        p = minimize(f, np.concatenate([np.log(a2), np.full(V, np.log(ell)), np.log(sn)]), jac=True,
                     method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000}).x
        nll = _nll(p[:V], p[V:2 * V], p[2 * V:], R, Y)[0]
        if best is None:
            best, best_nll = p.copy(), nll
        else:
            better = nll < best_nll
            for k in range(3):
                best[k * V:(k + 1) * V][better] = p[k * V:(k + 1) * V][better]
            best_nll = np.minimum(nll, best_nll)
    return np.exp(best[:V]), np.exp(best[V:2 * V]), np.exp(best[2 * V:])


def _fit_shared(X, Y):
    """One ℓ and σ² for all drives of the grid, a² per drive: joint maximum marginal likelihood (empirical Bayes)."""
    from scipy.optimize import minimize

    V = len(Y)
    R = np.abs(X[:, None] - X[None, :])
    a2, ell0, sn = _start(X, Y)
    bounds = [np.log(_A2)] * V + [np.log((LS_MIN, 20.0)), np.log(_SN)]

    def f(p):
        nll, ga, gl, gs = _nll(p[:V], np.full(V, p[V]), np.full(V, p[V + 1]), R, Y)
        return nll.sum(), np.concatenate([ga, [gl.sum()], [gs.sum()]])

    p = minimize(f, np.concatenate([np.log(a2), [np.log(ell0), np.log(np.median(sn))]]), jac=True,
                 method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000}).x
    return np.exp(p[:V]), np.full(V, np.exp(p[V])), np.full(V, np.exp(p[V + 1]))


def fit_hyper(tails, scheme: str) -> dict:
    """``{drive: (a², ℓ, σ², x, y)}`` of the drives of ``drive_tails`` under ``scheme`` (not "per_drive"): batched
    per data type (kinase / TF drives) and time grid, kept per their data."""
    groups: dict = {}
    for _r, var, t_last, _v, knots in tails:
        pts = [(t, v) for t, v in knots if t <= t_last + 1e-9]
        kind = "kinase" if var.startswith("K_") else "TF"
        groups.setdefault((kind, tuple(t for t, _ in pts)), []).append((var, [v for _, v in pts]))
    out: dict = {}
    for (kind, times), members in groups.items():
        X = np.log1p(np.array(times, float))
        Y = np.log(np.maximum(np.array([v for _, v in members], float), 1e-6))
        key = (scheme, kind, times, Y.tobytes())
        if key not in _HYPER:
            shared = scheme == "mixed" and kind == "TF"
            _HYPER[key] = _fit_shared(X, Y) if shared else _fit_independent(X, Y)
            while len(_HYPER) > 32:
                _HYPER.pop(next(iter(_HYPER)))
            if shared:
                _SHARED_REPORT.setdefault(scheme, {})[f"{kind} {len(times)} times"] = {
                    "length_scale": float(_HYPER[key][1][0]), "noise_variance": float(_HYPER[key][2][0])}
        a2, ell, sn = _HYPER[key]
        for k, (var, _vals) in enumerate(members):
            out[var] = (float(a2[k]), float(ell[k]), float(sn[k]), X, Y[k])
    return out


def _posterior_of(h, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and a square root of the covariance of the smooth log drive at ``nodes`` for hyperparameters ``h`` of
    ``fit_hyper`` (the GP without its noise, as ``_posterior``)."""
    a2, ell, sn, X, y = h
    R = np.abs(X[:, None] - X[None, :])
    K = a2 * _matern(R, ell)[0] + (sn + _JIT) * np.eye(len(X))
    L = np.linalg.cholesky(K)
    xs = np.log1p(nodes)
    Ks = a2 * _matern(np.abs(xs[:, None] - X[None, :]), ell)[0]
    mean = Ks @ np.linalg.solve(K, y)
    Vm = np.linalg.solve(L, Ks.T)
    cov = a2 * _matern(np.abs(xs[:, None] - xs[None, :]), ell)[0] - Vm.T @ Vm
    w, U = np.linalg.eigh((cov + cov.T) / 2)
    return mean, U * np.sqrt(np.clip(w, 0, None))[None, :]


def dependencies(model) -> dict:
    """``{id: ids its value depends on}`` of a libSBML model: a rule's variable on the identifiers of its formula, a
    species on those of the rates of the reactions that change it."""
    def names(ast, out):
        if ast.isName():
            out.add(ast.getName())
        for i in range(ast.getNumChildren()):
            names(ast.getChild(i), out)
        return out

    graph: dict = {}
    for r in model.getListOfRules():
        if r.isSetMath():
            graph.setdefault(r.getVariable(), set()).update(names(r.getMath(), set()))
    for rx in model.getListOfReactions():
        used = names(rx.getKineticLaw().getMath(), set()) if rx.isSetKineticLaw() and rx.getKineticLaw().isSetMath() else set()
        for sr in list(rx.getListOfReactants()) + list(rx.getListOfProducts()):
            graph.setdefault(sr.getSpecies(), set()).update(used)
    return graph


def vary(draws: dict, graph: dict, targets) -> dict:
    """The draws of the drives upstream of ``targets`` only: the others cannot change the targets, so they keep their
    mean (fewer varied values make a scan faster; the targets' results are the same)."""
    seen, todo = set(), list(targets)
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            todo.extend(graph.get(x, ()))
    return {pid: a for pid, a in draws.items() if pid[4:].rsplit("_", 1)[0] in seen}


def _parse(formula: str, m):
    import libsbml

    ast = libsbml.parseL3FormulaWithModel(formula, m)
    if ast is None:
        raise ValueError(f"cannot write the continuation ({libsbml.getLastParseL3Error()}): {formula[:120]}")
    return ast

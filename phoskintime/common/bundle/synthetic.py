"""A small synthetic network-model run folder, for bundle tests and phoskintime-vis's upstream fixtures.

The numbers are invented (smooth deterministic curves, no data, no model fit); the folder has the file layout of a
finished ``phoskintime.networkmodel.run.runner`` run so that `make_bundle` exercises every mapping. Bundles built from it carry the
warning ``synthetic``.

Entry points: ``write_synthetic_run`` and ``write_synthetic_fixtures``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GENES = ("G001", "G002")
SITES = {"G001": ("S_10", "Y_20"), "G002": ("T_5",)}
KINASES = ("K01", "K02")
TIMES = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0)
RNA_TIMES = (4.0, 8.0, 16.0, 30.0, 60.0)


def _curve(t, a, tau):
    """Smooth invented fold-change curve ``1 + a·(t/tau)·exp(1 − t/tau)`` (1 at t = 0, peak 1 + a at t = tau)."""
    t = np.asarray(t, dtype=float)
    return 1.0 + a * (t / tau) * np.exp(1.0 - t / tau)


#: The conditions of the multi-condition fixture (issue #82): a control, a stimulus, and the stimulus under an
#: inhibitor; invented, as everything here.
CONDITIONS = (
    {"id": "ctrl", "stimulus": "none", "description": "unstimulated control"},
    {"id": "egf", "stimulus": "EGF", "dose": 10.0, "description": "EGF 10 ng/ml"},
    {"id": "egf_inh", "stimulus": "EGF", "perturbation": "inhibit:K1@0.8", "dose": 10.0,
     "description": "EGF with K1 inhibited to 20 %"},
)


def write_synthetic_run(folder, git_commit: str | None = None, conditions=None) -> Path:
    """Write the synthetic run folder.

    Args:
        folder: Where to write (created; must not exist or be empty).
        git_commit: Commit recorded as the run's code (default: the HEAD of this checkout).
        conditions (Sequence[dict] | None): Write a multi-condition run (schema 1.2): one set of trajectories per
            condition (``condition`` column, the curves scaled per condition) and the conditions in metadata.json,
            as a run with a conditions table records them. ``CONDITIONS`` is the fixture's set.

    Returns:
        Path: the run folder.
    """
    from phoskintime.common.results import code_provenance, git_commit as head

    run = Path(folder)
    run.mkdir(parents=True, exist_ok=True)
    commit = git_commit or head() or "0" * 40
    rows = []
    for gi, g in enumerate(GENES):
        for lay, typ, times in (("rna", "RNA", RNA_TIMES), ("protein", "Protein", TIMES)):
            obs, pred = _curve(times, 0.6 + 0.2 * gi, 8.0), _curve(times, 0.55 + 0.2 * gi, 9.0)
            rows += [{"type": typ, "protein": g, "psite": np.nan, "time": t, "fc_obs": o, "fc_pred": p}
                     for t, o, p in zip(times, obs, pred)]
        for si, s in enumerate(SITES[g]):
            obs, pred = _curve(TIMES, 1.5 - 0.4 * si, 4.0 + si), _curve(TIMES, 1.4 - 0.4 * si, 4.5 + si)
            obs = obs.copy()
            obs[3] = np.nan  # one missing observation: value_obs null, never 0
            rows += [{"type": "Phosphorylation", "protein": g, "psite": s, "time": t, "fc_obs": o, "fc_pred": p}
                     for t, o, p in zip(TIMES, obs, pred)]
    traj = pd.DataFrame(rows)
    if conditions:
        parts = []
        for ci, cond in enumerate(conditions):
            part = traj.copy()
            scale = (0.25, 1.0, 0.55)[ci % 3]  # the control barely moves; the inhibitor halves the response
            for col in ("fc_obs", "fc_pred"):
                part[col] = 1.0 + scale * (part[col] - 1.0)
            part.insert(0, "condition", cond["id"])
            parts.append(part)
        traj = pd.concat(parts, ignore_index=True)
    traj.to_csv(run / "model_trajectories.csv", index=False)

    params = []
    for g in GENES:
        for pref, v in (("A_i", 0.02), ("B_i", 0.01), ("C_i", 0.15), ("D_i", 0.05), ("E_i", 0.3)):
            params.append((f"{pref}[{g}]", pref, v))
        for s in SITES[g]:
            params.append((f"Dp_i[{g}_{s}]", "Dp_i", 0.04))
    params += [(f"c_k[{k}]", "c_k", 0.1 + 0.05 * i) for i, k in enumerate(KINASES)] + [("tf_scale", "tf_scale", 1.0)]
    labels = ("estimate (two-sided)", "upper limit only", "not identifiable (flat)")
    pd.DataFrame([{"parameter": n, "group": grp, "value": v, "lower": 1e-4, "upper": 10.0, "status": "fitted",
                   "label": labels[i % 3], "identifiability": "profile", "is_estimate": i % 3 == 0,
                   "value_fit": v, "value_data_only": v * 1.05, "profile_lower": v / 3 if i % 3 == 0 else np.nan,
                   "profile_upper": v * 3 if i % 3 != 2 else np.nan, "fit_inside_interval": True}
                  for i, (n, grp, v) in enumerate(params)]).to_csv(run / "parameter_status.csv", index=False)
    # where each value comes from (schema 1.3: the table parameter_provenance): every parameter fitted
    pd.DataFrame([{"parameter": n, "group": grp, "provenance": "fitted"} for n, grp, _ in params]).to_csv(
        run / "parameter_provenance.csv", index=False)

    (run / "optimization").mkdir(exist_ok=True)
    pd.DataFrame([{"start_id": i, "seed": i, "convergence_status": "converged" if i != 2 else "near_converged",
                   "final_objective": 0.04 + 0.001 * i, "selected_best": i == 0, "accepted": True,
                   "kkt_residual": 1e-7} for i in range(3)]).to_csv(run / "optimization/multistart_summary.csv",
                                                                  index=False)
    wide = []
    for i in range(3):
        r = {"start_id": i, "seed": i, "success": True, "selected_best": i == 0}
        r.update({n: v * (1 + 0.01 * i) for n, _, v in params})
        wide.append(r)
    pd.DataFrame(wide).to_csv(run / "optimization/multistart_parameters.csv", index=False)
    pd.DataFrame({"scalar_objective": [0.04], "data_mode": ["mrna+protein+phospho"],
                  "active_layers": ["rna,protein,phospho"]}).to_csv(run / "scalar_objective.csv", index=False)

    (run / "profiles").mkdir(exist_ok=True)
    prof = []
    for j, (n, _, v) in enumerate(params[:3]):
        for k, x in enumerate(np.geomspace(v / 10, v * 10, 7)):
            prof.append({"parameter_name": n, "parameter_index": j, "grid_index": k, "side": "lower" if x < v else
                         "upper", "grid_value": np.log(x), "grid_value_physical": x,
                         "objective_value": 0.033 + 0.002 * np.log(x / v) ** 2,
                         "convergence_status": "converged" if k != 5 else "not_converged"})
    pd.DataFrame(prof).to_csv(run / "profiles/profile_likelihood_summary.csv", index=False)
    (run / "profiles/profile_reference.json").write_text(json.dumps({
        "f_ref": 0.033, "f_at_theta_hat": 0.0335, "threshold": 0.0014, "observation_model": "linear_fc_mse"}))

    (run / "diagnostics").mkdir(exist_ok=True)
    t = np.linspace(0.0, 60.0, 61)
    pd.DataFrame({"time": t, **{k: (0.1 + 0.05 * i) * _curve(t, 1.0 + i, 5.0 * (i + 1))
                                for i, k in enumerate(KINASES)}}).to_csv(run / "diagnostics/dense_kinase_drive.csv",
                                                                          index=False)
    pd.DataFrame([{"Site": f"{g}_{s}", "Kinase": KINASES[(i + j) % 2], "Weight": 1.0}
                  for i, g in enumerate(GENES) for j, s in enumerate(SITES[g])]).to_csv(run / "network_W_global.csv",
                                                                                         index=False)
    pd.DataFrame([{"Target": "G002", "Source_TF": "G001", "Weight": 0.8}]).to_csv(run / "network_tf_mat.csv",
                                                                                  index=False)

    pd.DataFrame({"Parameter": [n for n, _, _ in params[:4]], "mu": [0.1, -0.2, 0.05, 0.0],
                  "mu_star": [0.3, 0.2, 0.1, 0.0], "sigma": [0.05, 0.04, 0.02, 0.0],
                  "mu_star_conf": [0.01, 0.01, 0.01, 0.0]}).to_csv(run / "sensitivity_indices.csv", index=False)
    (run / "steady_state_summary").mkdir(exist_ok=True)
    pd.DataFrame([{"protein": g, "R_ss": 1.0 + i, "P_unphos_ss": 2.0, "P_phos_ss": 0.5, "P_total_ss": 2.5,
                   "phos_fraction": 0.2, "n_sites": len(SITES[g]), "time": 20160.0}
                  for i, g in enumerate(GENES)]).to_csv(run / "steady_state_summary/steady_state_protein_summary.csv",
                                                       index=False)
    (run / "config_resolved.yaml").write_text("# synthetic run (bundle fixture)\nnetworkmodel:\n  model: distributive\n")
    (run / "command.txt").write_text("synthetic fixture: phoskintime.common.bundle.synthetic.write_synthetic_run\n")
    (run / "console.log").write_text("synthetic run: no model was fitted\n")
    inp = run / "inputs"
    inp.mkdir(exist_ok=True)
    (inp / "synthetic_ms.csv").write_text("GeneID,Psite,0,1\nG001,,1.0,1.2\n")  # time columns named by the time (N37)
    import hashlib
    data = (inp / "synthetic_ms.csv").read_bytes()
    prov = code_provenance()
    meta = {"workflow": "networkmodel.runner", "timestamp": "2026-01-01T00:00:00Z", "package_version": None,
            "git_commit": commit,
            "code": {"git_commit": commit, "git_dirty": False, "code_fingerprint": prov.get("code_fingerprint")},
            "effective_settings": {"model": "distributive", "model_code": 0,
                                   "baseline_times": {"rna": 4.0, "protein": 0.0, "phospho": 0.0},
                                   "options": {"observable_reference": "baseline_time"}},
            "inputs": [{"path": "inputs/synthetic_ms.csv", "resolved_path": str((inp / "synthetic_ms.csv").resolve()),
                        "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}]}
    if conditions:
        meta["conditions"] = [dict(c) for c in conditions]
    (run / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return run


def write_synthetic_fixtures(out_dir) -> list[Path]:
    """``<out>/network.pkt`` and ``<out>/network.pkt.zip`` from a synthetic run, and
    ``<out>/network_multicondition.pkt`` from a synthetic run with ``CONDITIONS`` (phoskintime-vis upstream fixtures).

    The synthetic run folder is written to a temporary directory and removed afterwards.

    Args:
        out_dir (str | Path): Output folder (created); the two bundles must not exist yet.

    Returns:
        list[Path]: the three bundles.
    """
    import tempfile

    from phoskintime.common.bundle.build import make_bundle

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        run = write_synthetic_run(Path(tmp) / "network")
        multi = write_synthetic_run(Path(tmp) / "network_multicondition", conditions=CONDITIONS)
        return [make_bundle(run, out / "network.pkt", synthetic=True),
                make_bundle(run, out / "network.pkt.zip", zip=True, synthetic=True),
                make_bundle(multi, out / "network_multicondition.pkt", synthetic=True)]

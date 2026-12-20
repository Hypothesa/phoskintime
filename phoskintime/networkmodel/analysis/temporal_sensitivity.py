#!/usr/bin/env python
"""Temporal global sensitivity analysis of a fitted run: Sobol indices over time, computed in sbmlsim (R7, owner
decision PHASE_FINAL_ADD4).

The run's SBML model at θ̂ (``phoskintime.networkmodel.exchange.sbml.fitted_plan``) is simulated in sbmlsim with a Sobol design
(the Saltelli matrix of ``SALib.sample.sobol`` on sbmlsim-core's scrambled Sobol sequence, ``sbmlsim.simulation.
sampling.designs.sobol``) and the first-order and total indices with their bootstrap intervals are computed for every
protein's total amount at 0, 5, 15, 30, 60, 90 and 120 min (``sbmlsim.sensitivity.indices.sobol``). The initial state
is the run's, so the indices of the total amount are those of the protein fold change.

Varied parameters (KNOWN_ISSUES N8, final phase A5), each uniform in 0.5 to 1.5 times its fitted value: ``ck_<kinase>``
of every kinase and, for every TF of the model's TF edges that is a protein of the model, its ``A``, ``B``, ``C``
and ``D`` (transcription, mRNA degradation, translation, protein degradation), plus ``tf_scale`` when the model has TF
edges. ``E`` (dephosphorylation) is not varied as a TF efficacy.

Parity with the former implementation (SALib's Saltelli sample and estimator on PhosKinTime's own simulation, which
varied ``ck`` and the TFs' ``E``): on the synthetic networks of models 0, 1, 2 and 4, with the former parameter set and
the same base sample (128), the total-order indices agree within 0.011 (stated tolerance 0.02; their bootstrap 95 %
intervals are 0.16-0.18 wide) and the most influential parameter is the same at every time point
(``tests/test_temporal_sensitivity.py``).

Outputs in ``--out`` (default ``<results-dir>/analysis/temporal/``; a finished run is not changed): ``gsa_<protein>.csv`` (time, parameter, S1, S1_conf, ST,
ST_conf), one HTML heatmap ``gsa_<protein>.html`` of the total-order indices (top 20 parameters) per protein, the
SBML model and the design's record (``design.json``). A protein with a failed simulation among its samples is not
analysed (logged), as is one whose total amount is constant.

Usage: ``pixi run phoskintime analyze temporal --results-dir <run> [--out <folder>] [--samples 128] [--seed 0]``

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25298577)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/sensitivity/)
    - Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6); [Saltelli et al. 2010](https://doi.org/10.1016/j.cpc.2009.09.018)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/sensitivity/)

License: BSD-3-Clause
Author: Abhinav Mishra
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.config.logconf import setup_logger

logger = setup_logger()

TIME_GRID = (0.0, 5.0, 15.0, 30.0, 60.0, 90.0, 120.0)
RELATIVE = 0.5


def varied_parameters(problem, sbml_path) -> list[str]:
    """The SBML ids of the varied parameters (see the module docstring), in a fixed order.

    Args:
        problem: The run's rebuilt problem (``phoskintime.networkmodel.fit.problem.load_problem``).
        sbml_path: The run's SBML model.

    Returns:
        list[str]: ``ck_<kinase>`` ..., then ``A_/B_/C_/D_<tf>`` per TF, then ``tf_scale``.
    """
    from phoskintime.networkmodel.exchange.experiments import parameter_values

    vals = parameter_values(sbml_path)
    idx = problem.net.idx
    names = [f"ck_{k}" for k in map(str, idx.kinases) if f"ck_{k}" in vals]
    df_tf = getattr(problem.net, "df_tf_model", None)
    tfs = [] if df_tf is None or not len(df_tf) else sorted(set(map(str, df_tf["tf"])) & set(map(str, idx.proteins)))
    for tf in tfs:
        names += [f"{g}_{tf}" for g in ("A", "B", "C", "D") if f"{g}_{tf}" in vals]
    if tfs and "tf_scale" in vals:
        names.append("tf_scale")
    return names


def protein_forms(sbml_path, protein: str) -> list[str]:
    """The species of a protein's total amount (unmodified and modified forms: ``P_``, ``X_``, ``M_``)."""
    from phoskintime.networkmodel.exchange.experiments import species_ids

    return [s for s in species_ids(sbml_path) if s.split("_", 2)[0] in ("P", "X", "M")
            and s.split("_", 2)[1] == protein]


def run_gsa(sbml_path, parameters, proteins, *, n_samples: int = 128, seed: int = 0, times=TIME_GRID):
    """Sobol indices of every protein's total amount over time, in one sbmlsim scan.

    Args:
        sbml_path: The SBML model.
        parameters (list[str]): Varied parameter ids.
        proteins (list[str]): Proteins (gene symbols).
        n_samples (int): Base sample of the Sobol design (a power of two).
        seed (int): Seed of the design.
        times: Output times.

    Returns:
        tuple[dict[str, pandas.DataFrame], dict, dict[str, int]]: Per protein a long table (time, parameter, S1,
        S1_conf, ST, ST_conf), the record of the design, and per protein the number of failed samples.

    See Also:
        - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25298577)):
          [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/sensitivity/)
        - Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6); [Saltelli et al. 2010](https://doi.org/10.1016/j.cpc.2009.09.018)):
          [docs](https://matthiaskoenig.github.io/sbmlsim/sensitivity/)
    """
    from sbmlsim.sensitivity import indices
    from sbmlsim.simulation import Scan
    from sbmlsim.simulation.observables import Formula
    from sbmlsim.simulation.sampling import designs
    from sbmlsim.simulation.sampling.distributions import Uniform
    from sbmlsim.simulator import Simulator

    from phoskintime.networkmodel.exchange.experiments import TOLERANCES, timecourse

    sbml_path = Path(sbml_path)
    sim = timecourse(times)
    dim = designs.sobol({p: Uniform(relative=RELATIVE) for p in parameters}, int(n_samples), seed=int(seed),
                        model=sbml_path, simulation=sim)
    obs, ids = [], {}
    for p in proteins:
        forms = protein_forms(sbml_path, p)
        if forms:
            ids[p] = f"tot_{len(ids)}"
            obs.append(Formula(id=ids[p], formula=" + ".join(forms)))
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    result = simulator.run(sbml_path, Scan(simulation=sim, dimensions=(dim,)), obs, on_error="flag")
    si = indices.sobol(result)
    out, failed = {}, {}
    for p, oid in ids.items():
        values = np.asarray(result.ds[oid].values, dtype=float)
        bad = ~np.isfinite(values)
        failed[p] = int(bad.reshape(bad.shape[0], -1).any(axis=1).sum()) if values.ndim > 1 else int(bad.sum())
        frames = {name: si.to_dataframe(f"{oid}.{name}") for name in ("S1", "S1_conf", "ST", "ST_conf")}
        rows = []
        for param in frames["ST"].index:
            for t in frames["ST"].columns:
                rows.append({"time": float(t), "parameter": str(param),
                             **{name: float(frames[name].loc[param, t]) for name in frames}})
        out[p] = pd.DataFrame(rows)
    design = dim.design.to_dict() if dim.design is not None else {}
    return out, design, failed


def plot_temporal_heatmap(table: pd.DataFrame, target_protein, output_dir):
    """Write a heatmap of the total-order indices (negative shown as 0; the 20 parameters with the largest maximum).

    Args:
        table (pandas.DataFrame): The protein's table from ``run_gsa``.
        target_protein (str): Protein name (title and file name).
        output_dir (Path): Output folder.

    Returns:
        Path: The written ``gsa_<protein>.html``.
    """
    import plotly.express as px

    df = table.assign(ST=table["ST"].clip(lower=0)).rename(columns={"time": "Time (min)", "parameter": "Parameter"})
    top = df.groupby("Parameter")["ST"].max().nlargest(20).index
    pivot = df[df["Parameter"].isin(top)].pivot(index="Parameter", columns="Time (min)", values="ST")
    fig = px.imshow(pivot, color_continuous_scale="Viridis", aspect="auto",
                    title=f"Temporal Sensitivity (ST) Drivers for {target_protein}",
                    labels=dict(x="Time (min)", y="Parameter", color="Total Sensitivity"))
    filename = Path(output_dir) / f"gsa_{target_protein}.html"
    fig.write_html(str(filename))
    return filename


def main(argv=None):
    """Command-line entry point (``--results-dir``, ``--out``, ``--samples``, ``--seed``): every protein of the run. The
    tables, heatmaps and ``record.json`` go to ``--out`` (default ``<run>/analysis/temporal/``; any other folder must
    lie outside every run folder, D2 P6: the run is not changed).

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Returns:
        int: 0, or 1 if the run cannot be rebuilt.
    """
    parser = argparse.ArgumentParser(description="Temporal global sensitivity analysis (Sobol, sbmlsim) of a run.")
    parser.add_argument("--results-dir", required=True, help="The fitted run folder.")
    parser.add_argument("--samples", type=int, default=128, help="Base sample of the Sobol design (a power of two).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the design.")
    parser.add_argument("--out", default=None, help="output folder (default: <run>/analysis/temporal)")
    args = parser.parse_args(argv)
    if args.samples < 1 or args.samples & (args.samples - 1):
        parser.error("--samples must be a power of two")

    from phoskintime.common.posthoc import PostHoc

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        logger.error(f"Results directory does not exist: {results_dir}")
        return 1
    try:
        ph = PostHoc("temporal", runs=[results_dir], out=args.out,
                     settings={"samples": args.samples, "seed": args.seed})
    except ValueError as exc:
        parser.error(str(exc))
    with ph:
        return _run_all(results_dir, ph.dir, args.samples, args.seed, ph)


def _run_all(results_dir: Path, gsa_dir: Path, samples: int, seed: int, ph) -> int:
    """The analysis of every protein of the run in ``results_dir``, written to ``gsa_dir`` (see ``main``)."""

    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.exchange.sbml import fitted_plan

    try:
        plan, start, _fitted, problem = fitted_plan(results_dir)
    except Exception as e:  # noqa: BLE001 - logged for the user and recorded
        logger.error(f"Failed to rebuild the run: {e}")
        ph.error = f"failed to rebuild the run: {e!r}"
        return 1
    xml = gsa_dir / "model.xml"
    sm.write_sbml(plan, start, xml)
    params = varied_parameters(problem, xml)
    proteins = list(map(str, problem.net.idx.proteins))
    logger.info(f"[GSA] {len(params)} parameters, {len(proteins)} proteins, Sobol base sample {samples}: "
                f"{samples * (len(params) + 2)} simulations; output {gsa_dir}")
    tables, design, failed = run_gsa(xml, params, proteins, n_samples=samples, seed=seed)
    (gsa_dir / "design.json").write_text(json.dumps(design, indent=1, default=str), encoding="utf-8")
    for p in proteins:
        if p not in tables:
            logger.warning(f"[GSA] {p}: no protein species in the model; skipped")
            continue
        if failed.get(p):
            logger.error(f"[GSA] {p}: {failed[p]} failed simulations among the samples; not analysed")
            ph.result.setdefault("failed_proteins", {})[p] = int(failed[p])
            continue
        table = tables[p]
        if not np.isfinite(table.loc[table["time"] > 0, "ST"]).any():
            logger.warning(f"[GSA] {p}: the total amount does not vary; not analysed")
            continue
        table.to_csv(gsa_dir / f"gsa_{p}.csv", index=False)
        saved = plot_temporal_heatmap(table, p, gsa_dir)
        logger.info(f"[GSA] {p}: {saved.name}")
    logger.info("Global sensitivity analysis complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

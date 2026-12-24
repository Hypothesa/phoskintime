#!/usr/bin/env python
"""
Mechanistic Discovery Script

This script analyzes a fitted networkmodel run to extract 4 biological insights:
1. Refractory Period (Flash vs Stable signaling).
2. Kinetic Lag (Time delay between protein signal and RNA response).
3. Transcriptional Saturation (Digital switching behavior).
4. Feedback Gain (Revolving door loops).

The fitted System is rebuilt by the code the fit used (phoskintime.networkmodel.fit.posterior_objective.load_run_system: the run's
inputs, weights, scaling, tf_orphan_policy, weight smoothing and fitted parameters; final phase A5, KNOWN_ISSUES N31);
the script no longer builds its own proxy network.

Rates as the right-hand side uses them (KNOWN_ISSUES N8): B_i = mRNA degradation, C_i = translation, D_i = protein
degradation, E_i = dephosphorylation of the protein's sites (back to the unphosphorylated form), Dp_i = per-site loss
of the phosphorylated form. Insight 1 therefore uses E_i + mean Dp_i + D_i as the reset rate of the phospho signal and
D_i as the protein's turnover (before v0.7.0 it read B_i, the mRNA degradation rate, as protein stability). Insights 3
and 4 take the transcriptional strength from the model's TF terms (DECISIONS_S6 3f): the gain of TF-driven synthesis
over basal synthesis A_i, and the row-normalised TF matrix weight. Insight 2 reports the signed lag (it was clipped at
0 before v0.7.0; a negative lag means the protein signal leads the mRNA).

Entry points: ``main`` (command line) and ``run_mechanistic_discovery``; the report is written to
``<run folder>/Mechanistic_Discovery_Report.xlsx``.

Usage: ``pixi run phoskintime analyze insights --output-dir <run folder>``

See Also:
    - [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)):
      [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html)

License: BSD-3-Clause
Author: Abhinav Mishra
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate

from phoskintime.networkmodel.model.network import Index, System
from phoskintime.networkmodel.sim.trajectory import simulate_and_measure
from phoskintime.config.logconf import setup_logger

logger = setup_logger()


# --- 1. THE DISCOVERY ENGINE ---

def _transcription_gain(ode_sys, idx, time_grid):
    """Per protein: max over ``time_grid`` of synth_i(t) / A_i along the simulated trajectory (the right-hand side's
    effective synthesis over its basal rate; KNOWN_ISSUES N8).

    Args:
        ode_sys: Fitted system.
        idx: Model index (not used by the computation).
        time_grid: Times at which the trajectory is simulated and the synthesis rate evaluated.

    Returns:
        np.ndarray: One gain per protein.
    """
    from phoskintime.networkmodel.run import config as _run_config

    _rc = _run_config.of(ode_sys)  # the System's own config (issue #115)
    ODE_ABS_TOL, ODE_MAX_STEPS, ODE_REL_TOL = _rc.ODE_ABS_TOL, _rc.ODE_MAX_STEPS, _rc.ODE_REL_TOL
    from phoskintime.networkmodel.exchange.sbml import sid
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    sm = model_of(ode_sys)
    rr = sm.rr
    t = np.asarray(time_grid, dtype=float)
    sm.start(ode_sys, float(t[0]), ode_sys.y0())
    rr.integrator.relative_tolerance = float(ODE_REL_TOL)
    rr.integrator.absolute_tolerance = float(ODE_ABS_TOL)
    rr.integrator.maximum_num_steps = int(ODE_MAX_STEPS)
    rr.timeCourseSelections = ["time"] + [sid("synth", g) for g in ode_sys.idx.proteins]
    synth = np.asarray(rr.simulate(times=[float(x) for x in t]), dtype=float)[:, 1:]
    return synth.max(axis=0) / np.maximum(np.asarray(ode_sys.A_i, dtype=float), 1e-300)


def _tf_weight(ode_sys, target_i, tf_i):
    """TF matrix weight of tf -> target divided by the target's TF row sum (tf_deg), as the right-hand side uses it.

    Args:
        ode_sys: Fitted system (needs ``tf_mat`` and ``tf_deg``).
        target_i (int): Target protein index.
        tf_i (int): TF protein index.

    Returns:
        float: The normalised weight (the row sum is floored at 1e-12).
    """
    w = float(ode_sys.tf_mat[target_i, tf_i])
    return w / max(float(ode_sys.tf_deg[target_i]), 1e-12)


def run_mechanistic_discovery(ode_sys: System, idx: Index, df_tf: pd.DataFrame, results_dir: str):
    """
    Analyzes the optimized system to extract 4 biological insights.

    1. Refractory Period (Flash vs Stable signaling).
    2. Kinetic Lag (Time delay between protein signal and RNA response).
    3. Transcriptional Saturation (Digital switching behavior).
    4. Feedback Gain (Revolving door loops).

    Args:
        ode_sys (System): The fully constructed and parameterized ODE system.
        idx (Index): The network topology index.
        df_tf (pd.DataFrame): The cleaned TF network dataframe.
        results_dir (str): Directory to save the output Excel report.
    """
    logger.info("🎬 Starting Mechanistic Discovery...")

    # A. PRE-SIMULATION: Required for Kinetic Lag and Saturation
    # We use a high-resolution time grid for lag detection (0 to 120 min)
    time_grid = np.linspace(0, 120, 61)
    # Simulate the system using the high-res grid
    dfp, dfr, _ = simulate_and_measure(ode_sys, idx, time_grid, time_grid, [])

    # ---------------------------------------------------------
    # INSIGHT 1: Signaling Refractory Period (Flash vs Stable)
    # ---------------------------------------------------------
    # Identifies proteins that signal briefly ("flash") vs those that sustain signal.
    refractory_data = []
    for i, prot in enumerate(idx.proteins):
        site_start = idx.offset_s[i]
        n_sites = idx.n_sites[i]
        if n_sites == 0:
            continue  # no phospho signal to reset

        # A phosphorylated site state is lost at E_i (dephosphorylation) + Dp_i (its own loss) + D_i (degradation)
        mean_dp = float(np.mean(ode_sys.Dp_i[site_start: site_start + n_sites]))
        reset = float(ode_sys.E_i[i]) + mean_dp + float(ode_sys.D_i[i])
        turnover = float(ode_sys.D_i[i])  # protein degradation

        # Flash Index: how fast the phospho signal resets relative to how fast the protein turns over
        refractory_data.append({
            'Protein': prot,
            'Signal_Reset': reset,
            'Protein_Degradation_D_i': turnover,
            'Flash_Index': reset / (turnover + 1e-9)
        })
    df_refractory = pd.DataFrame(refractory_data).sort_values('Flash_Index', ascending=False)

    # ---------------------------------------------------------
    # INSIGHT 2: Kinetic Lag (Translational Bottleneck)
    # ---------------------------------------------------------
    # Calculates the time delay between peak protein activation and peak RNA response.
    lag_data = []
    for p in idx.proteins:
        sub_r = dfr[dfr['protein'] == p].sort_values('time')
        sub_p = dfp[dfp['protein'] == p].sort_values('time')

        # Only analyze responders (max fold change > 1.1) to avoid noise
        if sub_r['pred_fc'].max() > 1.1:
            rna_sig = sub_r['pred_fc'].values - 1
            prot_sig = sub_p['pred_fc'].values - 1

            # Cross-correlation to find the time shift (lag)
            correlation = correlate(prot_sig, rna_sig)
            lags = np.arange(-len(time_grid) + 1, len(time_grid))
            lag_idx = np.argmax(correlation)
            lag_min = lags[lag_idx] * (time_grid[1] - time_grid[0])

            lag_data.append({
                'Protein': p,
                'Lag_Minutes': lag_min,  # signed: > 0 the protein lags the mRNA, < 0 it leads it
                'RNA_Peak': sub_r['pred_fc'].max(),
                'Prot_Peak': sub_p['pred_fc'].max()
            })
    df_lag = pd.DataFrame(lag_data).sort_values('Lag_Minutes', ascending=False)

    # ---------------------------------------------------------
    # INSIGHT 3: Transcriptional Saturation (Digital Switches)
    # ---------------------------------------------------------
    # Identifies genes whose TF-driven synthesis gain is high but whose mRNA output is capped, indicating a switch-like
    # or saturated response. Transcription gain = max over the grid of synth_i(t) / A_i: the effective synthesis rate
    # of the right-hand side (TF input through tf_scale) over the basal rate A_i (1 = no TF effect; N8).
    gain = _transcription_gain(ode_sys, idx, time_grid)
    sat_data = []
    for i, prot in enumerate(idx.proteins):
        max_rna = dfr[dfr['protein'] == prot]['pred_fc'].max()

        # Saturation Index
        sat_index = gain[i] / (max_rna + 1e-9)
        sat_data.append({
            'Protein': prot,
            'Transcription_Gain': gain[i],
            'Max_mRNA_FC': max_rna,
            'Saturation_Index': sat_index
        })
    df_saturation = pd.DataFrame(sat_data).sort_values('Saturation_Index', ascending=False)

    # ---------------------------------------------------------
    # INSIGHT 4: Feedback Gain (The Revolving Door)
    # ---------------------------------------------------------
    # Identifies loops where a TF regulates a Kinase, which in turn phosphorylates that TF.
    loop_data = []
    W_csc = ode_sys.W_global.tocsc()

    # Iterate through TF network interactions
    for _, row in df_tf.iterrows():
        tf, target = row['tf'], row['target']

        # Check if the Target Gene is actually a Kinase in our model
        if target in idx.kinases:
            # Alpha: strength of TF -> kinase transcription = the TF matrix weight of the edge, normalised by the
            # target's TF row sum, as the right-hand side uses it (N8)
            if target in idx.p2i and tf in idx.p2i:
                alpha = _tf_weight(ode_sys, idx.p2i[target], idx.p2i[tf])
            else:
                continue

            # Beta: Strength of Kinase -> TF phosphorylation (Signaling feedback)
            # Check if Kinase exists in kinase index and TF exists in protein index
            if target in idx.k2i and tf in idx.p2i:
                k_idx = idx.k2i[target]
                tf_idx = idx.p2i[tf]
                s_start = idx.offset_s[tf_idx]
                s_end = s_start + idx.n_sites[tf_idx]

                # Sum of weights from this Kinase to all sites on the TF
                # W_global is (Sites x Kinases)
                beta = np.sum(W_csc[s_start:s_end, k_idx].toarray())

                if beta > 0:
                    loop_data.append({
                        'TF': tf,
                        'Kinase': target,
                        'Loop_Gain': alpha * beta,
                        'TF_Weight': alpha,
                        'Signaling_Beta': beta
                    })

    if loop_data:
        df_loops = pd.DataFrame(loop_data).sort_values('Loop_Gain', ascending=False)
    else:
        df_loops = pd.DataFrame(columns=['TF', 'Kinase', 'Loop_Gain', 'TF_Weight', 'Signaling_Beta'])
        logger.info("ℹ️ No feedback loops (TF -> Kinase -> TF) detected in the current network.")

    # --- SAVE REPORT ---
    out_path = Path(results_dir) / "Mechanistic_Discovery_Report.xlsx"
    with pd.ExcelWriter(out_path) as writer:
        df_refractory.to_excel(writer, sheet_name="1_Refractory_Period")
        df_lag.to_excel(writer, sheet_name="2_Kinetic_Lag")
        df_saturation.to_excel(writer, sheet_name="3_Saturation")
        df_loops.to_excel(writer, sheet_name="4_Feedback_Gain")

    logger.info(f"✅ Report saved to {out_path}")


# --- 2. THE MAIN LOADER: the run's own fitted System ---

def main(argv=None):
    """Command-line entry point (``--output-dir``, ``--out``, ``--cores``): rebuild the run's system and write the
    report ``Mechanistic_Discovery_Report.xlsx`` and ``record.json`` to ``--out`` (default
    ``<run>/analysis/insights/``; any other folder must lie outside every run folder, D2 P6: the run is not changed).

    Args:
        argv (list[str] | None): Arguments; ``None`` uses ``sys.argv``.

    Raises:
        SystemExit: With code 1 if ``fitted_params_picked.json`` is missing.
    """
    parser = argparse.ArgumentParser(description="Run Mechanistic Discovery on a fitted networkmodel run.")
    parser.add_argument("--output-dir", required=True, help="the run's result folder (metadata.json, "
                                                            "fitted_params_picked.json)")
    parser.add_argument("--out", default=None, help="output folder (default: <run>/analysis/insights)")
    parser.add_argument("--cores", type=int, default=1)
    args = parser.parse_args(argv)

    from phoskintime.common.posthoc import PostHoc

    run_dir = Path(args.output_dir)
    if not (run_dir / "fitted_params_picked.json").exists():
        logger.error(f"Fitted parameters not found in: {run_dir}")
        sys.exit(1)
    try:
        ph = PostHoc("insights", runs=[run_dir], out=args.out, settings={"cores": args.cores},
                     inputs=[run_dir / "fitted_params_picked.json"])
    except ValueError as exc:
        parser.error(str(exc))
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.fit.posterior_objective import load_run_system

    with ph:
        P.set_mode_from_run(run_dir)
        net = load_run_system(run_dir, cores=args.cores)
        logger.info("✅ System of the run rebuilt (tf_orphan_policy %s) with its fitted parameters.",
                    net.tf_info["policy"])
        df_tf = net.df_tf_model if net.df_tf_model is not None else pd.DataFrame(columns=["tf", "target"])
        run_mechanistic_discovery(net.sys, net.idx, df_tf, str(ph.dir))


if __name__ == "__main__":
    main()

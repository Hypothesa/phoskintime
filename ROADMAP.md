# Roadmap

Guiding principle (owner, DECISIONS_IO 0): PhosKinTime is meant to be agnostic to data, disease and condition. Its
core is the models, the solver and the optimiser. Every study-specific fact (files, identifiers, time points, value
kind, reference, conditions) enters through the inputs, never as a constant in the code.

Two kinds of reference (DECISIONS_N38 2): **code parity** (B1–B7 bit-identical to NVD on the inputs NVD used; checks
that a code change does not change results) and the **scientific reference** (B1–B7 on corrected inputs with their
sha256s recorded; every label in a release report uses it).

## Status by phase

| phase | content | status |
|---|---|---|
| MX | method engineering and prior architecture: PRIOR-A/B, T1.1–T1.3, pooling, N31/N32 options | in v0.7.0a1 |
| Final phase (v0.7.0) | ingestion cleanup with the options registry (missing_alpha_policy, tf_sign_source from CollecTRI, ck_prior_centre, KinOpt per-start ensemble, provenance of the code that ran); scipy-slsqp with the KinOpt/TFOpt acceptance record and process-parallel multistart; LK-1 likelihood (log fold-change residuals, per-modality σ and δ, exact χ² thresholds, profile continuation, n_eff from the residual autocorrelation, control reference, fitted λ, signed smoothing); LK-2 Bayesian posterior (NUTS, half-normal τ, hierarchical pooling, contraction); VAL (PEtab export of every model family, AMICI/pyPESTO comparison); T1.6 experiment design, milestone profiles, summary table; script fixes (N8, N31) | implemented as options, defaults unchanged until the v0.7.0 contract-freeze decision |
| protwise | the per-protein ODE workflow | removed in v0.7.0 (owner decision 2026-11-30) |
| v0.7.0 freeze | every named default change with its evidence, for the owner's approval | proposal after the pre-release verification |

Entry checks of the phases implemented in v0.7.0 (run in the pre-release verification):
- LK-1: on synthetic data with known σ, σ is recovered and profile intervals have ≈ 95 % coverage; the profile fix
  finds a valley the old walk misses; GP-smoothed data measure the coverage loss
  (`tools/lk1_entry_checks.py`).
- LK-2: simulation-based calibration and clean diagnostics (R-hat, ESS, divergences) on a small model; agreement with
  LK-1 profiles (`tools/lk2_sbc.py`).
- VAL: AMICI forward trajectories match PhosKinTime within solver tolerance before any fitting; then the same
  optimum; then matching profiles (`phoskintime export petab`, `validation/petab/compare_amici.py`).

## Future goals

Not implemented in v0.7.0. Each has a GitHub issue labelled `future` that carries its specification from the phase
decisions (archived with the phase records). Two of them landed in v0.7.1 and are marked below.

| goal | issue |
|---|---|
| **Done in v0.7.1.** The S7 input refactor: one loader, a dataset manifest, a validation report per run, DATA_SCHEMA.md v1 with fixtures, readers for the KinOpt/TFOpt run bundles | [#79](https://github.com/bibymaths/phoskintime/issues/79) |
| NV2 as a separate scientific reference via the dataset manifest | [#80](https://github.com/bibymaths/phoskintime/issues/80) |
| NATIVE backends (Rust/C++): Stages B–G with the go/no-go gate (≥ 2× at matched accuracy) | [#81](https://github.com/bibymaths/phoskintime/issues/81) |
| **Done in v0.7.1**; the PEtab alignment (conditions table, per-condition drives and perturbations, `simulationConditionId`) and multi-condition design files in the no-hardcoding run, phase 5; the runner's fit engines still refuse several conditions: MULTI-CONDITION fits — per-condition data, drives, initial states and declared perturbations, summed into one objective. All kinetic parameters are shared and nothing is fitted per condition (owner's decision of 2026-12-02), so the original "shared and condition-specific parameters" is not what shipped. See [Metrics](https://bibymaths.github.io/phoskintime/Documentation/metrics.html#several-conditions-phoskintimenetworkmodeldataconditionspy-82). | [#82](https://github.com/bibymaths/phoskintime/issues/82) |
| Later: Tier 2 items T2.1–T2.6 (log-log drive, drive uncertainty, delays, Hill TF regulation, QSS reduction, solver engineering) | [#83](https://github.com/bibymaths/phoskintime/issues/83) |
| Later: new data per the T1.6 experiment-design report | [#84](https://github.com/bibymaths/phoskintime/issues/84) |
| Later: everything else marked "later" (SQUAREM, Hessian-free Laplace variances, A/B reparameterisation, ensembles across files, β-based drives, per-start checkpointing, X9, V15) | [#85](https://github.com/bibymaths/phoskintime/issues/85) |

Order (owner, ROADMAP): NATIVE and MULTI-CONDITION may run in parallel after VAL; the S7 input
refactor precedes NV2 and MULTI-CONDITION.

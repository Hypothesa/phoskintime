# Sensitivity Analysis

The network model's sensitivity analysis (`phoskintime/networkmodel/uncertainty/sensitivity.py`) uses Morris elementary effects (SALib) to
rank the influence of the global model's parameters on the simulated trajectories. (The per-protein protwise
sensitivity analysis was removed with protwise in v0.7.0.)

Two further analyses run in sbmlsim on the run's SBML model ([Standards and tools](../standards.md)): the temporal
Sobol indices of every protein (`phoskintime analyze temporal`) and the global sensitivity of the standards archive
(`phoskintime export standards`).

---

## `phoskintime/networkmodel/uncertainty/sensitivity.py` — Global Sensitivity

### Overview

This module performs trajectory-based perturbation sensitivity analysis for the global coupled ODE model.

- **Elementary Effects (Morris method):** Perturbs each parameter independently across a grid of levels.
- **Parallel simulation:** Each perturbed trajectory is simulated using the full coupled ODE system.
- **Output:**
  - CSV file with per-parameter sensitivity indices (μ\* and σ)
  - Perturbation cloud visualizations showing parameter influence on the full trajectory

The sensitivity metric (how the trajectory is collapsed to a scalar) is controlled by
`sensitivity_metric` in `config.toml` (`total_signal`, `mean`, `variance`, `l2_norm`).

### Per observable (opt-in): `sensitivity_indices_by_observable.csv`

`sensitivity_analysis` collapses a whole simulation to one number before SALib analyses it, so
`sensitivity_indices.csv` has one row per parameter — the run bundle's contract artifact, which nothing changes.
With `sensitivity_by_observable = true` a **second** Morris analysis runs in sbmlsim on the model at θ̂
(`phoskintime.networkmodel.sim.sensitivity.by_observable`) and writes `sensitivity_indices_by_observable.csv`
beside it: a row per parameter **and** observable with `mu`, `mu_star`, `sigma` and `mu_star_conf`, the
observables being the time-weighted mean of every state over the run's observation window, the varied parameters
the kinase scales `ck_*` and `tf_scale` within `sensitivity_perturbation` of their fitted value.

The two tables cannot be one: an elementary effect is linear in the observable, so `mu` adds under a weighted sum
of observables, but `mu_star` only obeys a triangle inequality (an average over observables is an upper bound, not
an index) and `sigma` would need the covariance across observables. It is a second set of simulations
(`sensitivity_trajectories * (parameters + 1)`), hence off by default. The figures of this path are
`sbmlsim_core.chart` chart objects (`morris_charts`, saved as the figure contract's JSON by `save_charts`), not
the PNGs of the run.

### Configuration (in `config.toml`)

```toml
[networkmodel]
sensitivity_analysis      = true
sensitivity_perturbation  = 0.05
sensitivity_trajectories  = 100
sensitivity_levels        = 40
sensitivity_top_curves    = 20
sensitivity_metric        = "total_signal"
```

### Invocation

Runs automatically after optimization if `sensitivity_analysis = true` in `config.toml`:

```bash
pixi run phoskintime run --conf configs/config.toml
```

Or triggered from `phoskintime/networkmodel/run/runner.py` directly.

# Metrics and Distance Measures

This page documents the metrics used in PhosKinTime to evaluate model fit quality.

---

## Fréchet Distance (`phoskintime/common/frechet/distance.py`)

### What it is

The **discrete Fréchet distance** is a measure of similarity between two ordered sequences of
points (curves). Informally, it is the minimum "leash length" required for a person walking along
one curve and a dog walking along the other — both moving forward only, never backward — to stay
connected.

For two curves $P = (p_0, p_1, \dots, p_n)$ and $Q = (q_0, q_1, \dots, q_m)$, the discrete
Fréchet distance is:

$$
d_F(P, Q) = \min_{\alpha, \beta} \max_{i} \, d(p_{\alpha(i)}, q_{\beta(i)})
$$

where $\alpha$ and $\beta$ are monotone traversals of the two curves.

### Implementation

`phoskintime/common/frechet/distance.py` provides a Numba JIT-compiled function:

```python
from phoskintime.common.frechet import frechet_distance

score = frechet_distance(true_coords, pred_coords)  # returns float
```

- Inputs: 2D arrays of shape `(T, D)` where `T` is the number of time points and `D` is the
  number of dimensions (observables per time point).
- Returns: a single `float64` scalar — the discrete Fréchet distance.
- Uses `@njit(parallel=True)` with Numba for JIT compilation and parallelized pairwise distance
  computation.

The dynamic programming recurrence:

```
cost[0, 0] = dist[0, 0]
cost[i, 0] = max(cost[i-1, 0], dist[i, 0])
cost[0, j] = max(cost[0, j-1], dist[0, j])
cost[i, j] = max(min(cost[i-1,j], cost[i,j-1], cost[i-1,j-1]), dist[i,j])
```

The final result is `cost[-1, -1]`.

### Where it is used

- **`phoskintime/networkmodel/run/runner.py`**: Fréchet distances between the observed and predicted time series are computed for the
  kept fit (the repeat with the lowest PhosKinTime objective; they do not select it). They are saved in
  `optimization/frechet_selection.csv` (per layer and in total) and in the run bundle's `metrics` table.
- **`phoskintime analyze similarity`** (`phoskintime/networkmodel/analysis/curve_similarity.py`): computes per-row Fréchet distances
  between observed and estimated columns in `tfopt_results.xlsx` / `kinopt_results.xlsx` (result
  workbooks of the external TFOpt/KinOpt tools; see [External tools](external_tools.md)).

### Fréchet vs RMSE

| Property | RMSE | Discrete Fréchet |
|---|---|---|
| Sensitive to point-to-point order | No | Yes |
| Penalizes shape mismatch (timing shift) | Poorly | Well |
| Scale-dependent | Yes | Yes |
| Normalized | No (raw units) | No (raw units) |
| Interpretable threshold | No | No |
| Computational cost | O(T) | O(T²) |

Use Fréchet distance when **trajectory shape and timing** matter (e.g., detecting phase lags or
peak shifts). Use RMSE when you only care about average point-wise deviation.

### Normalization and Thresholds

The Fréchet distance values in PhosKinTime are **not normalized**. They are in the same units
as the input data. Use them for **ranking** fits (lower = more similar trajectory), not as
absolute quality judgments. Establish a baseline distribution (e.g., median across all proteins)
to contextualize individual scores.

### Performance

- Numba JIT compilation occurs on first call. Subsequent calls reuse the compiled binary.
- The `parallel=True` flag enables Numba's parallel loop (`prange`) for the pairwise distance
  computation.
- For large `T` (many time points), the O(T²) dynamic programming step dominates.
- Typical phosphoproteomics time series have T ≤ 15 time points, making the function fast.

---

## Loss Functions (Optimization)

The network model has one loss, the weighted mean squared error per modality (KNOWN_ISSUES N3); it is not
configurable.

The KinOpt and TFOpt loss codes (`loss_type`) belong to those separate tools and are documented
there; see [External tools](external_tools.md).

### Network model data terms (`phoskintime/networkmodel/fit/objective_np.py`)

The objective reports one data term per modality in its breakdown (`Problem.terms(theta)["breakdown"]`, and
`picked_objectives.json` of a run):

| Term | `linear_fc_mse` | `log_fc_gaussian` |
|---|---|---|
| `protein` | weighted MSE on protein fold changes | −log likelihood of the protein ln fold changes |
| `mrna` | weighted MSE on mRNA fold changes | −log likelihood of the mRNA ln fold changes |
| `phospho` | weighted MSE on phosphosite fold changes | −log likelihood of the phosphosite ln fold changes |

Under `linear_fc_mse` the data term is Σ_m λ_m·MSE_m; under `log_fc_gaussian` it is the sum of the modality terms, and
the breakdown also gives σ_m, RSS_m and n_m per modality.

### Several conditions (`phoskintime/networkmodel/data/conditions.py`, [#82](https://github.com/bibymaths/phoskintime/issues/82))

When the input set declares experimental conditions, each condition is solved on **its own** time axis with its own
kinase drive, its own initial state and its own declared perturbations, and contributes its own data term. The terms
are summed and the parameter prior and the σ prior are added **once**, because they belong to the parameters and not
to a condition:

    objective = Σ_conditions data_term_c + prior_term

Every kinetic parameter is shared. A condition's perturbation (a kinase inhibited to a fraction, a gene knocked
down) is a *known* change applied to its own copy of the model, not a fitted one, so θ has exactly the
single-condition layout and `MultiConditionObjective.report()` states `condition_specific_parameters: 0`.

Two consequences worth knowing:

- Under `linear_fc_mse` each condition contributes its **own** mean (`Σ_c Σ_m λ_m·MSE_(c,m)`), so conditions are
  weighted equally however many rows each has. Pooling the residuals across conditions first would instead weight
  each *observation* equally; the two agree only when the conditions have identical weight sums, and the choice of
  the first is deliberate. Under `log_fc_gaussian` no such choice arises: independent observations mean the negative
  log-likelihoods simply add.
- With one condition — every input set without a conditions table — the sum has a single term and the objective is
  the single-condition one, bit for bit. That is asserted two ways in `tests/test_multicondition.py`: against a
  snapshot recorded before the work, and against `Objective` itself over the one implicit condition.

The breakdown gains a `per_condition` entry, and `trajectory()` and `residual_table()` refuse a multi-condition
problem rather than return one of several: take `parts[i][1]` for the condition you mean.

#### The PEtab export of several conditions

`phoskintime.networkmodel.exchange.petab.export_problem` writes a multi-condition problem as **one** SBML model and
one row per condition in PEtab's conditions table (`exchange/petab_conditions.py`):

| What a condition owns | Where it is in the PEtab problem |
|---|---|
| its kinase drive (a `pulse` too) | `condition_index` (0, 1, … in the conditions table) selects the condition's PCHIP drive, one `piecewise` per kinase |
| a removed edge (`K->G_S_1`, `tf:A->B`) | the site drive or TF input that differs is selected the same way |
| its initial state | the species' initial amounts, as columns of the conditions table |
| `inhibit`, `knockout`, `knockdown`, `set` | the equations read `eff_<id> = <id> * pf_<id> + pa_<id>`, with `pf_<id>`, `pa_<id>` in the conditions table (inhibit to 40 %: `pf = 0.4`; `set:D_i@A=0.3`: `pf = 0`, `pa = 0.3`); `<id>` stays the one shared, estimated parameter |
| its fold-change denominators and its noise (`linear_fc_mse`: σ from the condition's own row count) | `observableParameter<k>_<id>` / `noiseParameter<k>_<id>`, filled per measurement row |
| its observations | the measurement table's `simulationConditionId` |

An input conditions table such as

```text
condition,stimulus,perturbation
ctrl,EGF,
inh,EGF,inhibit:K2@0.6; knockdown:B@0.5; set:D_i@A=0.3; K1->A_S_1; tf:A->B; pulse:K1@30
```

(`tests/fixtures/conditions_example/conditions.csv`) gives a conditions table with the columns `conditionId`,
`conditionName`, `condition_index` and one `pf_`/`pa_` pair per perturbed parameter. PEtab v1 has no experiments
table: `phoskintime.networkmodel.exchange.petab.convert` (`petab1to2`) writes one experiment per condition for
PEtab v2 and sbmlsim.

Each condition is first exported on its own, with its own observable self-check, then the conditions are merged; the
merged model is checked against every condition's own model (roadrunner's rates of change, the condition's row set,
against the condition's plan with its perturbations applied, `rhs_check` in `phoskintime_reference.json`). Anything
else that differs between the conditions' models is refused, and so is `initial_condition_policy = "steady_state_all"`
with several conditions (a pre-equilibration per condition is not written yet). With one condition nothing changes:
the export writes `c0` as before, byte for byte (`tests/test_golden_exports.py`).

On the synthetic two-condition network, sbmlsim's −log likelihood of the exported problem equals the
multi-condition data term (times `data_term_factor`) plus `constant_offset` to 1e-7 relative, for every perturbation
kind, both observation models and both parameter scales, and petab's linter accepts it
(`tests/test_multicondition_petab.py`).

#### A run over several conditions (`phoskintime run`)

`phoskintime run` fits a multi-condition input set (KNOWN_ISSUES V49, fixed): give it the conditions table
(`conditions = "conditions.csv"`, `--conditions`) and a `Condition` column in the MS and RNA files. Both fit
engines, sbmlsim and pyPESTO, fit the run's multi-condition PEtab problem (`problem/petab_v1`: one conditions-table
row per condition), with every kinetic parameter shared, and score every repeat with the objective above. An input
set without a conditions table takes the single-condition path, which is unchanged: same export, same fit, same
outputs (the golden tests and the single-condition e2e tests).

Every step after the fit either works per condition or is refused **before the fit**, with a message that names the
setting to turn off (`phoskintime.networkmodel.run.conditions_run`). Nothing treats several conditions as one
trajectory:

| Step | With several conditions |
|---|---|
| fit, `optimization/multistart_summary.csv`, `multistart_parameters.csv`, `best_fit.csv` | unchanged in form: `final_objective` is the sum over the conditions; θ is shared |
| `model_spec/fit.json`, `scalar_objective.csv`, `picked_objectives.json` | the summed objective; `fit.json` also has `per_condition` (each condition's breakdown), `conditions/<id>/picked_objectives.json` each condition's data term, and `metadata.json` `conditions_run` the data term of each condition |
| `model_trajectories.csv` | one block per condition, first column `condition`, each on **its own** time axis (the times the condition observed, with the baselines); the bundle's `trajectories.condition` |
| `model_trajectories_dense.csv` (`dense_trajectory_points`) | one block per condition, column `condition`; the bundle's `trajectories_dense.condition` |
| bundle `metrics` | pooled (`condition` null) and per condition |
| Fréchet distances | per condition, `conditions/frechet_by_condition.csv`; the selection row of `optimization/frechet_selection.csv` is their sum |
| residuals (`residuals_table.csv`), goodness of fit (`goodness_of_fit*.png`), kinase activities, `diagnostics/dense_*.csv`, `S_rates_picked.csv` and its report, trajectory features | per condition, in `conditions/<id>/`, from the condition's own System at θ̂: its drive, its initial state and its perturbations |
| drive knots (`network_kinase_inputs.csv`), initial state (`initial_conditions_y0.csv`), network diagnostics (before the fit) | per condition, in `conditions/<id>/` |
| steady state (14 days, `steady_state_summary/`) | per condition, `conditions/<id>/steady_state_summary/` |
| parameter tables, `parameter_status.csv`, `fitted_params_picked.json`, identifiability labels | the shared θ̂, as before |
| fitted model `model/model.xml` | the merged SBML of the PEtab export at θ̂ (`condition_index` selects a condition's drives and edges) and `model/conditions.tsv`, the values that set each condition |
| PEtab problems (`problem/petab_v1`, `petab_v2`) | one conditions-table row per condition (above) |
| the run bundle | `trajectories`, `trajectories_dense` and `metrics` with their `condition` column and the manifest's `conditions` (contract ≥ 1.3); `kinase_activity` and `steady_state` have no condition column and are listed in `missing` with the per-condition files named; `provenance/model/conditions.tsv` |
| profile likelihoods | refused: set `profile_likelihood = false` |
| Laplace posterior, MCMC | refused: set `[networkmodel.posterior] method = "none"` |
| empirical-Bayes pooling | refused: use pooling `"none"` or `"fixed_tau"` in the priors file |
| sensitivity analysis (and `sensitivity_by_observable`) | refused: set `sensitivity_analysis = false` |
| time-resolved export | refused: leave `--export-time-resolved` off |
| exports after the run (COMBINE archive, web app) | refused: set `exports = "none"` |
| `normalize_fc_steady = true` | refused (it divides each series by its t = 0 value across the conditions): set it to `false` |
| `initial_condition_policy = "steady_state_all"` | refused (a pre-equilibration per condition is not written yet): set `"data"` |
| data-driven TFs (`tf_orphan_policy = "data_drive"`) | refused: their drive is built from every condition's data together |
| plots | the goodness-of-fit, residual, kinase-activity and S-rate figures are per condition (above); the run writes no other figure of a trajectory |

On the synthetic two-condition input set, the objective the run reports at θ̂ (`fit.json`, the selected repeat) and at
θ_start (`phoskintime_reference.json`) is the multi-condition objective of the same problem built again, and
sbmlsim's −log likelihood of the run's own PEtab problem is that objective's data term times `data_term_factor` plus
`constant_offset`, relative 1e-7 or better at both points; the run's bundle passes `bundle verify` and carries the
conditions (`tests/test_multicondition_run.py`, `PHOSKINTIME_E2E=1`).

---

## Sensitivity Metrics (`phoskintime/networkmodel/uncertainty/sensitivity.py`)

After global optimization, trajectory-based sensitivity is computed. The sensitivity metric
aggregates the model output into a scalar before computing Morris elementary effects:

| Metric | Description |
|---|---|
| `total_signal` | Sum of all state values at all time points |
| `mean` | Mean state value across time |
| `variance` | Variance of state values across time |
| `l2_norm` | L2 norm of the trajectory vector |

Set via `sensitivity_metric` in `config.toml` under `[networkmodel]`.

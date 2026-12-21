# Benchmarks

The JSON files here are written by `tools/bench_network.py`. Each one is a single measurement on an invented,
seeded network (`tests/synthetic_network.py`: `write_network`). They are size tests, not results. Each file records
its own revision, load average, CPU count and thread settings. Timings taken on a busy machine (see `note` and
`machine.load_at_start`) cannot be compared with timings taken on an idle one.

## What is measured

All steps run in one process, in this order. The keys are those of `seconds`.

| Key | What |
|---|---|
| `generate` | The invented input set is written. This is not part of a run. |
| `build` | `run.api.problem`: the network, the System, the bounds and the prior, as the runner builds them. |
| `sbml_compile` | The System's SBML model is built and compiled in roadrunner (`sim.simulate_sbml.model_of`). |
| `objective_first`, `objective` | `Problem.value` at θ_start: the first value after the compile, then the median of 5. |
| `jacobian_central` | Central-difference Jacobian of the standardised observables for every free parameter, 2 × n_free simulations (`uncertainty.sensitivity_matrix.central_jacobian`). This is the Jacobian of the sensitivity matrix and the Laplace step. The fit does not use it. |
| `petab_export` | The run's PEtab v1 and v2 problem (`fit_sbmlsim.write_problem`). |
| `sbmlsim_load`, `sbmlsim_initialize` | `exchange.petab.load_sbmlsim`, then `OptimizationProblem.initialize`, which compiles the models in sbmlsim-core. |
| `sbmlsim_residuals_first`, `sbmlsim_residuals` | The fit's residual vector at the start values: first evaluation, then the median of 5. |
| `sbmlsim_fit_handle` | Build of the sbmlsim-core problem that the start runs on, for its threads. |
| `jacobian_fit` | That problem's `optimizer_jacobian`, the Jacobian the trust region steps with. |
| `jacobian_sensitivities` | `OptimizationProblem.jacobian`: sbmlsim-core's forward sensitivities of the data residuals (`counts.jacobian_sensitivities_of`). |
| `start`, `start_engine` | One multistart start: wall time, and the engine's own seconds for the run. |

### How the start is run

The start calls `sbmlsim.fit.runner.run_optimization` with the arguments that `fit_sbmlsim.fit` gives it in a run:

- `size` is the config's `n_starts`, with the config's `seed`;
- `indices = [k]`, so the start values are the ones that start k of the run draws;
- the config's cores, resolved by the runner's rule (0 means all CPUs but one);
- `run_options` and `lsq_options`: trust region reflective, log-uniform LHS starts, `fit_tolerance` 1e-12.

The record `start` holds:

- `status`, `message`, `success`, `cost`;
- `nfev`, the function evaluations. sbmlsim-core records no Jacobian count, so `njev` is null;
- `jacobian_of`, where the trust region's Jacobian came from. Under the shipped `jac = "2-point"` it is
  `difference_quotient`.

`--start-timeout` caps the start the same way `fit_timeout` would. The cap is recorded. Without it the start runs to
the end, as with the shipped config.

`api_paths` names the code path taken where the two versions differ:

- `Problem.layout` against `Problem.slices`;
- `api._problem_settings` against `Problem.settings` plus the baselines.

`library.file` and `library.git` name the library that was imported.

## The owner's network size: two shapes, not one

The request was about 100 nodes, about 8000 trajectories and 150–200 parameters. In PhosKinTime's terms this tool
reads them as:

- **nodes:** model proteins. In the generated network every node of the kinase/TF graph is a model protein unless
  `--kinase-only` is given. `shape.proteins_plus_sites` is reported as well.
- **trajectories:** data points, one per observable and time. These are the observed rows of the bundle's
  `trajectories` table (`model_trajectories.csv`), reported as `shape.points.model`. The objective's rows are
  reported as `shape.observables`.
- **parameters:** free θ, which is θ minus `fixed_mask` (`shape.theta_free`).

No configuration gives all three numbers at once on the shipped time grid. The grid has 14 protein and phospho time
points and 9 mRNA time points, and it is the one in `configs/config.toml`:

- Every model protein whose rates are estimated has at least 4 free rates (A–D, plus E when it has sites) and
  14 + 9 = 23 data points.
- Every site has 1 free rate (Dp) and 14 data points.
- So the data points are 23 P + 14 S, and 14 × free θ is at least 56 P + 14 S. The data points are therefore always
  fewer than 14 × free θ.
- With 150–200 free parameters, a network has fewer than 2800 data points. About 8000 data points need at least
  572 free parameters.
- Separately, 100 model proteins alone give at least 400 free parameters.

No option changes this in both versions:

- Pooling in the priors file (`fixed_tau`, `empirical_bayes`) leaves the members free and adds hyperparameters.
- The `bounds_table` fixes exist only after the no-hardcoding run.
- The zero-influence fixes act on structural cases only: E_i of a protein without sites, c_k without weight, and the
  rates of a data-driven TF.
- The input format has no replicates, because a duplicated observation key is an error.

The one way out is more time points per series: at least 40 per series for 8000 points with 200 free parameters.
That is a property of the data, so it is not measured. `--protein-times` and `--rna-times` can build such a shape.

Two shapes are therefore measured:

| Shape | Knobs | Proteins | Sites | Proteins + sites | Data points | θ (free) | States |
|---|---|---|---|---|---|---|---|
| **A**: ~100 nodes, ~8000 trajectories | 100 proteins, 2–6 sites, 20 kinases, 10 TFs | 100 | 395 | 495 | 7830 | 916 (916) | 595 |
| **B**: 150–200 parameters | 25 proteins, 1–4 sites, 5 kinases, 2 TFs | 25 | 64 | 89 | 1471 | 195 (195) | 114 |

Shape B is the 25-protein shape of the earlier phase benchmarks, with the same files. Its objective at θ_start is
25942.947783888747. If "nodes" means proteins plus sites, shape B has 89 nodes and 195 parameters. Only the
trajectories are then out of reach.

## Commands

"Before" is develop at 2e702d3, checked out with its pixi environments. The tool of this checkout is run from the
before checkout's folder, so pixi puts that checkout's library first on the path. `library.file` in the JSON shows it.

```bash
AFTER=<this checkout>; BEFORE=<the 2e702d3 checkout>
# before
cd "$BEFORE" && pixi run python "$AFTER/tools/bench_network.py" --label before --shape A
cd "$BEFORE" && pixi run python "$AFTER/tools/bench_network.py" --label before --shape B
# after
cd "$AFTER" && pixi run python tools/bench_network.py --label after --shape A
cd "$AFTER" && pixi run python tools/bench_network.py --label after --shape B
```

These write `benchmarks/{before,after}-distributive-{A,B}.json` in this checkout.

Run one command at a time on an idle machine. Without `--cores`, the start uses the config's cores: 0 means all CPUs
but one, as the runner uses them.

Without a cap, the start runs to the end. The trust region has `max_nfev` = 100 × the parameters, and on shape A it
can take hours. On the busy machine, with 4 cores, shape A's start made 10 function evaluations in its 900 s cap
(it stopped at 983 s and 1013 s). Each trust-region step there takes a 2-point Jacobian of 916 columns. Add `--start-timeout SECONDS` to bound it. A start that hits the cap has a status that is not
converged, and its time is then only a lower bound.

`--skip jacobian_central` leaves out the longest step that is not part of the fit.

## Files

- `phase*-{before,after}-*.json`: the phase benchmarks of the no-hardcoding run, from the first version of the tool:
  build, first objective, objective and central Jacobian only.
- `validation-{before,after}-distributive-6.json`: a short run of this tool on each version (6 proteins, 2 cores,
  busy machine). Both versions give the same objective at θ_start and the same start: same start values, status
  `RelativeCostTolerance`, `nfev` 1381, same cost.
- `indicative-{before,after}-distributive-{A,B}.json`: the full target shapes, run once on each version on a busy
  machine with 4 cores and the start capped at 900 s. They record the sizes and show that the harness works. Their
  timings are indicative only.
- `round2/{before,after}_{A,B}.json`: the owner's before/after measurement (2026-12-20, idle machine, 47 cores,
  the start capped at 600 s): 2e702d3 in its own environment against the no-hardcoding branch with the new SBML
  releases. The table and the findings are in `docs/Documentation/decisions/no-hardcoding-log.md` ("Round 2: the
  benchmark at the owner's network size") and KNOWN_ISSUES V60.
- `round3/v60-{before,after}-B-{1..5}.json` and `round3/v60-summary-B.json`: KNOWN_ISSUES V60 before and after
  (2026-12-20), shape B (25 proteins), five separate runs per side, alternating before and after, with the
  central Jacobian, the fit Jacobian and the start skipped. "Before" is the library at 9818788, "after" the
  no-hardcoding branch at a538f10. The summary gives the median and the range (min, max) of the five runs, and the
  load at the start of each. Shape A (100 proteins) and the four-way Jacobian comparison
  (`tools/bench_jacobian.py`) were removed from the round by the owner and are not measured.

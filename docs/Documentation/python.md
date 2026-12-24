# Use it from Python

`phoskintime.Model` opens a study folder ([Study folders](study.md)) and its fitted run. Each method calls an existing
function of the [Library](library.md) and returns what it returns: tables as pandas DataFrames, figures as matplotlib
Figures (never shown, the backend untouched), files as paths. Ids are PhosKinTime's own: proteins as in the data, sites
as `<protein>_<psite>` for an edge and `psite` (`S_15`) in the tables, observables by their SBML id.

```python
import phoskintime

model = phoskintime.Model(STUDY)                  # a study folder; opens the newest finished run in results/
if model.run_dir is None:                         # no run yet: fit it (phoskintime study run)
    model.fit(likelihood="log_fc_gaussian", priors=PRIORS)

print(model.explain()[:300])                      # the mechanism in words
params = model.parameters()                       # values, bounds, provenance
fig = model.plot_fit(layer="protein")             # data against model
ko = model.lab.knockout(KINASE)                   # an in-silico experiment, beside the unperturbed course
print(sorted(set(ko.trajectories["scenario"])))
print(phoskintime.compare([model]))               # AIC, AICc, BIC
```

| Method | Calls |
|---|---|
| `Model(folder)` | opens `<folder>/results` (the folder itself if it is a run, else its newest finished sub-folder) |
| `.fit(likelihood=, posterior=, priors=, extra_args=)` | `phoskintime.study.run`; the three settings are `observation_model`, `[networkmodel.posterior] method` and the priors file for this run only (`--observation-model`, `--posterior-method`, `--prior-file`); left out, the study's config.toml decides |
| `.explain()` | `api.explain_mechanism` on the study's mechanism |
| `.equations()` | the ODEs as the standards export writes `equations.md` (sbmlode on `api.export_sbml`) |
| `.parameters()`, `.trajectories()`, `.steady_state()`, `.tables()` | `api.read_results`; `parameters` joined with `parameter_provenance` |
| `.sensitivity(site=None)` | `read_results`' run-wide `sensitivity`; with a site (`P10001_S_5`, or its observable id), its rows of `sensitivity_indices_by_observable.csv` (`sensitivity_by_observable = true`) |
| `.plot_fit(layer=None, site=None)`, `.plot_sensitivity(site)` | figures of those tables |
| `.lab.knockout(t)`, `.inhibit(t, f)`, `.knockdown(t, f)`, `.dose_response(t)`, `.pulse(t, off, tau)` | `api.simulate` with the preset of that name and `timecourse`; bands when the run has Laplace or MCMC draws. `off` and `tau` have no default |
| `.lab.cut(kinase, site)` | `api.simulate` with `Perturbation("remove_edge")` |
| `.lab.next_experiment()` | `phoskintime analyze design`; the designs D1–D6 at θ̂ |
| `.export(folder)`, `.make_bundle()`, `.explore()` | `api.export_standards`, `api.make_bundle`, `app.server.serve` |
| `phoskintime.compare(models)` | `api.compare_runs` |

A table the run does not have raises `KeyError` with the reason `read_results` gives under `missing`; a study without a
run raises `phoskintime.NotFitted` until `.fit()`.

A study that names no KinOpt or TFOpt result in `[study]` uses the newest one in its `results_kinopt/` or
`results_tfopt/` (since 0.7.6), with the same network check, and records it as found (`study.json` `tools_found`).

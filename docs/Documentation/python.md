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
| `.fit(likelihood=, posterior=, priors=, extra_args=, **settings)` | `phoskintime.study.run`; the three settings are `observation_model`, `[networkmodel.posterior] method` and the priors file for this run only (`--observation-model`, `--posterior-method`, `--prior-file`); left out, the study's config.toml decides. Any other runner option by name, as `phoskintime.facade.runner_settings` maps it (`cores=2`, `fit_evaluations_per_parameter=500`, `sensitivity=True`, `sensitivity_by_observable=True`); an unknown name is a `TypeError` that names close ones. A switch takes only `True` (to turn one off, set it in config.toml) |
| `.explain()` | `api.explain_mechanism` on the study's mechanism |
| `.equations()` | the ODEs as the standards export writes `equations.md` (sbmlode on `api.export_sbml`) |
| `.parameters()`, `.trajectories()`, `.steady_state()`, `.tables()` | `api.read_results`; `parameters` joined with `parameter_provenance` |
| `.sensitivity(site=None, reduction=None)` | `read_results`' run-wide `sensitivity`; with a site (`P10001_S_5`, its state `X_P10001_S_5`, or an observable id `X_P10001_S_5__mean`), its rows of `sensitivity_indices_by_observable.csv` (`sensitivity_by_observable = true`). `reduction` picks `mean`, `max`, `min` or `last`; default: the only one the table has, else `mean` |
| `.plot_fit(layer=None, site=None)`, `.plot_sensitivity(site, reduction=None)` | figures of those tables |
| `.lab.knockout(t)`, `.inhibit(t, f)`, `.knockdown(t, f)`, `.dose_response(t)`, `.pulse(t, off, tau)` | `api.simulate` with the preset of that name and `timecourse`; bands when the run has Laplace or MCMC draws. `off` and `tau` have no default |
| `.lab.cut(kinase, site)` | `api.simulate` with `Perturbation("remove_edge")` |
| `.lab.next_experiment()` | `phoskintime analyze design`; the designs D1–D6 at θ̂ |
| `.export(folder)`, `.make_bundle()`, `.explore(block=True)` | `api.export_standards`, `api.make_bundle`, `app.server.serve`; `explore(block=False)` serves in a background thread and returns a `Served` (`.url`, `.stop()`, a context manager) |
| `phoskintime.compare(models)` | `api.compare_runs` |

More of what a run holds, or what an analysis of it writes. Methods marked **slow** take minutes on a real study.

| Method | Calls |
|---|---|
| `.activity()`, `.starts()`, `.quality()`, `.dense()`, `.forms()` | `api.read_results` tables `kinase_activity`, `multistart`, `metrics`, `trajectories_dense`, `forms` |
| `.rates()`, `.bounds()`, `.coverage()`, `.figures()` | files the run wrote: `S_rates_picked.csv`, `insights/parameters/raw_theta_parameters_near_bounds.csv`, `insights/network/*.csv`, every PNG and PDF |
| `.profiles(indices=None, **options)` **slow** | the run's `profile_likelihood`, else `phoskintime analyze profiles` (`<run>/analysis/profiles/`) |
| `.ensemble(**settings)` **slow**, `.phase()`, `.flux()` | `phoskintime analyze ensemble` with the study's `[analysis.ensemble]` and `settings` for this call (`source="laplace"`); bands, phase trajectories and fluxes per protein. Needs a fit with `posterior=` |
| `.posterior(source="laplace")` | `api.load_draws` |
| `.temporal(samples=128)` **slow** | `phoskintime analyze temporal` (Sobol indices over time) |
| `.insights()` | `phoskintime analyze insights`: the four sheets of `Mechanistic_Discovery_Report.xlsx` |
| `.accumulators(threshold=100)` | `phoskintime analyze accumulators`: what it prints |
| `.subnetworks(folder, hops=1)` | `phoskintime analyze subnetworks` on the study's kinase and TF networks; `INDEX.csv` |
| `.motifs()` | the network pruning's feed-forward motifs (`networkpruning.api.preprocess_network`) on the study's kinase network |
| `.check()`, `.verify()` | `phoskintime.study.check`; `api.check_bundle` on the run's bundle |
| `.sbml(folder)`, `.petab(folder)`, `.sbgn(folder)` | `api.export_sbml`, `api.export_petab`, the SBGN PD and AF maps (`app.sbgn.maps`) |
| `.webapp(folder)` **slow** | `phoskintime export webapp`; the `index.html` to serve over HTTP |
| `.lab.interventions()` **slow**, `.lab.timecourse(times=None)` | `api.simulate` with presets `d5` (every kinase at 50 %, every gene's transcription halved) and `timecourse` |
| `.lab.run(file)`, `.lab.write(result, path)` | `api.read_experiments` then `api.simulate`; `sim.bundle.write_bundle` |
| `phoskintime.overview(models)` | the rows of `phoskintime analyze summary` (`summary_table.run_row`) |

A table the run does not have raises `KeyError` with the reason `read_results` gives under `missing`; a study without a
run raises `phoskintime.NotFitted` until `.fit()`.

A finished run is rebuilt with the config it was made with (the `--conf` of its `command.txt`, `api.run_config_of`), so `.equations()`, `.sbml()`, `.sbgn()`, `.webapp()` and the exports work in a new Python process; your own selection (`run.config.use`) is restored after each call. Reading tables and files loads no config.

Worker processes (the multistart, the profiles, the network build) start the main script again, so run a script as a file (`python script.py`, the code under `if __name__ == "__main__":`), not through standard input (`python - < script.py`): that is refused with a message saying so.

A study that names no KinOpt or TFOpt result in `[study]` uses the newest one in its `results_kinopt/` or
`results_tfopt/` (since 0.7.6), with the same network check, and records it as found (`study.json` `tools_found`).

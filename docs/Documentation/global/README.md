# Global Model Subpackage (`networkmodel`)

> **Note for contributors:** The canonical version of this documentation is `phoskintime/networkmodel/README.md`
> at the repository root. This docs copy (`docs/Documentation/global/README.md`) mirrors it.
> Always update the root file first, then propagate changes here.

The `networkmodel` subpackage is the computational core of the PhosKinTime framework. It simulates the dynamic coupling between rapid kinase signaling and slower gene regulatory networks (GRNs) by solving a coupled, nonlinear ODE system, and provides tooling for calibration against time-resolved phosphoproteomics, proteomics, and transcriptomics data.

Since v0.7.0 the model of a run is an SBML model. PhosKinTime builds it from the network, the inputs and a mechanism
file ([Mechanism files](../mechanisms.md)), simulates it in libroadrunner, and fits it as a PEtab problem in sbmlsim
(or with AMICI and pyPESTO). Key points:
- One model for everything: the fit, the profiles, the posterior, the exports and the analyses all simulate the same
  SBML model (`phoskintime.networkmodel.sim.simulate_sbml`).
- Stable, bounded regulation dynamics (saturating transcription/translation modifiers).
- One objective (`phoskintime.networkmodel.fit.objective_np`): the data term of the observation model plus the prior term.
- Orphan TFs (TFs without phosphosites in the kinase network) are driven by their own measured data (KNOWN_ISSUES N31; see "Orphan TFs" below).

---

## Scope and Outputs

The model simulates three coupled layers per gene/protein entity:
- mRNA abundance for gene *g*: \(R_g(t)\)
- total protein abundance for gene *g*: \(P_g(t)\)
- phosphorylation-state abundances for protein *g*: \(P_{g,\cdot}(t)\) (model-dependent)

The core simulation returns time-indexed tables (typically pandas DataFrames) for:
- total protein \(P_g(t)\),
- mRNA \(R_g(t)\),
- phospho-states or phospho-observables (site-wise or state-wise, depending on topology).

---

## Model equations

The equations of the model are not written by hand. Each model family's reactions and rate laws are declared in its
mechanism file in `models/` ([Mechanism files](../mechanisms.md)); PhosKinTime builds the SBML model of a run from that file and
the network, and the [Model equations](../equations/index.md) pages show the ordinary differential equations of each family generated
from its SBML model with sbmlode, together with the network part (the kinase drives, the site inflows S = W·(c_k·K),
the TF input and the synthesis rate). `phoskintime export standards` writes the same equations for the model of a
fitted run (`equations.md` in its archive).

What the equations of a family mean:

| family | states per protein | what the modification steps do |
|---|---|---|
| distributive (model 0) | mRNA R, unmodified protein P, one form X per site | each site is modified from P and returns to P, independently of the others |
| sequential (model 1) | R, P, a chain X₁ … X_n | the sites are modified one after another in residue order |
| combinatorial (model 2) | R, one form M_m per modification pattern m (2^n forms) | each site of a pattern is modified or demodified on its own |
| saturation (model 4) | as distributive | translation C·R/(1+R) and modification S·P/(1+P) saturate |

**Code symbols (KNOWN_ISSUES N8).** E is one dephosphorylation rate per protein, shared by all its sites. A modified
form decays at D + Dp of its site (D = protein degradation, applied to every form; Dp = the extra per-site loss of the
modified form); the unmodified protein decays at D. In the combinatorial model a pattern m decays at D plus the Dp of
every site modified in m (N9): protein turnover once per molecule, plus the loss of each modified site.

**Sequential model: reaction order (KNOWN_ISSUES N20).** The sequential model modifies a protein's sites in residue
order (sites sorted by residue number). This order is a modelling assumption, not inferred from the data; data whose
site occupancies are not non-increasing in that order cannot be represented exactly (the initial conditions then use
the running minimum, logged). The observable of site j is the sum of the forms in which site j is modified.

**Combinatorial model: size.** A protein with n sites has 2^n forms, so the model is practical only for small n.

---

## Biological Interpretations

### Orphan TFs: `tf_orphan_policy` (KNOWN_ISSUES N31)

An *orphan TF* is a transcription factor in the TF network (`tf_net`) that is not a protein with phosphosites in the
kinase network (`kinase_net`). `[networkmodel] tf_orphan_policy` has one value since v0.7.0, `"data_drive"` (owner
decision 2026-12-02); the runner and every rebuild share one implementation (`phoskintime/networkmodel/data/tf_orphans.py`).

- The orphan's activity is a monotone-cubic (PCHIP) drive through its **own measured data**, held and extrapolated
  like the kinase drive. `tf_data_drive_measurement` = `"mrna"` (default), `"protein"` or `"phospho"` (mean over
  sites) selects the data. Both are assumptions: TFOpt builds a TF's activity from its mRNA. Under `"phospho"`,
  `[networkmodel.tf_data_drive_site]` (in the study's `config.toml`, e.g. `SMAD3 = "S_423"`) names the one site that
  drives a TF; a TF not listed keeps the mean over its sites. The run records the choice in `metadata.json`
  (`regulators.data_driven.<TF>.site`), and the bundle marks only that site's series as a model input (#85).
- The driven TF's data are the model's input, so they are removed from the loss. Its own mRNA and protein states are
  still in the model, but nothing reads them and no data constrain them: their rate parameters are fixed ("not
  identifiable: no data influence") and left out of the prior term. Once interaction data for those TFs are fed into
  the network, they enter the model as modelled proteins.
- An orphan without the chosen data falls back (`data_drive_fallback`): `"drop"` (default since round 4: its edges
  are removed, each listed with its reason in `regulators_dropped_edges.csv`), `"latent"` (opt-in: a fitted curve,
  [Latent TFs](#latent-tfs)) or `"state"` (it keeps its name and is
  its own mRNA and protein state, its activity the simulated protein). `"state"` is accepted only for a TF that at
  least one TF edge regulates: an unregulated TF without data starts at rest and stays there, a constant whose rates
  no data can see, so the run is refused. Parameters of such a TF that are flat from the start are fixed at their
  start values. Such a TF has no data, and its states are constrained (KNOWN_ISSUES V29, owner decisions 2026-12-21):
  - it starts at rest at t₀ (`initial_condition_policy = "per_layer"`, the default);
  - its rates A_i..D_i get priors from the measured proteins (`unobserved_rate_prior = "measured"`, the default): a
    pilot fit (`unobserved_pilot/`, the run's starts), then per group g a lognormal with centre exp(mean ln θ̂_g)
    and width max(sd ln θ̂_g, 0.25) over the proteins with data (the data-driven TFs, whose rows are inputs, are
    left out); the main fit starts at the pilot's optimum. `"file"` keeps the prior file's priors;
  - the rule, the groups (members, mean, sd), the priors and the profile widths (ln(upper/lower) where profiled)
    are in `metadata.json` `unobserved`; `parameter_status.csv` labels the parameters "unobserved", and so do the
    bundle's parameter tables.
- Every TF edge uses its own TF's β. Every fallback and every dropped edge is a warning, and the run records the
  policy, the driven TFs, the fallbacks and the dropped edges (`metadata.json` `regulators`).

### Latent TFs

`data_drive_fallback = "latent"` (opt-in, KNOWN_ISSUES V71, owner decision 2026-12-22; the default stays `"drop"`)
keeps an orphan TF without data in the model. Its edges stay, and its activity is a fitted time course, labelled
**"unobserved (latent)"** in the log, the SBML model (the `TFD_<tf>` species' name), the outputs and the manifest.

**The model.**

- **The curve.** The TF's activity is a PCHIP (Fritsch–Carlson) curve through K knots, the interpolation of the kinase
  drive. After the last knot it follows `drive_extrapolation`, as the drive does.
- **The knots.** From the data: t₀ and the distinct measured times of the TF's targets (every layer with data), at
  most `latent_tf_max_knots` (default 6). When there are more times, the first, the last and evenly spaced times
  between are kept. No time is built into the engine.
- **The values.** The value at t₀ is fixed at fold change 1, so the TF starts at rest. The others are fitted on the
  log scale, as the parameters `tf_latent[<tf>|k<i>]` (SBML `TFL_<tf>_k<i>`), within `latent_tf_knot_lower`
  and `latent_tf_knot_upper` (default 0.01 and 100), starting at 1.
- **The slopes.** In the SBML model the Fritsch–Carlson slopes are assignment rules of the knot parameters, so the
  model's curve is the PCHIP curve at every value of the knots (`tests/test_latent_tf.py`).
- **The prior.** A second-order random walk on ℓ_k = ln y_k: ℓ_k − 2ℓ_{k−1} + ℓ_{k−2} ~ N(0, 1/s), with
  ℓ_{−1} = ℓ_0 = 0 (a flat history before the stimulus) and s = `latent_tf_smoothness` (default 10).
  - The precision s·DᵀD has full rank, so this is a proper multivariate normal on ℓ, in both prior modes.
  - It is truncated to the knots' bounds like every prior. Nothing in it is fitted, so its normaliser is a constant.
  - The knots' own rows in `priors_resolved.csv` are flat, with the marginal's mass inside the bounds.
  - PEtab gets its marginals and correlations, like a `[[laplacian]]` term.
  - Mode `"none"` is refused, because the prior is part of the model.
- **Conditions.** One curve per condition by default (`tf_latent[<tf>|<condition>|k<i>]`).
  `latent_shared_across_conditions = true` uses one curve for all conditions.

**Refusals.**

- A latent TF without a target with data is refused: nothing informs its curve.
- Two latent TFs with identical target sets are refused and named: the data inform only their sum.

**Outputs.**

- `latent_tfs/knots.csv` has one row per knot: time, value, interval, band and identifiability label. The t₀ knot is
  "fixed at rest".
- `latent_tfs/curves.csv` has the curve on a fine grid, with its band:
  - **posterior** (when the run has posterior draws): the pointwise 2.5 and 97.5 % quantiles of the draws' curves,
    and the contraction labels;
  - **profile**: the curves through the knots' profile bounds, with the profiles' labels. This is approximate, because
    a profile interval is per knot;
  - **none**: neither was run.
- `metadata.json` `latent_tfs` and `regulators.latent_tfs` record the targets, the knots, the bounds, the smoothness
  and the bands.

**Assumptions and limits.**

- **Identifiable only through its targets.** A latent TF has no data of its own. Its curve is what its targets' data
  need, given the edges, their weights and the other inputs of those targets. Anything else that moves the same
  targets (another regulator, a mis-specified weight, the targets' own rates) trades off against it. The band says
  how much the data pin it down.
- **One target.** With a single target, the curve and that target's synthesis rate share one signal. Expect wide
  bands, and estimates pulled toward 1 by the prior.
- **Smoothness is an assumption.** The RW2 prior prefers curves whose log changes linearly between knots. A sharp
  pulse between two knots is smoothed. The strength sets how much, and it is recorded.
- **The knots are the measurement times.** The curve has no knot where its targets have no data, so it cannot show
  a change between measurements.
- **A new option.** Old runs rebuild exactly as they ran: the option only affects new runs.

Tested on synthetic data (`tests/test_latent_tf.py`): a hidden TF drives its target, and the fitted curve recovers it
within its band.

**History (N31).** Until v0.7.0 the default policy `"proxy"` replaced each orphan TF by one of its own targets (a
kinase first) and renamed its edges. That reversed causality, created self-feedback that is not in the input network
(on the ABL2 subnetwork B4: ABL2's transcription driven by ABL2's own kinase activity), made the proxy's c_k scale both
phosphorylation and transcription, and cancelled the TFOpt α and β. On B4–B7, `"data_drive"` lowers the data term by
6.0–9.5 % (almost all mRNA) against `"proxy"`. `"proxy"`, `"state"` and `"drop"` were removed for now; a finished run
made with `"proxy"` cannot be rebuilt by v0.7.0.

---

## Known limitations

### KinOpt/TFOpt weights: vertex solutions silently delete edges (KNOWN_ISSUES N32)

KinOpt and TFOpt fit their edge weights under hard simplex constraints. Their solutions sit on vertices of the
simplex: a few edges take all the weight and the rest are exactly 0, or about 1e-17. When several regulators fit
about equally well, which one wins is close to arbitrary.

PhosKinTime currently uses the weights as they are:

- **Weights used.** The kinase→site weight in W is KinOpt α. The TF→target weight is TFOpt α × β, with the TF's own β.
- **Zero edges are deleted in effect, silently.** An edge with weight 0 stays in the network, in W and in the TF
  matrix, but contributes nothing, and no warning is given.
- **Missing edges get full weight.** An edge that is in the network but missing from the workbook gets weight 1.0.
- **Kinases and sites can be left with nothing.** A kinase whose edges are all about 0 gets a c_k with no data
  influence; it is fixed and labelled (KNOWN_ISSUES N24). A site whose edges are all about 0 has no kinase inflow; it
  is listed in `metadata.json` under `zero_influence.sites_without_kinase_inflow`.
- **Negative weights are not rejected.** α is read as is, and a TF weight α·β is negative wherever β < 0. Some TFOpt
  β values are negative.

Example, B4–B7 (ABL2 subnetwork):

| site | kinase | KinOpt α | other edges of the site |
|---|---|---|---|
| ABL2_S_620 | CDK1 | 2.7e-17 | CDK2 0.330, CDK5 0.670 |
| ABL2_S_936 | CDK1 | 1.0e-16 | MAPK3 0.955, MAPK8 0.045 |
| MAPK3_T_202 | MAPK3 | 0 | none in the subnetwork |

CDK1 has no effective edge, so `c_k[CDK1]` is fixed. MAPK3_T_202 has no kinase inflow at all: in the full KinOpt
result its weight lies on DAPK3 and the MAP2Ks, which are not in the subnetwork. On the TF side, TP53 → ABL2 has
α = 3.5e-17. Details and counts: KNOWN_ISSUES N32.

### Weight smoothing (`weight_smoothing_kin`, `weight_smoothing_tf`)

Two options, each between 0 and 1, default 0 (unchanged): λ_kin for the kinase→site matrix W and λ_tf for the TF matrix. Per
row (a site in W, a target gene in the TF matrix), over all edges of the row including zero-weight ones:

w′ = (1 − λ)·w + λ·(row sum / number of edges in the row)

- The row sum is preserved, so c_k, tf_scale and the bounds keep their meaning.
- In the TF matrix, smoothing applies to α × β before the row normalisation. A target whose TF weights are all zero
  gets uniform weights when λ_tf > 0 (a warning each).
- In W, a site whose weights are all zero also gets uniform weights when λ_kin > 0, with a warning (for example
  MAPK3_T_202 on the ABL2 subnetwork).
- A row with a negative weight is left unsmoothed, with a warning. Signed smoothing is planned with the likelihood
  phase (LK-1).
- When every edge of a target comes from the same model TF (a target with a single regulating TF), λ_tf changes
  nothing.
- Every run logs the number of zero-weight edges before and after, and records λ and these counts
  (`metadata.json` `regulators.weight_smoothing`).

---

## Parameter Dictionary

The exact set of parameters depends on topology and configuration. Common parameters include:

Gene expression:
- $s_g$: basal transcription rate of gene $g$.
- $d_g$: mRNA decay rate $\mathrm{time}^{-1}$.
- $k_g$: translation rate per mRNA $\mathrm{time}^{-1}$.
- $\rho_g$: protein turnover $\mathrm{time}^{-1}$.
- $\alpha_{\text{tf}}$: global TF scaling (`tf_scale`).
- $\eta_g$, $\xi_g$: activation/repression strength (bounded modifiers).

Kinase signaling:
- $\beta_k$: kinase gain (global multiplier per kinase).
- $A_{k\to(g,s)}$: kinase-to-site topology/strength (sparse, usually fixed).

Phosphorylation dynamics:
- $\delta_{g,s}$: dephosphorylation rate for site/state.
- $\gamma_{g,\cdot}$: state-specific degradation/turnover (optional; may be shared).

---

### Reported parameter values

Parameter values of the network model are reported as estimates only when profile likelihoods show that the data bound them on both sides (label "estimate (two-sided)"). Profiles are data-only: the prior is off for the reference optimum (a refit from the fitted values) and for every profile refit. Each side is walked from the reference with adaptive steps in log parameter space; at every point the other parameters are re-optimised from the previous point and from eight jittered copies of it, and the best refit is kept (`profile_walk = "restarts"`; `"legacy"`, sbmlsim's walk from the previous point only, can give intervals that are too narrow, KNOWN_ISSUES V44); only converged refits count. A side is bounded when the data-only objective rises by at least χ²(1, 0.95)·f_ref/n_eff (n_eff = number of residuals) at one of at least two such refits; it is flat (unbounded) when they stay below that and reach the parameter's bound, or when the reference itself sits on that bound; otherwise it is "not assessed". Under the default data term (a sum of modality MSEs) this threshold is approximate (KNOWN_ISSUES N6); with `observation_model = "log_fc_gaussian"` (v0.7.0, the −log likelihood of ln fold changes with per-modality σ) it is the exact likelihood-ratio threshold χ²(1, 0.95)/2 nats. A profile point counts when sbmlsim reports its refit as converged and its objective is finite (`convergence_status` in `profiles/profile_likelihood_summary.csv`). The data-only reference is the best usable refit from the fitted values and the best kept multistart solutions. parameter_status.csv also gives value_fit (the fitted value), value_data_only (the data-only optimum), the profile interval (profile_lower, profile_upper: where the data-only objective crosses the threshold; a flat side extends to its bound) and fit_inside_interval. fit_inside_interval is decided exactly, without the profiles: it is true for every free parameter when the data-only objective at the fit is within the threshold of the data-only reference (data(θ̂_fit) − f_ref ≤ threshold; a profile is a minimum over the other parameters, so each fitted value then lies inside its exact likelihood-ratio interval), and false for every free parameter otherwise; false marks the value "fitted value set by the prior", not a point estimate. Computed profile intervals can be too narrow (profile refits may miss the valley the fit found; KNOWN_ISSUES N30), so the labels are provisional. If a profile point beats the data-only reference by more than 1e-5, the reference is refitted from that point and all profiles are recomputed (at most three rounds); parameters still beaten afterwards are "not assessed (reference unstable)". Every fitted value is listed in `parameter_status.csv` (and in metadata.json `parameter_status`) with its label: "upper limit only", "lower limit only" or "not identifiable (flat)" from a profile; "not assessed" when no profile was run; "below / above resolvable rate" when it sits at a bound set by the sampling design; "not identifiable: no data influence" when the network gives it no effect on the data. Values with any of these labels are model settings that reproduce the fit, not measurements. On the ABL2 subnetwork, 1 to 2 of 15 to 16 interior parameters per model are two-sided estimates.

## Module Architecture

The main modules of `phoskintime/networkmodel/` (the full list is in the folder; `phoskintime analyze` lives in
`phoskintime/networkmodel/analysis/`, the SBML and PEtab exchange in `phoskintime/networkmodel/exchange/`).

| Module | Description |
| --- | --- |
| `io.py` | The inputs: one loader per input file, and the counts of what was read, dropped or defaulted. |
| `network.py` | Topology. The `Index` class maps proteins, sites and kinases to state-vector indices; `KinaseInput` holds the kinase drive knots; `System` holds the topology, parameters and state. Orphan TFs are handled before the Index is built (`tf_orphans.py`, KNOWN_ISSUES N31). |
| `BuildMatrix.py` | The kinase→site weight matrix W and the TF matrix. |
| `tf_orphans.py` | How TFs become regulators (`tf_orphan_policy`). |
| `kinase_drive.py` | The kinase drive K(t): PCHIP through the observed kinase fold changes. |
| `mechanism.py` | Mechanism files: load and check the reactions of a model family ([Mechanism files](../mechanisms.md)). |
| `exchange/sbml.py`, `exchange/sbml_model.py` | The reaction plan of a System (`make_plan`) and the SBML model written from it with sbmlutils. |
| `exchange/petab.py` | The run's problem as PEtab (model, observables, measurements, noise, parameters with bounds and priors). |
| `simulate_sbml.py` | Simulation of a System's SBML model in libroadrunner (CVODE); also its right-hand side and steady state. |
| `simulate.py` | Measurement tables (protein, RNA, phospho) from a simulation. |
| `objective_np.py` | The objective: trajectory, observables, data term and prior term. |
| `backend.py` | The loss data: which layers a run fits (`DataMode`), their checks, and the rows of the `log_fc_gaussian` likelihood. |
| `noise.py` | The noise of each observation model. |
| `priors.py` | The priors file and the resolved prior (`Prior`, `Prior.to_petab`). |
| `parameterisation.py`, `params.py` | The raw parameter vector, its slices and bounds, and the map to physical values. |
| `PosteriorObjective.py` | `build_run_system`: the one path from the inputs and a run's settings to the network and `System`. |
| `problem.py` | `Problem`: the estimation problem of a run, and its model specification `model_spec/` for every rebuild. |
| `fit_sbmlsim.py` | The fit in sbmlsim (`fit_engine = "sbmlsim"`, the default). |
| `fit_pypesto.py` | The fit with AMICI and pyPESTO (`fit_engine = "pypesto"`; the `amici` environment). |
| `profiles_sbmlsim.py` | Profile likelihoods in sbmlsim. |
| `posterior_sbmlsim.py` | The Laplace posterior in sbmlsim (`[networkmodel.posterior] method = "laplace"`). |
| `posterior_zeus.py` | The MCMC posterior with zeus (`method = "mcmc"`). |
| `empirical_bayes.py`, `empirical_bayes_sbmlsim.py` | Empirical-Bayes prior pooling around sbmlsim fits. |
| `InitialConditions.py` | The initial state built from the baseline data. |
| `SteadyStateAnalysis.py` | Long-horizon simulation and steady-state diagnostics. |
| `models.py`, `TimeBucket.py` | Numba kernels of the four topologies and the time-bucketed kinase input (used by the exports, not by the fit). |
| `sensitivity.py`, `sensitivity_matrix.py`, `experiment_design.py` | Morris sensitivity, the observable sensitivity matrix and Fisher information, and the experiment-design report. |
| `time_resolved.py` | The time-resolved export. |
| `runner.py` | The command-line run (`phoskintime run`). |
| `api.py` | The library interface. |
| `config.py`, `options.py`, `sections.py`, `run_settings.py` | The settings: `config.toml`, the v0.7.0 options, the posterior and analysis sections, and a finished run's own settings. |

---

## Configuration and Data Expectations

The typical workflow assumes:
1. `config.toml` defines dataset file paths, time point vectors per modality (protein / RNA / phospho), and solver tolerances.
2. Data loaders produce:
   - kinase proxy input table indexed by time (or aligned to nearest time buckets),
   - protein and RNA measurements for initialization and loss evaluation,
   - phospho measurements for site/state losses,
   - interaction maps (kinase–substrate and TF–target) to construct \(A\) and \(W\).

Practical requirements:
- Unique identifiers must be consistent across datasets (gene symbols / protein IDs).
- Time points should be strictly increasing; uneven spacing is supported.
- Missing values should be filtered or masked before optimization; loss functions typically include NaN guards.

---

## Implementation Notes

Numerical integration:
- The SBML model is integrated by libroadrunner's CVODE (`phoskintime.networkmodel.sim.simulate_sbml`). The tolerances and the step
  limit are `[networkmodel.solver]` in `config.toml` (`relative_tolerance`, `absolute_tolerance`, `max_timesteps`).
- The kinase drive is the PCHIP curve through the observed kinase fold changes (`phoskintime.networkmodel.model.kinase_drive`), written
  into the SBML model as a piecewise function; after the last knot it follows `drive_extrapolation`.

Performance:
- The SBML model is built once per System and reused for every evaluation.
- Sparse adjacency is stored in index lists / CSR-like structures to avoid dense matrix multiplies.
- Combinatorial topology is exponential in the number of sites per protein; use only for small \(S_g\).

Stability:
- Regulation modifiers are bounded by construction; this prevents explosive transcription/translation at large regulatory inputs.
- Optional normalization (e.g., fold-change to \(t=0\)) is applied in post-processing for comparability to MS logFC conventions.

Reproducibility:
- Keep `config.toml` and interaction maps under version control.
- Every run writes its model specification `model_spec/` (inputs with their sha256, settings, parameter layout,
  prior). Profiles, the posterior and the exports rebuild the problem from it.

## Reference-dataset and generic settings

The engine is model- and data-agnostic: no default is chosen for one dataset. What is specific to the reference
dataset (the TNBC time courses with mRNA from 4 min) lives in files you can read and replace:

| file | kind | what is dataset-specific |
|---|---|---|
| `configs/config.toml` | reference | its input paths, time grids (`[networkmodel.timepoints]`), `time_unit`, bounds and priors are the reference dataset's; the recommendations for it are written there as comments (fitted R(0), below) |
| `configs/priors_*.toml` | reference | prior centres and widths taken from the reference fits |
| `phoskintime example` (`run/example.py`) | generic | a synthetic project: its own grids and genes, made for tests and tutorials |
| `models/*.toml`, `models/skeletons/` | generic | the model families; no data in them |
| `models/examples/*.toml` | generic | expressiveness examples; `activator_repressor*` declare the start they need |
| `models/examples/fitted_mrna_start.toml` | generic, opt-in | fitted R(0) for any gene without an mRNA point at t₀ |
| `tests/` fixtures, goldens | regression | reference-fit numbers kept as regression fixtures, not as defaults |

R(0) comes from the steady state for every dataset, the reference dataset included (owner decision 2026-12-22,
KNOWN_ISSUES N18 closed). Fitted R(0) (`models/examples/fitted_mrna_start.toml`) is opt-in. The round-4 numbers
that compared the two are in [decisions/round4](../decisions/round4/README.md).

## Initial state (`initial_condition_policy`)

`[networkmodel] initial_condition_policy` (`--initial-condition-policy`) selects how a solve starts:

- `"per_layer"` (default since v0.7.2; owner decisions 2026-12-21 and 2026-12-22, KNOWN_ISSUES N18 closed): per
  protein and layer, data agnostic. **R(0) comes from the steady state**: every layer without a measurement at t₀,
  mRNA included, starts at its pre-stimulus steady state. A layer with a measurement at the first time t₀ starts there; a layer without one starts at its steady
  state under the current parameters at t₀, the other states held at their initial values. No later measurement is
  copied back to t₀.
  - mRNA: the measurement at t₀, else R(0) = R\* with dR/dt = 0 (for the shipped files R\* = synth(t₀)/B).
  - protein: its total at t₀, split over the forms by the phospho data at t₀; without phospho data there, by the
    forms' steady-state split, scaled to the measured total. A protein without a total at t₀ starts with every form
    at rest (this is the start of a TF without data in its own state, V29).
  - The steady states are written into the SBML model as initial assignments (`exchange.rest_start`): every
    consumer (both fit engines, the PEtab export, the simulator) evaluates the same start at any θ. Each group of
    coupled free species is solved symbolically; it must be linear in them, as in the shipped files. A mechanism that
    computes a parameter from a free species' own initial amount (`initial = "..."` in [[parameters]], e.g.
    `models/examples/activator_repressor.toml`) is a circular definition and stops with an error naming the
    alternatives. Such a file declares the start it needs (`[mechanism] initial_condition_policy = "data"`, as both
    `activator_repressor` examples do); a run that leaves the policy at its default uses the declared one (logged,
    and `initial_condition_policy_source = "mechanism file"` in the run settings), and a run that chooses a policy
    (on the command line, or in its config with a value other than `per_layer`) keeps its own. A species no reaction changes keeps its initial amount (1.0 for an mRNA without a t₀ point).
  - A layer without a t₀ point is compared as a fold change against its own first measured time (`scaling_method
    = "fc_start"`, the RNA baseline time), as before.
  - **Opt-in: fitted R(0).** It is never a default and never chosen for you: you select it by naming a
    mechanism file with the per-protein group of SBML name `Rstart`, which fits R(0) of each gene without an mRNA
    point at t₀ (`models/examples/fitted_mrna_start.toml`: bounds `R_lo`..`R_hi`, a lognormal prior around 1). A
    gene measured at t₀ keeps its measurement; its `Rstart` is then unused. If you try it, compare the two fits with
    `phoskintime compare` (AIC/BIC) and look at the profiles of the `Rstart` parameters: a flat profile means the
    data do not determine that gene's start. The round-4 comparison on the reference dataset is in
    [decisions/round4](../decisions/round4/README.md).
- `"data"` (v0.7.1's default): the state built from the data: mRNA at its first observed
  value (also when that is later than t₀), protein and phosphosites from the t = 0 data. It does not depend on the
  parameters and is generally not a rest point of the model.
- `"steady_state_all"`: pre-equilibration. Every state starts at the steady state of the current parameters under the
  pre-stimulus kinase drive (its first knot, held): f(t₀, y*, θ) = 0, computed on the run's SBML model from the
  data-built state (see [How a steady state is computed](#how-a-steady-state-is-computed)). A rest point is accepted
  only if max |f| ≤ `steady_state_tol` (default 1e-8), no state is below −`steady_state_tol` and all eigenvalues of
  ∂f/∂y have negative real part; otherwise the evaluation is non-finite. The measured t = 0 values then become model
  predictions. A site without kinase inflow rests at 0, so its predicted fold change stays 1. The run records the
  policy, the rest point (`initial_conditions_steady_state.csv`), |f| at both states and the method record of the
  rest point (`metadata.json` `pre_equilibration`, `steady_state`); rebuilds use the run's own policy and method.
- `"model_defaults"`: the fixed default state (mRNA and the unmodified protein 1.0, every other state 0.01) instead of
  the data; formerly `use_initial_condition_from_data = false`.

### How a steady state is computed

`[networkmodel] steady_state_method` (`--steady-state-method`) selects the method (owner decision 2026-12-20,
KNOWN_ISSUES V57; `phoskintime.networkmodel.sim.steady`):

- `"simulation"` (default): the model is held at t₀ (every reference to time in its rules, rate laws and events reads
  t₀; the drives keep their t₀ value) and integrated forward from the data-built state with CVODE at the run's
  `[networkmodel.solver]` tolerances, one step at a time, until **max |f| ≤ `steady_state_tol`**. The norm is the
  absolute maximum norm of the right-hand side, not scaled by the state; it is the acceptance rule above, unchanged.
  A model with conservation laws keeps the conserved totals of the initial state during the simulation.
- `"simulation+newton"`: the same, then Newton steps from the simulated point, with a central-difference Jacobian of
  the SBML rates, on the conservation-reduced system (the directions orthogonal to the conservation laws, so a
  conserved pool does not make the step singular). The polished point is kept only if it lowers max |f|, stays
  ≥ −`steady_state_tol` and keeps every conserved total; otherwise the simulated point is kept and the record says
  why.
- `"newton"`: roadrunner's Newton solver (NLEQ2) alone, v0.7.x's method (on the moiety-reduced system with
  conservation laws), kept only to rebuild old runs (KNOWN_ISSUES V65): a finished run that did not record
  `steady_state_method` is rebuilt with it, exactly as it ran. A new run cannot select it: the config key, the
  `--steady-state-method` flag and the library (`sim.steady.SteadyStateOptions`) refuse it with a message that
  names the default `"simulation"` and `"simulation+newton"`. roadrunner's solver resets the model time to 0, so it
  solves under the inputs at time 0: the same as at t₀ for the drives of a run (they hold their first value before
  the first knot), but not for an input that changes before t₀; the acceptance check at t₀ then refuses the point.

**Limits.** A simulation stops at `steady_state_max_time` minutes of model time after t₀ (default 1e7, about 19
years) or after `steady_state_wall_time` seconds (default 60; one budget for the simulation, the polish and the
stability check). Both are checked after every integrator step, so a model that does not come to rest returns
within one step of the limit instead of stalling. The steady state is then refused with an error such as:

```text
steady state of model 'phoskintime_distributive' (16 states): simulation, full system (no conservation laws) did
not reach max |dy/dt| <= 1e-08 within the wall-time limit of 60 s (reached 1.2e+04 min of model time after t0 in
60 s; last max |dy/dt| = 3.1e-05). Raise [networkmodel] steady_state_wall_time (command line --steady-state-wall-time).
```

Under `steady_state_all` an evaluation of PhosKinTime's objective (profiles, Laplace, the rebuild check) is then
non-finite, as for any refused rest point; building the initial state on its own (`System.steady_state_y0`, the
exports) raises `SteadyStateError` with this message. (The sbmlsim fit pre-equilibrates through the PEtab problem,
with sbmlsim's own steady-state method.)

**Stability** is checked on the eigenvalues of the central-difference Jacobian (of the conservation-reduced system
with conservation laws), computed for at most 1000 states and within the wall-time budget; otherwise it is skipped,
and the record and the log say so. roadrunner's full Jacobian is not used (it did not return within minutes on a
116-state combinatorial model with an earlier libroadrunner; KNOWN_ISSUES V57). The rest report of
`metadata.json` (`max_real_eigenvalue`) follows the same rule and says in `eigenvalues` which system it used or why
it was skipped.

**Record.** Each steady state's method record (`SbmlModel.last_steady_state`) has the method in words (for example
`simulation, full system (no conservation laws)`, `simulation + newton, conservation-reduced (6 laws, conserved
totals from the initial state)`), the final max |f|, the model time reached, the wall time, the integrator steps, the
polish (kept or not, and why) and the stability check. The run log names the method at the first steady state of a
model and whenever it changes (the steady states of a fit's evaluations repeat at debug level); a refused steady
state is a warning with the error. The steady-state summary (`steady_state_summary/`, the end of the 14-day
simulation with the fitted drive) has the column `method` in `steady_state_protein_summary.csv` and its record in
`steady_state_method.json`: max |f| at the final time against `steady_state_tol` (`converged`), the time reached and
the wall time.

## Observables

The model observable is the fold change h(t) / h(base), base t = 0 (protein, phosphosite) or the first mRNA time.

## Priors file (objective prior)

The fit's prior term is declared in a priors file, `[networkmodel] prior_file` in `config.toml` (or `--prior-file`;
relative paths are resolved against the config file's folder). The objective adds the prior only through
`phoskintime.networkmodel.fit.priors.Prior`; model and objective code hold no centres or widths.

- **`priors_lognormal.toml` (default since Phase MX, PRIOR-B).** Rates and scales: ln θ ~ N(ln c, s²) with c the
  geometric middle of the parameter's design box and s = (ln max − ln min)/4 (the design bounds at ±2 sd). c_k:
  centred on the KinOpt β when β > 0; when β ≤ 0 or missing, on the design middle (recorded with the source
  "KinOpt β ≤ 0: not usable as centre"; the kinases are listed in `metadata.json` `priors.fallback_centres`).
  tf_scale: flat. Strength: one pseudo-observation per parameter, summed: κ₁ = mean over modalities with
  N_m > 0 and λ_m > 0 of λ_m · noise_var_m / N_m, with N_m the run's number of observations per modality, λ_m the
  modality weight and noise_var_m the per-modality residual-variance scale. `noise_var` in the file selects it:
  `"design_delta"` (default) δ² with δ = 0.1, the design-bound relative noise, for every modality; or a
  table `{protein = …, mrna = …, phospho = …}`. The rule, the values and κ₁ are recorded in `metadata.json`
  (`priors.calibration`, `priors.pseudo_observation_weight`) and in `priors_resolved.csv`.
- **Raw coordinate** (`[networkmodel] parameterisation`, `--parameterisation`): `"softplus"` (default,
  θ = softplus⁻¹(k), as in v0.6.0) or `"log"` (θ = ln k). It is the coordinate of the stored parameter vectors
  (`optimization/best_fit.csv`, `multistart_parameters.csv`) and of the problem's bounds and starts; the value is
  recorded in `metadata.json` `effective_settings`, and rebuilds of a finished run use the run's own coordinate. The
  fit engines themselves estimate ℓ = ln k (the PEtab parameters `ln_<id>`).
- Pooling is meant for **large networks**, where a group has many members. In a pool of two or three members τ is
  not informed by the data and means little (observed on the ABL2 subnetwork, two-member D_i and B_i pools). Keep the
  default `"none"` on such networks.
- **Pooling** (`[group.<name>] pooling`, any group except `tf_scale`, which is a single parameter; family
  `lognormal`): three modes. With `group_by = "<file.csv>"` (columns `entity`, `subgroup`, relative to the priors
  file) each subgroup is pooled on its own; entities not listed form the subgroup `default`. Fixed parameters (no data
  influence) are never pooled. The default is `"none"`.
    - `"none"`: independent log-normal priors.
    - `"fixed_tau"`: ln θ ~ N(μ, τ²) with exp(μ) fitted as one hyperparameter on the tail of θ (hyperprior
      N(mean ln design middle, `mu_width`², default the members' mean sd_log)) and τ fixed by the file (`tau`,
      default 1.0 on the ln scale). It appears as `c_k_hyper[mu]` (`<group>_hyper[<subgroup>][mu]`).
    - `"empirical_bayes"`: μ and τ from a Laplace-approximate marginal likelihood, in an outer loop of at most 50
      iterations around the usual fit (`phoskintime.networkmodel.uncertainty.empirical_bayes`, `phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim`). Run 0
      fits with the independent prior (`"none"`); each iteration then fits in sbmlsim with (μ, τ) fixed,
      warm-started from the previous optimum, takes the posterior variances V_k of ln θ from sbmlsim's Laplace
      covariance at the optimum, and updates μ = mean(ln θ̂_k) and τ by a MAP step in ln τ on
      S = Σ((ln θ̂_k − μ)² + V_k) with ln τ ~ N(0, 1). Members at a bound are left out of the τ update and
      flagged. It stops when μ and τ change by less than 1e-3
      (relative; μ absolute while |μ| < 1) in two consecutive iterations; the objective change is recorded, not used.
      τ at the floor 0.05 is an error, not a result; no convergence in 50 iterations is recorded as
      `empirical_bayes_not_converged` with the last iterate and flagged in the log, `metadata.json` (`flags`,
      `converged`) and `priors_resolved.csv`. Needs strength
      `"pseudo_observation"`. Recorded in `metadata.json` `pooling` (per iteration: μ, τ, objective terms, V_k
      summary; final μ, τ and each member's shift in ln θ against `"none"`) and as `<group>_pool[...]` rows in
      `priors_resolved.csv`. The variances assume one residual scale for all modalities, so they are approximate when
      λ_m · noise_var_m / N_m differs between modalities.
    - **The truncation of a pooled prior** (owner decision 2026-12-22, KNOWN_ISSUES V73). Every prior is truncated
      to its bounds. A member's pooled prior N(μ, τ²) on ln θ, truncated to its bounds [a_k, b_k], has the
      normaliser Z_k(μ, τ) = Φ((b_k − μ)/τ) − Φ((a_k − μ)/τ), and Z_k depends on the hyperparameters that are
      fitted, so it is part of the objective. A fixed constant would bias μ towards a bound.
      - `"fixed_tau"`: the pooled term adds Σ_k log Z_k(μ) (with τ the term's effective sd), and the fitted
        exp(μ) minimises it, found numerically within the hyperparameter's bounds.
      - `"empirical_bayes"`: the M-step minimises Σ_k [(ln θ̂_k − μ)²/(2τ²) + log Z_k] over μ, and the same with
        the V_k and the ln τ hyperprior over τ, alternated to a fixed point.
      - Where every member is more than 8.3 sd from both bounds, Z_k = 1 in floating point, and the term and the
        updates are exactly the untruncated ones.
      - Tested against numerical integrals of the truncated density (`tests/test_pooled_truncation.py`).
      - **Limit:** sbmlsim's own search under `"fixed_tau"` uses the PEtab form, with μ integrated out of the
        untruncated Gaussian. Each repeat is then scored with PhosKinTime's objective, which has the normalisers,
        and μ is set by that minimisation.
- Why τ is not simply fitted: estimating τ jointly with the group members under point estimation (MAP) was removed.
  The objective then drives τ to its lower bound and pools every member to one value (observed on B5; KNOWN_ISSUES
  the identifiability labels). Empirical Bayes is the point-estimate approximation of the hierarchical model; full posterior sampling of
  that model is not implemented.

- **Graph-Laplacian term** (`[[laplacian]]`, opt-in; a modelling assumption, never a default;
  `phoskintime.networkmodel.fit.graph_prior`). It says that parameters of neighbouring entities are alike: per edge
  (a, b) of weight w, ln θ_a − ln θ_b ~ N(0, 1/(λ·w)), as residuals √(λw)·(ln θ_a − ln θ_b) next to the other prior
  residuals (same strength and aggregation). The penalty is λ·ln θᵀ L ln θ, L the weighted graph Laplacian
  (`scipy.sparse.csgraph.laplacian`).

  ```toml
  [[laplacian]]
  group = "c_k"                 # a per-kinase, per-protein or per-site group
  graph = "shared_substrates"   # | "same_protein" | "site_chain" | "edges.csv" (columns a, b, weight)
  lam = 2.0                     # > 0: the precision of one neighbour log-ratio
  source = "..."                # required: why neighbours should be alike
  ```

  Graphs: `shared_substrates` joins two kinases that phosphorylate a common site of the model; `same_protein` joins
  every two sites of a protein; `site_chain` joins consecutive sites of a protein (a first-order random walk); an
  edges CSV names entities (`ABL2`, `TP53_S15`) or parameters (`c_k[ABL2]`). L is singular, because a common shift of
  the group costs nothing. So every member needs its own proper prior on ln θ: family `lognormal`, or `normal` with
  scale `log`. Together they form one multivariate normal on ln θ with precision D + λL. Fixed parameters are left
  out of the graph, and a group cannot be both pooled and in a Laplacian term. The run logs the assumption as a
  warning and writes the edges to `priors_laplacian.json` next to `priors_resolved.csv` (and into the bundle);
  `metadata.json` `priors.laplacian` records group, graph, λ, source and the number of edges. The PEtab export and
  sbmlsim get the members' exact normal marginals and their correlation (`prior_correlation.json`): the default fit,
  profiles, Laplace and posterior sampling all use the same prior. pyPESTO refuses it (independent priors only), and
  `phoskintime build --draw-from-prior` refuses it (it draws independently). The experiment-design report's prior
  precision is the diagonal of the members' own priors.

Three roles are kept apart: the objective prior (this file), the initialisation (log-uniform multistart starts inside
the bounds, recorded in the file's `[initialization]` section) and the bounds (unchanged; the prior is validated
against them).

```toml
[global]
mode = "penalty"            # "penalty" | "likelihood" | "none" (none = the data-only objective)
strength = "regularization_lambda"   # a number, or the config's lambda_prior
aggregation = "mean"        # penalty mode: "mean" or "sum" over the fitted parameters
source = "..."              # required

[group.B_i]                 # groups: c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale
family = "lognormal"        # normal | lognormal | halfnormal | flat | hierarchical_lognormal
center = "design_geomean"   # a number | design_geomean | kinopt_beta (c_k; center_floor, center_fallback)
width = "design_range/4"    # sd on the family's scale (sd_log for lognormal); or "design_range/4_within_bounds"
source = "..."              # required: where the value comes from

[entity."B_i:ABL2"]         # optional override for one parameter
```

Validation at load: every fitted parameter covered, unknown keys refused, centre inside the bounds, at least 95 % of
the prior mass inside the bounds for every prior, the package's own included (every prior is truncated to its
bounds; no waivers, V73), widths > 0. `"design_range/4_within_bounds"` (the shipped c_k width, centred at KinOpt's β)
is range/4 narrowed to `d / 1.96`, d the distance from the centre to the nearer bound, so it always passes. Parameters fixed for lack of data influence
are kept in the term but not validated. Penalty mode: `strength · Σ r²` (or the mean), r the standardized residual
(`(ln θ − ln c)/w` for lognormal). Likelihood mode: the families' normalized negative log densities with widths
`w/√strength` (strength = pseudo-observations).

Provenance: every run writes `priors_resolved.csv` (one row per parameter: family, centre, width, scale, source,
bounds, mass inside the bounds) and its sha256 to `metadata.json` (`priors`). Rebuilds with the prior read the run's
own `priors_resolved.csv`, never the current files; data-only profiles use no prior. `Prior.to_petab()` translates
a resolved prior to PEtab parameter-table prior columns.

## Time-resolved export

`time_resolved/` holds every model quantity of a finished run over time, at the knot times and on a continuous
grid. It is off by default: pass `--export-time-resolved` (optionally `--export-fluxes`) to the networkmodel
runner, or rebuild it later from a finished run folder without refitting:

```bash
pixi run time-resolved --run-dir <run folder> [--t-end 1440] [--export-fluxes]
# = python -m phoskintime.networkmodel.sim.time_resolved --run-dir <run folder> ...
```

**Principle.** Every exported quantity is computed by the same functions the right-hand side evaluates, at the
requested times. Nothing is re-interpolated:

- constants: their fitted value (broadcast to every time point for convenience);
- `K_raw`, `Kt = c_k·K_raw` and `S = W·Kt`: from the kinase-drive evaluation (PCHIP + `drive_extrapolation`),
  exact at any time;
- TF input and effective synthesis: the rules of the run's SBML model, reported by roadrunner at those times;
- state-dependent quantities (driver activity, all states, dy/dt, fluxes): from one solve of the run's SBML model
  at those times (roadrunner, the run's own tolerances), and dy/dt from the model's right-hand side at (t, y(t)).

S or any state-dependent quantity is never PCHIP- or linearly interpolated from values at the knots or the
observation times: PCHIP is nonlinear, so PCHIP(Σ W·c_k·K) ≠ Σ W·c_k·PCHIP(K).

**Two time sets, one evaluation.** `knots/` holds the kinase knot times plus every modality's observation times
(column `time_label`: `knot`, `obs_protein`, `obs_phospho`, `obs_rna`, joined with `;`). `continuous/` holds 600
linear and 400 log-spaced points (from the first positive knot) plus all knot-set times, from t0 to `--t-end`
(default: the last knot). Both are slices of a single solve over their union, so values at shared times are
identical. The states agree with the fit's own solve to solver accuracy (one combined solve, so not bit for bit). Times after the last knot are marked `extrapolated = True`; the policy is recorded in
`time_resolved/metadata.json`.

**The run's own model.** The export rebuilds the run from its model specification (`fitted_plan` → `load_problem`,
which checks the rebuilt objective at θ̂ against the fit) and evaluates the SBML model the fit solved, so every model
family, mechanism file and the data-driven TFs are exported as fitted. Its states at the observation times are compared
with the fit's own solve (`fit_check` in `time_resolved/metadata.json`): accepted within 5e-8 of the largest state
(about five solver tolerances; owner decision 2026-12-02), and the export stops above 1e-5. Fluxes are the model's
reaction rates, one row per reaction, with the mechanism's reaction kind in `flux`. The drives of data-driven TFs are
in `tf_data_drive.csv`.

| File | Content |
|---|---|
| `constants.csv` | parameter, group, entity, value, raw value (softplus⁻¹), bounds, status labels |
| `{knots,continuous}/kinase_drive.csv` | `K_raw:<kinase>`, `Kt:<kinase>` |
| `{knots,continuous}/S_sites.csv` | S per site (`<protein>_<site>`) |
| `{knots,continuous}/driver_activity.csv` | P per protein (the kinase drive for kinase proteins, else the total phosphorylatable protein) |
| `{knots,continuous}/tf_input.csv` | TF input per protein |
| `{knots,continuous}/effective_synthesis.csv` | effective mRNA synthesis A_eff,i(t) |
| `{knots,continuous}/states.csv`, `dydt.csv` | all states (named as in `diagnostics/dense_trajectories.csv`) and dy/dt |
| `{knots,continuous}/fluxes.csv` | with `--export-fluxes`: every transition (time, flux, protein, site, from_state, to_state, value); combinatorial model only for proteins with ≤ 64 states |
| `long.parquet` (or `long.csv`) | time, time_set, quantity, entity, value, extrapolated |
| `time_resolved.npz` | the arrays and entity name lists |
| `metadata.json` | both grids, solver tolerances, drive extrapolation and τ, model, commits, input hashes, parameter source, rebuild check |

`S_rates_picked.csv` and `diagnostics/dense_*.csv` are unchanged. `S_rates_picked.csv` holds the knot times
only; use `time_resolved/` for S at other times.

## Fit, profiles and posterior

The run (`phoskintime run`, `phoskintime.networkmodel.run.runner`) writes the problem as PEtab (`problem/petab_v1`,
`problem/petab_v2`) and fits it; the analyses after the fit rebuild the same problem from `model_spec/`.

- **Fit** (`fit_engine`): `"sbmlsim"` (default) runs `n_starts` repeats of trust-region reflective least squares in
  sbmlsim from log-uniform Latin hypercube starts in the bounds, seeded with `seed`, on `cores` threads
  (`phoskintime.networkmodel.fit.fit_sbmlsim`). `"pypesto"` compiles the SBML model with AMICI and runs pyPESTO's fides optimizer
  with exact gradients (`phoskintime.networkmodel.fit.fit_pypesto`; the `amici` environment). Every repeat is scored again with
  PhosKinTime's own objective (`final_objective`); the engine's cost differs from it by the PEtab constant. Repeats
  are written to `optimization/sbmlsim_runs/` as they finish, and a rerun into the same folder runs only the missing
  ones. Failed repeats are recorded in `optimization/multistart_summary.csv`.
- **Profile likelihood** (`profile_likelihood`, `profile_indices`; `phoskintime.networkmodel.uncertainty.profiles_sbmlsim`) first refits the
  data-only objective (prior off) from the fitted values and the best kept multistart solutions
  (`profiles/profile_reference.json`: f_ref, threshold, n_eff), then runs sbmlsim's profile likelihood from that
  reference, re-optimising the other parameters at every point. Deltas are relative to f_ref. Approximate threshold
  under the default data term (N6); exact likelihood-ratio threshold under `observation_model = "log_fc_gaussian"`.
- **Posterior** (`[networkmodel.posterior] method`; needs `observation_model = "log_fc_gaussian"`): `"laplace"` is
  sbmlsim's Laplace approximation at the MAP on ℓ = ln θ (`phoskintime.networkmodel.uncertainty.posterior_sbmlsim`); `"mcmc"` runs the
  Laplace step, then zeus ensemble slice sampling from it per protein (`phoskintime.networkmodel.uncertainty.posterior_zeus`,
  `[networkmodel.posterior.mcmc]`). Both use the fit's objective as the density, so the MAP, Laplace and MCMC
  describe one density (KNOWN_ISSUES V28).
- **Several experimental conditions** (`conditions`, issue #82): both engines fit the multi-condition PEtab problem
  (one conditions-table row per condition, every kinetic parameter shared). The outputs of one trajectory are then
  written per condition (`conditions/<id>/`, and a `condition` column in `model_trajectories.csv`). Profiles, the
  posterior and empirical Bayes run on the joint objective (the sum over the conditions); the sensitivity analysis,
  the time-resolved export and the exports after the run run per condition, each with the condition's own model;
  under `steady_state_all` each condition starts from its own rest point: the list is in
  [Metrics: a run over several conditions](../metrics.md#a-run-over-several-conditions-phoskintime-run).

Outputs are organized as:

```text
<run folder>/
  problem/petab_v1/, problem/petab_v2/
  model_spec/
  optimization/best_fit.csv
  optimization/multistart_summary.csv
  optimization/multistart_parameters.csv
  optimization/frechet_selection.csv
  optimization/sbmlsim_runs/
  profiles/profile_reference.json
  profiles/profile_likelihood_summary.csv
  plots/profile_likelihood/
  posterior/posterior_summary.csv
  posterior/posterior_samples.csv
  posterior/posterior_diagnostics.json
  mcmc/<protein>/posterior_summary.csv, laplace_vs_mcmc.csv, diagnostics.json, corner.png
```

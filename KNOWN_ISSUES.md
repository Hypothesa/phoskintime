# Known issues

The open scientific and correctness issues of PhosKinTime. Fixing one may change model results, so each fix needs the
owner's decision (CLAUDE.md, rule 1). Report a new issue here.

The entries come from the November 2026 audit and the review rounds that followed. The closed and fixed entries (133
of 146) were removed after v0.8.0. They are in this file as released in v0.8.0 (`git show v0.8.0:KNOWN_ISSUES.md`); a
code comment or a changelog line that cites an ID (N…, V…, D…, P…, X…) refers to that list.

Paths cited in the entries are those of their time: since v0.7.0 the library is under `phoskintime/` (modules `phoskintime.<name>`), and `config.toml` and the prior files are under `configs/`.

**Status markers**:

- **✔** verified: the cited lines were read, or the command was run, during the audit.
- **◐** reviewer-verified: a read-only sub-reviewer read the code, in some cases with an isolated reproduction. These have not been re-checked line by line.
- **?** suspected: plausible from reading, not demonstrated.

**Severity** is the expected impact on results or usability: H (high), M (medium), L (low).

File:line references point to the tree at the time of writing unless stated otherwise. IDs are the audit's finding numbers; gaps are numbers not listed here.

## Open at v0.8.0

Taken from the State columns on 2026-12-24 (not re-checked against the code).

| ID | Sev | Status | Location | Description | State |
|---|---|---|---|---|---|
| V74 | M | open (next step; clamped since 2026-12-22) | `models/*.toml`, `fit/posterior_objective.py` (`preset_start`), `fit/problem.py` (`build_problem`) | **The shipped start values are constants while the bounds follow the time grid, so they can disagree.** `A_i` starts at 1.0, and its upper bound is `B_i.upper` (from the mRNA grid's shortest step) times the mRNA data's `R_hi`: about 0.15 in the synthetic study of `tests/test_start_clamp.py` (mRNA grid 0, 30, ..., 240 min) and 0.929 in the second shared ecosystem study; `E_i` and `C_i` are clamped as well on some grids. Since 2026-12-22 (owner decision) a start outside its box is moved to the nearer edge, recorded in `metadata.json` `start_clamped`, the log and the bundle warning `start_values_clamped`, and reported by `study check`; nothing is refused. The multistart (LHS) never starts from theta_start, so an ordinary fit is unchanged (goldens, the 27 old-run rebuilds); `fit_once`, the PEtab export and empirical-Bayes pooling start there (tests/test_start_clamp.py). **Next step:** derive the starts from the design box, as `k_basal` now does (`value = "design_geomean"`); the other groups' starts are not changed in v0.7.2. |
| V76 | L | open (report; the parameterisation is owner-only) | `networkmodel/model/parameterisation.py` (`mode`) | **The parameterisation falls back to softplus without a word when the config cannot be imported.** `mode()` catches every exception from importing `run/config.py` and uses `softplus`. In a run the config is always importable, so this only matters for library use without a config; there a configured `linear` would not be read. Found in the 0.7.3 cleanup (ruff BLE001). **Fix (owner's decision):** catch only the import error and log the fallback, or refuse. |
| V77 | L | open (report; TF weights are owner-only) | `networkmodel/model/build_matrix.py` (`tf_edge_weights`), `data/tf_orphans.py` (`_tf_weights_and_scale`) | **A TF without a TF-level β row takes β = 1.0 without a word.** The TF weight of an edge is α × β, with β the TF-level row of TFOpt's "Beta Values" / `regulator_weights` (`component` null). TFOpt 0.3.2 fits TFs with phosphosites only and writes no TF-level row for them (only their site β, which sum to 1), so such a TF, if this run keeps it, takes β = 1.0. With the defaults the run drops it (no mRNA) and the TFOpt edge comparison (#107) refuses the bundle unless `allow_network_mismatch`; it matters when the TF is kept (e.g. driven by its sites). Asked by TFOpt 2026-12-22. **Fix (owner's decision):** what β such a TF takes, and whether it is recorded. |
| X11 | L | ✔ | `config/constants.py:148`; `protwise/models/diagram/helpers.py:120,166,223`; `protwise/sensitivity/analysis.py:277`; `config/logconf.py:89-115`; `networkmodel/*.py` module loggers (`setup_logger(log_dir=RESULTS_DIR)`) | protwise writes diagrams, sensitivity plots and logs to the hard-coded `results/<Model>_results` and `results/logs`, ignoring `--outdir`; networkmodel module loggers write to the configured `output_dir` (`results_ABL2_network_hybrid`) regardless of `--output-dir`. Two concurrent protwise runs collide there (graphviz `FileNotFoundError`, seen 2026-11-26). | Open. Fixed in f4340d8, 5cb76b6 (lazy, redirectable file logs; run-specific diagram/sensitivity folders; no default folders created at import). Verified with two concurrent B3 and B4 runs **v0.7.0, protwise removed:** the protwise parts (diagrams, sensitivity plots, `[ode]` paths) no longer apply; the networkmodel logging part stands as stated. **Checked against the code 2026-12-21 (v0.7.2): fixed for runs.** A run redirects the module file logs to its output folder (`runner.py`, `redirect_file_logs(args.output_dir, [RESULTS_DIR])`), a model without data to a temporary folder (`model/unfitted.py`), and importing the package creates no folder. Library calls outside a run still log to the configured `output_dir` (the module loggers' default). |
| D1-C6 | L | ✔ | `parameterisation.py`, `bayes._to_raw_jax`, the unit-box map | Three copies of the raw↔physical transform. | Partly fixed: the unit-box copy is removed with D1-C3; `bayes._to_raw_jax` and `experiment_design.to_raw` remain separate copies of `parameterisation.to_raw` (open, no behaviour difference). |
| D1-C7 | M | ✔ | `PosteriorObjective.build_networkmodel_posterior_context`, `sbml.rebuild_system_without_posterior_payload`, `rebuild_system_from_saved_exports`, `load_run_system` | Four routes to "the model of this run". | Partly fixed (item 3): the payload route and the config-based SBML rebuild are removed; every rebuild of the estimation problem is `networkmodel.problem.load_problem`. `load_run_system` (insights, temporal) and SBML's `rebuild_system_from_saved_exports` (verified against the saved exports) remain (open; they rebuild the fitted System, not the objective). |

Contracts (checked 2026-12-22): the published bundle 1.6 schema allows `study`, `removed_parameters` and `network_storage` without describing them; phoskintime-vis 0.6.0 reads schemas 1.0–1.7 (docs/ecosystem/VIS_PROPOSAL.md, done); Sites on numbered isoforms, including ACC-1, get ptmweave's status isoform and are left out and listed. Mapping them to the canonical sequence is ptmweave issue #12.

## Applies to KinOpt/TFOpt

The `kinopt/` and `tfopt/` packages were removed from this repository. They now live in separate repositories:

- KinOpt: https://github.com/bibymaths/KinOpt
- TFOpt: repository not yet public.

The findings below were made on the code as it was in this repository. **Their file:line references refer to commit `6eb04fa` of this repository**, the last commit that contains `kinopt/` and `tfopt/`. They have not been checked against the standalone repositories.

| ID | Sev | Status | Location (at `6eb04fa`) | Description | State |
|---|---|---|---|---|---|
| K1 | H | ✔ | `kinopt/local/optcon/construct.py:77,128,150,191-197`; `kinopt/local/objfn/minfn.py:46,139` | The K rows are built in first-appearance kinase order, while the β offsets assume sorted kinase order. When `input2` is not already in sorted kinase order, β is applied to a different kinase's time series. | Not fixed Confirmed in the shipped workbook `data/kinopt_results.xlsx` (PhosKinTime N38). Fixed upstream in KinOpt 0.11.0 (verified in PhosKinTime: own pairing 36/36, max error 2.78e-15). |
| K3 | H | ✔ | `kinopt/local/optcon/construct.py:95-104`; evol `kinopt/evol/optcon/construct.py:193-197` ◐ | With `estimate_missing_kinases = true`, the first kinase missing from `input1` raises `UnboundLocalError` (`synthetic_ts` is never assigned). The evol variant substitutes zeros. | Not fixed |
| K4 | M | ◐ | `kinopt/local/optcon/construct.py:42-45`; evol `kinopt/evol/optcon/construct.py:124-127` | An `input2` site missing from `input1` reuses the previous site's time series. Duplicate sites may make numba index out of bounds (?). | Not fixed |
| K5 | M | ◐ | `kinopt/local/opt/optrun.py:116-122`; `tfopt/local/opt/optrun.py:68-87` | SciPy 1.17 SLSQP results have no constraint-violation field, so multistart reports cv = 0 for every start and selects by `fun` alone. | Not fixed |
| K6 | M | ◐ | `kinopt/local/optcon/construct.py:227-230`; `tfopt/local/utils/params.py:47,59`; `kinopt/local/__main__.py:118`; `kinopt/evol/opt/optrun.py:61-66` | The multistart base point uses the unseeded global `np.random` despite `base_seed`; `kinopt.evol` passes no pymoo seed. | Not fixed |
| K7 | M | ◐ | `kinopt/local/objfn/minfn.py:72` vs `:104-167`; `tfopt/local/objfn/minfn.py:66` vs `:97-134` | The objectives clip predictions at 0; the exported "Estimated", residual and R² outputs are unclipped. | Not fixed |
| K10 | L | ◐ | `kinopt/local/utils/iodata.py:46`; evol `kinopt/evol/optcon/construct.py:71` | `set(full_hgnc_df['GeneID'][1:])` skips the first `input1` row. | Not fixed |
| K11 | L | ◐ (?) | `kinopt/local/optcon/construct.py:254` | The weighted loss uses 1/(Var_t + 1e-8), so a near-constant time column (e.g. fold change at t0) gets a weight of about 1e8. | Not fixed |
| K12 | L | ◐ | `kinopt/local/objfn/minfn.py:5,103` | `fastmath=True` on the objectives makes NaN handling unreliable. | Not fixed |
| T1 | H | ✔ | `tfopt/local/utils/iodata.py:89-94`; evol `tfopt/evol/utils/iodata.py:45-50` | TF protein-level rows are dropped and the first phosphosite is used as the protein series. | Not fixed |
| T2 | H | ✔ | `tfopt/local/optcon/construct.py:146-149`; evol `tfopt/evol/objfn/minfn.py:35` ◐ | The α sum-to-1 constraint includes padded regulator slots, so genes with fewer than `n_reg` regulators are effectively constrained by α ≤ 1. | Not fixed |
| T3 | H | ◐ | `tfopt/evol/utils/iodata.py:47`; `tfopt/evol/optcon/construct.py:49,69` | tfopt.evol slices `[:T]` and fits MS times 0–16 min against RNA times 4–960 min; the local variant slices `[5:]`. | Not fixed |
| T4 | M | ◐ | `tfopt/evol/objfn/minfn.py:473,512` | `pool.apply_async` results are never `.get()`; if a worker raises, fitness stays as uninitialised `np.empty` memory. | Not fixed |
| T5 | M | ◐ | kinopt NSGA and tfopt evol variants (several files) | The evol variants optimise the constraints as objectives and select by weighted sum, so Σα and Σβ need not equal 1. kinopt "DE" is a GA with ±1e-10 inequality pairs. | Not fixed |
| T6 | M | ? | TFOpt result `data/tfopt_results.xlsx` (found in PhosKinTime, S6; no file:line in TFOpt) | **12 of 16 `Estimated` targets are not reproduced from α, β and the input data** (tolerance 1e-9). Model tested: mRNA(t) = Σ_TF α·Σ_j β(TF,j)·X_(TF,j)(t), with the TF-level term = the TF's mRNA from input3 and site terms = input1 site rows (first or last 9 of the 14 columns). Reproduced exactly: CLK3, ABL2, EPHA2, GRK2. ERBB2 is off by 1.5e-6, explained by its 1.6e-6 α on TFs with site terms. Four more carry α on TFs with site terms, so the site series used may differ: GRK5 (error 0.14), EGFR (0.13–0.14), MAPK1 (0.11–0.13), MAP2K2 (0.03). Cause unknown for 7 with no α on TFs with site terms: GSK3A 0.134, MAPK3 0.272, LYN 0.101, MET 0.0015, MAPK14 0.144, ROCK1 0.139, PRKCA 0.060. No estimate equals another entity's input3 row (1e-12). Orderings tested without success: TFs in first-appearance order of input4 or of the α sheet. Reproduce with `.mx/tools/kinopt_tfopt_reconstruct.py`. | Suspect until explained (DECISIONS_N38 1d); the owner investigates in the TFOpt repository. If it is a bug, the corrected workbook enters NV2. **v0.7.0 (final phase step 0):** TFOpt 0.2.0 (PyPI; workbook sha256 72292350…) reconstructs 16/16 targets in its own bundle check (max 6.66e-16): its model uses the TF's protein row when present, else its mRNA (Beta Values gains a Source column). The PhosKinTime reconstruction tool tests the pre-0.2.0 model, so its 2/16 does not apply to 0.2.0 workbooks. |

Related documentation statements (at `6eb04fa`): `kinopt/README.md:88` and `tfopt/README.md:70` give β ∈ [−2, 2] while code and config use [−4, 4] ◐; `tfopt/README.md:82` documents a multiplicative form while the code is additive ◐; `tfopt/README.md:64` states Σα = 1 per gene (see T2) ◐.

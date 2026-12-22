# Round 4 records (N18, N33, V29)

The owner's round-4 review (2026-12-21) asked for the numbers behind the N18, N33 and V29 decisions as small CSVs,
each with how to reproduce it. The narrative is in the round-4 section of
[the no-hardcoding log](../no-hardcoding-log.md) and in `KNOWN_ISSUES.md`.

These are reference-dataset results (B4–B6: the ABL2 subnetwork of the TNBC data, mRNA first measured at 4 min).
They are regression evidence for the decisions, not defaults: the engine takes none of these values.

| file | decision | what it holds |
|---|---|---|
| `n18_terms.csv` | N18 | the objective terms (mRNA, protein, phospho, prior, total) and the converged starts of B4–B6 under the three starts: `data`, `rest` (`per_layer`) and `fitr0` (fitted R(0)) |
| `n18_r0_per_gene.csv` | N18 | per gene: the R(0) each run used, the mRNA steady state at the same fitted θ, their ratio. Unit: model amount, dimensionless (data scaled to the first measured time) |
| `n33_pooling.csv` | N33 | the empirical-Bayes pooling of c_k on B5: plain EM against SQUAREM, at the default tolerance 1e-3 and at 1e-4 |
| `n33_ck_profiles_B5.csv` | N33 | the profile intervals of the six c_k of B5 |
| `v29_runs.csv` | V29 | the TFs without data under the old start, the prior-file start and the measured-rate prior |

## Reading the N18 per-gene table

`R0_used` is the mRNA amount the solve starts from. `R_steady_at_theta_hat` is where the same fitted model would
come to rest under the pre-stimulus input.

- In `data`, R(0) = 1 by construction (the first measurement, scaled to 1). The model's own rest point at θ̂ is
  about 11 % away from it (ratios about 0.89 and 1.12). So the data start is not a rest point of the fitted model.
- In `rest` (`per_layer`), R(0) equals the steady state (ratio 1). Forcing the start to the rest point moves θ̂, and
  the fit is worse.
- In `fitr0`, the fitted R(0) comes back at about 1.00. The data want the start at the 4-min value, not at the rest
  point.

This is why 0.99–1.00 and "the steady-state start fits worse" agree. Fitted R(0) frees the start from the rest point,
and the data then put it where the first measurement is. The TFs' rows (R(0) = 1, steady state about 20) are unused:
a TF's mRNA is an input.

**Decision (owner, 2026-12-22; KNOWN_ISSUES N18 closed):** R(0) comes from the steady state (`per_layer`, the
default). Fitted R(0) stays opt-in and is never a default, for this dataset too. The numbers above are the record
the decision was made on.

## Reading the N33 table

At tolerance 1e-3 plain EM (25 iterations) and SQUAREM (12) stop at different μ (−2.27 against −1.48) with the same
τ (about 2.95). Their final totals differ by about 0.1 % relative. Tightened to 1e-4:

- plain EM converges in 58 iterations at μ −2.2635, τ 2.9643, total 0.0321559;
- SQUAREM does not converge in 100 iterations. It stays at μ −1.482, τ 2.946, total 0.0321294, with μ still changing
  by about 1e-3 per iteration.

Tightening the stopping rule does not bring them together. The objective is nearly constant along μ, so this is a
flat ridge, consistent with the flat c_k profiles in `n33_ck_profiles_B5.csv`. Pooling stays `"none"` (owner
decision).

## Reproducing

The runs use the unpublished reference data, so the inputs are not in the repository. With the data in place:

1. Write each run's config from `configs/config.toml` with `reproduce/make_conf.py`:

   ```bash
   python docs/Documentation/decisions/round4/reproduce/make_conf.py conf/<run>.toml runs/<run> \
       kinase_net='"<ABL2 input2.csv>"' tf_net='"<ABL2 input4.csv>"' ms='"<input1 with named times>"' \
       rna='"<input3 with named times>"' cores=4 <the run's settings below>
   pixi run phoskintime run --conf conf/<run>.toml [flags below]
   ```

   The data files were converted with `phoskintime convert-times` (`--grid protein` and `--grid rna`;
   `--check` confirms the values are unchanged).

2. The run's settings, beyond the config's own (B4 distributive, B5 sequential, B6 combinatorial:
   `default_model` in `[networkmodel.models]`):

   | run | settings |
   |---|---|
   | `B<n>_data` | `initial_condition_policy='"data"'` |
   | `B<n>_rest` | none (`per_layer`) |
   | `B<n>_fitr0` | `mechanism='"<family>_fitted_r0.toml"'` (in `reproduce/`: the family file with the `Rstart` group of `models/examples/fitted_mrna_start.toml`) |
   | `B<n>_v29_old` | `initial_condition_policy='"data"'`, `profile_likelihood=true`, `profile_indices='"2,3,4,7,8,9,12,13,14,17,18,19"'` |
   | `B<n>_v29_file`, `B<n>_v29_measured` | `profile_likelihood=true`, the same `profile_indices`; `file` and `measured` are the V29 prior variants (no-hardcoding log, V29) |
   | `B5_ck_profiles` | `profile_likelihood=true`, `profile_indices='"25,26,27,28,29,30"'` |
   | `B5_ck_squarem`, `B5_ck_plain` | `prior_file` with `pooling = "empirical_bayes"` (`configs/priors_lognormal.toml` with that one line changed); flag `--empirical-bayes-acceleration squarem` or `none` |
   | `B5_ck_*_tol1e-4` | as above, plus `--empirical-bayes-tol 1e-4 --empirical-bayes-max-iter 100` |

3. The tables:
   - `n18_terms.csv`, `v29_runs.csv`: the `objective_terms` of each run's `metadata.json` and the converged count of
     `optimization/multistart_summary.csv`.
   - `n18_r0_per_gene.csv`: `pixi run python docs/Documentation/decisions/round4/reproduce/r0_table.py runs B4,B5,B6 header`.
   - `n33_pooling.csv`: `metadata.json` `pooling` (`iterations`, `converged`, the last `history` entry's `mu`,
     `tau`, `objective`; `none_objective`) and the best `final_objective` of the multistart summary.
   - `n33_ck_profiles_B5.csv`: `profiles/` of `B5_ck_profiles`.

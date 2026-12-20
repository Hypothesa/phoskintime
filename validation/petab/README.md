# PEtab / pyPESTO / AMICI validation environment

Separate pixi environment (own `pixi.toml` and `pixi.lock`) for the independent PEtab cross-check of PhosKinTime
(T1.5, next phase). Approved by the owner (Phase MX DECISIONS_M2, "Dependencies"); the repository's main
`pixi.toml` / `pixi.lock` are not touched.

```bash
pixi install --manifest-path validation/petab/pixi.toml      # AMICI builds its C++ extension (compilers, SWIG,
pixi run --manifest-path validation/petab/pixi.toml smoke    # CBLAS from conda-forge)
```

AMICI, pyPESTO and PEtab are not on conda-forge for this platform/version set; they come from PyPI, pinned below
to the versions of the main environment's `amici` feature (repository `pixi.toml`, `[feature.amici]`) and its
python-libsbml. As there, conda's `binutils` is installed on linux-64: CMake takes `ar` and `ranlib` from the
compiler's folder before the system's, and a machine whose `/usr/bin/ranlib` does not run cannot build AMICI models
otherwise (amici 1.2.0 failed there too).

| package | version | licence (from the installed package metadata / LICENSE file) |
|---|---|---|
| amici | 1.3.0 | BSD-3-Clause AND LGPL-2.1-or-later (bundled SUNDIALS/SuiteSparse parts) |
| pypesto | 0.8.0 | BSD-style (LICENSE, © 2018 Jan Hasenauer) |
| petab | 0.11.0 | MIT |
| fides | 0.8.2 | BSD-3-Clause |
| python-libsbml | 5.22.0 | LGPL |
| sbmlmath (amici's SBML math parser) | 0.6.0 | BSD-3-Clause |
| numpy / scipy / pandas | 2.5.5 / 1.18.1 / 3.1.1 | BSD-3-Clause (numpy: plus 0BSD, MIT, Zlib, CC0-1.0) |
| binutils (conda, build tool only) | 2.46.1 | GPL-3.0-only |

Python 3.12.16, kept (amici 1.3.0 requires Python ≥ 3.12). PEtab 0.11, as 0.10, serves the v1 format from
`petab.v1`; AMICI 1.x imports PEtab v1 problems with `amici.importers.petab.v1.import_petab_problem` and simulates
with `amici.sim.sundials.petab.v1.simulate_petab`. Neither script needed a change for amici 1.3.0 or petab 0.11.0.

## Smoke test (2026-12-20, `smoke_test.py` → `smoke_test_result.json`)
Toy SBML model A → B (k1·A), observable B, synthetic data from k1 = 0.3: PEtab lint clean; AMICI compiled and
simulated it (status 0; max |y − analytic| = 1.2e-8); pyPESTO (one ScipyOptimizer start, PEtab importer) recovered
k1 = 0.30000000151 (f = −12.4608, equal to AMICI's log-likelihood at the truth). Result: ok. The same numbers as
with amici 1.2.0 / petab 0.10.0 / python-libsbml 5.21.2 (2026-11-28): status, max |y − analytic|
(1.2071007970959613e-08), log-likelihood and f agree to every digit; k1 differs in the 10th digit (0.30000000155
then), from pyPESTO's random start.

This environment is not used by PhosKinTime's workflows; it holds only the cross-check tooling.

## VAL: cross-check of a PhosKinTime run (final phase)

```bash
# 1. in the PhosKinTime environment: export a finished run (every model family; model_spec/ needed)
pixi run phoskintime export petab --run <run folder> --out <abs. path>/petab_<run>
# 2. in this environment: AMICI forward check first, then the optimum (pyPESTO starts) and profiles
pixi run --manifest-path validation/petab/pixi.toml compare --problem <abs. path>/petab_<run>/problem.yaml \
    [--starts 20] [--profile-parameters "C_i[MAPK3],c_k[MAPK8]" --labels <milestone labels csv>]
```

The exporter checks the written SBML against its reaction plan and every observable formula
against PhosKinTime's own predictions at θ̂ before writing. `compare_amici.py` writes `amici_comparison.json/.md` next to
the problem: (1) the simulated observables against `phoskintime_reference.tsv` (pass ≤ 1e-6 relative; AMICI at
rtol = atol = 1e-12 by default, since at 1e-8 its own integration error reaches ~3e-6), (2) AMICI's −log likelihood at
θ̂ minus the predicted constant against PhosKinTime's data term, (3) pyPESTO's best optimum against pyPESTO's own
objective at PhosKinTime's θ̂ (pyPESTO adds the PEtab priors as normalised log-densities, so its objective is not
PhosKinTime's objective plus a constant; pass when pyPESTO finds no point lower than θ̂ by more than `--objective-tol`), (4) pyPESTO profile intervals against PhosKinTime's milestone labels. Use absolute paths: the
task runs in this folder.

Cross-check of the synthetic example run (2026-12-20; `phoskintime example <dir> --n-starts 2`, its run, the export,
then `compare --starts 4 --profile-parameters "c_k[K1],A_i[A]"`), amici 1.2.0 and 1.3.0 on copies of the same
export: the forward check (max relative difference 1.02e-7, tolerance 1e-6) and the objective at θ̂ (AMICI −llh −
constant 0.07415555049 against PhosKinTime's data term 0.07415554556, difference 4.9e-9) are identical to every digit
in both; pyPESTO at θ̂ is 491.787252939285 in both, and neither found a lower point (best of 4 starts 491.78725336
and 491.79232749: the starts are random); both profiles are flat to their bounds in both versions.

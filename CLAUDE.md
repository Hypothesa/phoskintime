# CLAUDE.md

Guidance for contributors and coding agents working in this repository.

## Layout

The library is the package `phoskintime/` at the repository root (no `src/`).

- `phoskintime/common/` – shared code: result-directory contract (`results.py`), KinOpt/TFOpt file contract (`external_results.py`), Fréchet distance, table/LaTeX utilities.
- `phoskintime/config/` – the `phoskintime` command line (`cli.py`, typer: `example`, `validate`, `run`, `bundle`, `analyze`, `export`, `app`, `study`, `clean`), logging setup.
- `phoskintime/config_loader.py` – networkmodel config loader.
- `configs/` – `config.toml`, the single config file for all workflows, and the prior files (`priors_*.toml`).
- `phoskintime/study/` – study folders (`phoskintime study init|check|run`): config, mechanism, one data file and a
  network in one folder give one run. PhosKinTime ships no dataset (owner decision 2026-12-23).
- `models/` – mechanism files: the reactions and rate laws of each model family
  (`phoskintime/networkmodel/model/mechanism.py`).
- `phoskintime/networkmodel/` – global network model: SBML model, PEtab fit (sbmlsim, pyPESTO), profiles, posterior
  (`pixi run phoskintime run`), in subpackages by what they do:
    - `data/` – reading an input set: the readers (`io.py`), the one loader and its manifest (`dataset.py`), the
      experimental conditions (`conditions.py`), baselines, orphan TFs, and the arrays the objective reads (`cache.py`).
    - `model/` – the `System` itself (`network.py`), the model families and their mechanisms, the weight matrices,
      the kinase drive, the initial state and the parameter layout.
    - `fit/` – the estimation problem (`problem.py`), the objective (`objective_np.py`), the two engines
      (`fit_sbmlsim.py`, `fit_pypesto.py`), the prior and the noise model.
    - `uncertainty/` – profiles, posterior samples, empirical Bayes, sensitivity, the steady state and the designs.
    - `sim/` – simulating a fitted model, and the in-silico experiments (`phoskintime simulate`).
    - `run/` – the run (`runner.py`), its settings (`config.py`, `options.py`), the library interface (`api.py`),
      the example project (`example.py`) and the result files it writes.
  Beside them: post-run analyses (`analysis/`, `phoskintime analyze`), SBML/PEtab exports (`exchange/`,
  `phoskintime export`) and the app (`app/`, `phoskintime app`: the Experiment Explorer and the web app of a finished run).
- `phoskintime/networkpruning/` – network pruning.
- `phoskintime/common/bundle/` – the run bundle (`phoskintime bundle`); its contract is published to
  `contracts/phoskintime/` by `pixi run build-contract` (never edit the published copies by hand).
- `tools/` – developer tools (`build_contract.py`, `build_brand.py`, `build_tutorials.py`, `check_release.py`, `cbc_dec_26.py`);
  `install_sbml2latex.sh` builds SBML2LaTeX (GPL-3.0, external, never vendored) into the user cache for the app's formulas.
- `rust/cpdust/` – the Explorer's changepoint detector; its WebAssembly build is `phoskintime/networkmodel/app/static/cpdust.wasm`
  (rebuild with the commands in its `Cargo.toml`).
- `notebooks/` – the tutorial notebooks `NN_*.ipynb` (00–14), rendered into the docs by `tools/build_tutorials.py`.
- `tests/` – pytest suite.
- `docs/` – documentation sources (zensical, configured by `zensical.toml`).

`data/`, `processing/` and `results*/` are git-ignored; raw data is not in the repository.

## Import convention

- Import library code through the package: `phoskintime.networkmodel`, `phoskintime.networkpruning`,
  `phoskintime.config`, `phoskintime.config_loader`, `phoskintime.common`, `phoskintime.study`.
- Never use the former top-level names (`networkmodel`, `config`, ...), never set `PYTHONPATH=.:..`, and never depend on
  the checkout folder's name.
- pixi puts the repository root on the path: `[activation.env] PYTHONPATH = "$PIXI_PROJECT_ROOT"`
  in `pixi.toml`. This applies to `pixi run`, `pixi shell` and `.envrc` (direnv).
- Modules do not manipulate `sys.path`; run them through pixi.
- Notebooks are the exception: their setup cell keeps `sys.path.insert(0, str(REPO_ROOT))`,
  because a Jupyter kernel started outside pixi does not get the activation environment.

## Commands

| Task | Command |
|---|---|
| Unit tests | `pixi run -e dev test` |
| Tests with coverage | `pixi run -e dev test-cov` |
| Tests in parallel (as CI) | `pixi run -e dev test-cov -n 4 --dist loadfile --timeout 900` |
| Notebook tests (executes notebooks) | `pixi run -e dev test-notebooks` |
| Import smoke test | `pixi run check-import` |
| Build docs | `pixi run -e docs docs-build` |
| Serve docs locally | `pixi run -e docs docs-serve` |
| CLI | `pixi run phoskintime --help` |
| App | `pixi run app` |
| Run bundle | `pixi run phoskintime bundle create|verify|inspect ...` |

pytest configuration lives in `pyproject.toml`. `pixi.toml` is the environment manifest;
`pyproject.toml` holds project metadata and tool configuration only.

The protein-wise model (`protwise`) and the `model` / `all` commands were removed in v0.7.0 (owner decision,
2026-11-30). The TNBC preprocessing (`prep`, `phoskintime/processing/`) was removed in v0.7.4. KinOpt and TFOpt are not run here.

## Hard rules

1. **Scientific code is owner-only.** Do not change numerical or scientific code, ODE
   right-hand sides, objectives/loss functions, likelihoods or priors, bounds, state or
   parameter order, units, tolerances, dtypes, random seeds, or any value in `configs/config.toml`
   without the owner's explicit approval. Report the issue instead (see `KNOWN_ISSUES.md`).
2. **Never edit `CITATION.cff` or `LICENSE`.**
3. **KinOpt and TFOpt are external.** Do not add their code back, import them, or install
   them here. PhosKinTime's only interface to them is the result-workbook file contract in
   `phoskintime/common/external_results.py`; change it only together with the External tools page.
4. **No history rewrites**, force-pushes or tag changes.
5. **Do not run full workflows on real data in automated sessions** (prep, model,
   networkmodel, the analyses, or notebook execution). Unit tests and static checks are fine.
6. Do not move a file and edit its content in the same commit.

CI (`.github/workflows/tests.yml`) runs on pushes to `main` and on pull requests. Pushes to
the `develop` branch do not trigger it, so run the tests locally before pushing there. The documentation deploys
from `main` (`deploy-docs.yml`): bring a release from `develop` into `main` to publish it.

## Pointers

- `KNOWN_ISSUES.md` (repository root) – known issues, including scientific ones that need
  the owner's decision, and a section "Applies to KinOpt/TFOpt".
- `docs/Documentation/external_tools.md` – the External tools page: KinOpt/TFOpt file
  contract, config keys, errors.
- `docs/result_directory_contract.md` – layout of workflow result directories.
- `CONTRIBUTING.md` – contribution workflow.

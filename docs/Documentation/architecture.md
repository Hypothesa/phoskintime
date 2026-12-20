# Architecture and Data Flow

This page describes the high-level architecture of PhosKinTime and how data flows through the
pipeline from raw experimental inputs to final outputs.

---

## Modeling stack

PhosKinTime has one model, the global network model. (The per-protein `protwise` workflow was removed in v0.7.0.)
KinOpt and TFOpt are separate tools; their result workbooks are inputs to the network model; see
[External tools](external_tools.md).

### Global (network-scale) workflow

Solves a coupled ODE system spanning all genes, proteins, and kinases simultaneously. Calibrated
against multi-omics time series (protein, mRNA, phospho). The reactions come from a mechanism file
([Mechanism files](mechanisms.md)); from it and the network PhosKinTime builds an SBML model, which libroadrunner
solves for every evaluation. The fit is a PEtab problem of that model, fitted by sbmlsim (default) or by AMICI and
pyPESTO; profiles, the Laplace posterior and empirical Bayes run in sbmlsim, and MCMC in zeus. The objective is
mode-aware and includes only the available mRNA, protein and phospho observations.

The mechanism file (format `phoskintime-mechanism/2`) declares what used to be switches in the code: the forms a
protein takes (`[forms]`: which states the SBML model has and how the observables sum them), the parameter table
(`[[parameters]]`: groups, entities, SBML ids, units, tags, bounds) and the inputs (`[[inputs]]`: the kinase drive as
a prescribed function of time). No module branches on the family name.

Without data, the same file, a network with its weights and a value for every parameter give the SBML model
(`phoskintime build`, `phoskintime.networkmodel.model.unfitted`): it simulates, has steady states and sensitivities,
and makes a bundle (`fitted: false`, no observations). The fit and what follows it (profiles, posterior, empirical
Bayes, identifiability labels, goodness of fit) refuse a problem without observations (`fit.problem.NoDataError`).

Packages involved (all in `phoskintime/`): `processing`, `networkmodel`, `networkpruning`, `common` (including `common/frechet`).

---

## Data Flow Diagram

```mermaid
flowchart TD
    A["Raw Input Data\n(MS_Gaussian, CollecTRI,\nRout_LimmaTable, input2)"]

    subgraph prep ["Preprocessing (phoskintime/processing/)"]
        B["cleanup.py\n• data cleaning\n• proteomics transform\n• error propagation"]
        C["map.py\n• TF-mRNA mapping\n• kinase-phospho mapping\n• Cytoscape export"]
    end

    D["KinOpt / TFOpt result workbooks\n(external tools, read via\nphoskintime/common/external_results.py)"]

    subgraph global_wf ["Global Network Workflow"]
        H["phoskintime/networkmodel/run/runner.py\n• data loading\n• topology assembly\n• orchestration"]
        R["models/*.toml, phoskintime/networkmodel/model/mechanism.py\n• reactions and rate laws"]
        S["phoskintime/networkmodel/exchange/sbml.py, sim/simulate_sbml.py\n• the run's SBML model\n• libroadrunner (CVODE)"]
        P["phoskintime/networkmodel/fit/problem.py, objective_np.py\n• one problem definition (objective, bounds, prior, noise)\n• model_spec/ written once; every rebuild"]
        I["phoskintime/networkmodel/exchange/petab.py\n• the PEtab problem"]
        J["phoskintime/networkmodel/fit/fit_sbmlsim.py, fit_pypesto.py\n• multistart fit (sbmlsim or AMICI + pyPESTO)"]
        K["phoskintime/networkmodel/uncertainty/profiles_sbmlsim.py\n• profile likelihoods"]
        Q["phoskintime/networkmodel/uncertainty/posterior_sbmlsim.py, posterior_zeus.py\n• Laplace posterior, MCMC (zeus)"]
        L["phoskintime/networkmodel/uncertainty/sensitivity.py\n• trajectory-based perturbation"]
        N["phoskintime/networkmodel/run/export.py, phoskintime/common/bundle\n• tables and plots\n• run bundle (.pkt.zip) for phoskintime-vis"]
    end

    subgraph scripts_box ["Post-run analyses (phoskintime/networkmodel/analysis, phoskintime analyze)"]
        M["summary, profiles, design\ninsights, temporal\ncounts, similarity, subnetworks"]
    end

    A --> prep
    prep --> D
    prep --> H
    D --> H
    R --> S
    H --> S
    S --> P
    P --> I
    I --> J
    P --> K
    P --> Q
    H --> L
    H --> N
    N --> M
```

---

## Key Package Roles

| Package | Role |
|---|---|
| `phoskintime/processing/` | Raw data cleaning and network mapping |
| `models/` | Mechanism files: the reactions and rate laws of each model family |
| `phoskintime/networkmodel/` | Network-scale coupled ODE model: SBML model, PEtab problem, fit, profiles, posterior |
| `phoskintime/networkmodel/data/` | Reading an input set: readers, the one loader and its manifest, conditions, baselines, the objective's prepared arrays |
| `phoskintime/networkmodel/model/` | The `System`: topology, model families and mechanisms, weight matrices, kinase drive, initial state, parameter layout |
| `phoskintime/networkmodel/fit/` | The estimation problem, the objective, the two fit engines, the prior and the noise model |
| `phoskintime/networkmodel/uncertainty/` | Profiles, posterior samples, empirical Bayes, sensitivity, steady state, experiment designs |
| `phoskintime/networkmodel/sim/` | Simulating a fitted model and the in-silico experiments (`phoskintime simulate`) |
| `phoskintime/networkmodel/run/` | The run, its settings, the library interface, the example project and the files it writes |
| `phoskintime/networkpruning/` | Network preprocessing and pruning helpers |
| `phoskintime/common/frechet/` | Discrete Fréchet distance metric (Numba JIT) |
| `phoskintime/common/` | Shared helpers: result-directory provenance (`results.py`), the KinOpt/TFOpt result-file contract (`external_results.py`), utilities (`utils/`) |
| `phoskintime/config/` | CLI, constants, logging, shared configuration helpers |
| `phoskintime/config_loader.py` | Loader of `configs/config.toml` (or a project's `config.toml`; LRU-cached) |
| `phoskintime/networkmodel/analysis/`, `phoskintime/networkmodel/exchange/` | Post-run analyses (`phoskintime analyze`) and SBML/PEtab exports (`phoskintime export`) |
| `phoskintime/networkmodel/app/` | The app (`phoskintime app`): the Experiment Explorer and the web app of a finished run |


---

## Which tool for which goal

| Goal | Use |
|---|---|
| Fit kinase → phosphosite contributions | External KinOpt tool ([External tools](external_tools.md)) |
| Fit TF → mRNA regulation | External TFOpt tool ([External tools](external_tools.md)) |
| System-level network simulation | `networkmodel` (requires KinOpt/TFOpt result workbooks) |
| Sensitivity of global coupled model parameters | `phoskintime/networkmodel/uncertainty/sensitivity.py` |
| Plots and interactive exploration of a run | [PhosKinTime-Vis](https://biovisforge.github.io/phoskintime-vis/) (reads the run bundle) |

---

## Directory Structure Summary

```
<repository>/
├── phoskintime/            The library package
│   ├── config/             CLI, constants, logging setup
│   ├── config_loader.py    Shared config.toml loader
│   ├── processing/         Data preprocessing and mapping
│   ├── networkmodel/       Global coupled ODE pipeline
│   │   ├── data/           Reading an input set (readers, manifest, conditions, baselines)
│   │   ├── model/          The System: topology, mechanisms, drive, parameter layout
│   │   ├── fit/            Problem, objective, fit engines, prior, noise model
│   │   ├── uncertainty/    Profiles, posterior, empirical Bayes, sensitivity, designs
│   │   ├── sim/            Simulating a fitted model, in-silico experiments
│   │   ├── run/            The run, its settings, the library interface, its outputs
│   │   ├── analysis/       Post-run analyses (phoskintime analyze)
│   │   ├── exchange/       SBML, PEtab, SBGN, CellML, SED-ML, COMBINE archives
│   │   └── app/            The app: Explorer, web app (phoskintime app)
│   ├── networkpruning/     Network preprocessing and pruning
│   └── common/             Shared helpers (Fréchet distance, result provenance, external result-file contract)
├── configs/                config.toml and the prior files
├── models/                 Mechanism files (reactions and rate laws)
├── contracts/              Published run-bundle contract
├── tools/                  Developer tools (contract, brand, tutorials, release checks)
├── notebooks/              Tutorial notebooks
├── tests/                  Test suite
└── docs/                   Documentation sources
```

See also [Repository layout](../repository/layout.md).

---

## Technical Debt Notes

- **Configuration overlap**: `phoskintime/config_loader.py` and `phoskintime/networkmodel/run/config.py` both expose sections of
  `config.toml`. `phoskintime/networkmodel/run/config.py` reads the file through `phoskintime.config_loader.load_config_toml()`
  but keeps its own module-level constants.

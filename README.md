<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/phoskintime/develop/docs/assets/brand/wordmark-dark.svg">
    <img alt="PhosKinTime: signalling and gene-regulation network dynamics" src="https://raw.githubusercontent.com/bibymaths/phoskintime/develop/docs/assets/brand/wordmark-light.svg" width="580">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/bibymaths/phoskintime/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/bibymaths/phoskintime?sort=semver&include_prereleases&color=1f2a44"></a>
  <a href="https://github.com/bibymaths/phoskintime/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/bibymaths/phoskintime/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/bibymaths/phoskintime/actions/workflows/tests.yml"><img alt="Coverage" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/bibymaths/phoskintime/main/docs/assets/badges/coverage.json"></a>
  <a href="https://bibymaths.github.io/phoskintime/"><img alt="Documentation" src="https://github.com/bibymaths/phoskintime/actions/workflows/deploy-docs.yml/badge.svg?branch=main"></a>
  <a href="https://doi.org/10.5281/zenodo.15334702"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.15334702.svg"></a>
  <a href="https://github.com/bibymaths/phoskintime/blob/develop/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-c4692f"></a>
  <br>
  <a href="https://www.python.org/"><img alt="Python 3.14" src="https://img.shields.io/badge/python-3.14-3a8fd6"></a>
  <a href="https://pixi.sh"><img alt="Pixi" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json"></a>
  <a href="https://bibymaths.github.io/phoskintime/Documentation/standards.html"><img alt="SBML Level 3" src="https://img.shields.io/badge/SBML-Level%203-2ec4b6"></a>
  <a href="https://bibymaths.github.io/phoskintime/Documentation/standards.html"><img alt="PEtab v1 and v2" src="https://img.shields.io/badge/PEtab-v1%20%7C%20v2-2ec4b6"></a>
  <a href="https://bibymaths.github.io/phoskintime/Documentation/standards.html"><img alt="COMBINE archive" src="https://img.shields.io/badge/COMBINE-OMEX-2ec4b6"></a>
</p>

# PhosKinTime

**One mechanistic network model for phosphoproteomics, proteomics and transcriptomics time series.** Kinases drive the
phosphorylation of their substrate sites, transcription factors regulate the mRNA of their targets, and both layers are
one coupled ODE system, written as SBML and fitted as a PEtab problem.

**[Documentation](https://bibymaths.github.io/phoskintime/)** ·
[Tutorials](https://bibymaths.github.io/phoskintime/tutorials/index.html) ·
[API reference](https://bibymaths.github.io/phoskintime/reference.html) ·
[Changelog](https://github.com/bibymaths/phoskintime/blob/develop/CHANGELOG.md) ·
[Known issues](https://github.com/bibymaths/phoskintime/blob/develop/KNOWN_ISSUES.md) ·
[Roadmap](https://github.com/bibymaths/phoskintime/blob/develop/ROADMAP.md) ·
[Cite](https://github.com/bibymaths/phoskintime/blob/develop/CITATION.cff)

> [!IMPORTANT]
> **Under active development.** PhosKinTime is being fixed, tested and validated. Interfaces, configuration defaults
> and results may change between releases, and results of earlier versions may not be reproducible with the current
> defaults. Open issues are in [KNOWN_ISSUES.md](https://github.com/bibymaths/phoskintime/blob/develop/KNOWN_ISSUES.md).

## New to modelling? Start here

**[Learn: from zero to your own model](https://bibymaths.github.io/phoskintime/Learn/index.html)**, a step-by-step path for students and researchers who have
never built a dynamic model: [what a model is](https://bibymaths.github.io/phoskintime/Learn/what_is_a_model.html), [installation](https://bibymaths.github.io/phoskintime/Learn/install.html),
[your first fit](https://bibymaths.github.io/phoskintime/Learn/first_model.html), [your own data](https://bibymaths.github.io/phoskintime/Learn/your_data.html),
[which results to believe](https://bibymaths.github.io/phoskintime/Learn/results.html) and [troubleshooting](https://bibymaths.github.io/phoskintime/Learn/troubleshooting.html).

## From data to model

```mermaid
flowchart LR
    D["Time series<br/>protein · phosphosite · mRNA"] --> M
    W["Networks and weights<br/>kinase→site (KinOpt)<br/>TF→gene (TFOpt)"] --> M
    F["Mechanism file<br/>models/*.toml"] --> M
    M["SBML model<br/>of the network"] --> P["PEtab problem"]
    P --> O["Fit<br/>sbmlsim, or AMICI + pyPESTO"]
    O --> I["Profile likelihoods<br/>Laplace · MCMC"]
    O --> R["Run folder and<br/>run bundle"]
    R --> A["Analyses · in-silico experiments<br/>exports · PhosKinTime-Vis"]
```

## What you get

| | | read more |
|---|---|---|
| **Mechanisms as files** | reactions and rate laws in plain TOML; ship your own, e.g. for another modification type | [Mechanism files](https://bibymaths.github.io/phoskintime/Documentation/mechanisms.html) |
| **A real SBML model** | every simulation, fit, profile, posterior and export uses the run's SBML model (libRoadRunner, CVODE) | [Architecture](https://bibymaths.github.io/phoskintime/Documentation/architecture.html) |
| **Reproducible fitting** | seeded multistart on a PEtab problem; sbmlsim by default, AMICI with pyPESTO as the second engine | [Network model](https://bibymaths.github.io/phoskintime/Documentation/global/index.html) |
| **Honest parameter values** | data-only profile likelihoods label what the data bound, and what they do not | [Network model options](https://bibymaths.github.io/phoskintime/Documentation/global/options_v0_7.html) |
| **Uncertainty** | optional log fold-change likelihood with estimated noise; Laplace or MCMC (zeus) posterior | [Network model options](https://bibymaths.github.io/phoskintime/Documentation/global/options_v0_7.html) |
| **In-silico experiments** | kinase inhibition and knockout, knockdown, lost edges, washout, dose-response, with posterior bands | [In-silico experiments](https://bibymaths.github.io/phoskintime/Documentation/experiments.html) |
| **Standards** | SBML, PEtab, SBGN, CellML and a COMBINE archive that reruns without PhosKinTime | [Standards and tools](https://bibymaths.github.io/phoskintime/Documentation/standards.html) |
| **Traceable results** | a versioned, checksummed run bundle with typed tables and provenance | [Run bundle](https://bibymaths.github.io/phoskintime/Documentation/bundle.html) |

## Quick start

From a clone of the repository, with [Pixi](https://pixi.sh) (Python 3.14; linux-64, osx-64 and osx-arm64 with
macOS >= 15):

```bash
git clone https://github.com/bibymaths/phoskintime.git && cd phoskintime
pixi install
pixi run phoskintime example my-project                       # a synthetic example project (invented curves)
pixi run phoskintime validate --conf my-project/config.toml   # what a run would read, checked without fitting
pixi run phoskintime run --conf my-project/config.toml        # one network-model run
```

Then follow the [tutorials](https://bibymaths.github.io/phoskintime/tutorials/index.html) (00–14), which go through the model step by step on the same
synthetic example.

## Three ways to use it

All three run the same code on the same files: a `config.toml` and a run folder.

| way | start | reference |
|---|---|---|
| **Command line** | `pixi run phoskintime --help`: `example`, `validate`, `run`, `bundle`, `analyze`, `simulate`, `export`, `app`, `prep`, `clean` | [Command line](https://bibymaths.github.io/phoskintime/Documentation/cli.html) |
| **App** | `pixi run app RUN_FOLDER`: a finished run in your browser (local only), in the Experiment Explorer, which plots any variable of the fitted model, with uncertain drives after the data and changepoints; with a video tutorial | [The PhosKinTime app](https://bibymaths.github.io/phoskintime/Documentation/app.html) |
| **Library** | `from phoskintime.networkmodel.run import api`: `validate_inputs`, `run`, `read_results`, `make_bundle`, `check_bundle`, `simulate` | [Library](https://bibymaths.github.io/phoskintime/Documentation/library.html) |

## The model

| mechanism | per protein | equations |
|---|---|---|
| distributive (default) | sites are modified independently | [ODEs](https://bibymaths.github.io/phoskintime/Documentation/equations/distributive.html) |
| sequential | sites are modified in residue order | [ODEs](https://bibymaths.github.io/phoskintime/Documentation/equations/sequential.html) |
| combinatorial | every subset of sites is a state | [ODEs](https://bibymaths.github.io/phoskintime/Documentation/equations/combinatorial.html) |
| saturation | saturating translation and modification | [ODEs](https://bibymaths.github.io/phoskintime/Documentation/equations/saturation.html) |

The equation pages are generated from the SBML models themselves. The network part is built from the inputs: kinase
drives enter the sites through the kinase–site weights, and TF proteins regulate their targets' transcription through
the TF–gene weights. A TF without a modelled regulator can follow its own measured data
([decision report](https://bibymaths.github.io/phoskintime/Documentation/decisions/N31_orphan_tf.html)).

## Inputs and outputs

| you provide | a run writes |
|---|---|
| kinase–site network and TF–gene network | fitted parameters with identifiability labels |
| MS table (protein and phosphosite rows), RNA table (optional) | predictions, residuals and the fitted SBML model (`model/model.xml`) |
| [KinOpt and TFOpt](https://bibymaths.github.io/phoskintime/Documentation/external_tools.html) result workbooks (optional) | multistart and profile records |
| `config.toml` ([reference](https://bibymaths.github.io/phoskintime/Documentation/configuration.html)) | `metadata.json` with the provenance of code and inputs |
| | the run bundle `<run>/<run name>.pkt.zip` ([contract](https://bibymaths.github.io/phoskintime/Documentation/bundle.html)) |

Layout of a run folder: [run folder layout](https://bibymaths.github.io/phoskintime/result_directory_contract.html). Preparing inputs:
[processing](https://bibymaths.github.io/phoskintime/Documentation/processing/index.html) and [network pruning](https://bibymaths.github.io/phoskintime/Documentation/pruning/index.html).

## After the fit

```bash
pixi run phoskintime analyze --list                                          # summaries, profiles, design, sensitivity, …
pixi run phoskintime simulate run --model <run> --preset knockout --target MAPK1 --out ko.pke.zip
pixi run phoskintime export standards --run <run> --out <folder>             # one COMBINE archive
```

Analyses write beside the run, under `<run>/analysis/`, and leave the fitted results unchanged. Archives, bundles and
PEtab exports contain the measurements: keep those of unpublished data local.

## Reading the results

- A parameter value is an **estimate** only when its data-only profile likelihood is bounded on both sides
  (`estimate (two-sided)`). Every fitted value is listed in `parameter_status.csv` with its label: `upper limit only`,
  `lower limit only`, `not identifiable (flat)`, `not assessed`, at a bound set by the sampling design, or without data
  influence. Values with those labels are model settings that reproduce the fit, not measurements.
- Under the default data term (a sum of modality MSEs) the profile threshold is approximate (KNOWN_ISSUES N6); with
  `observation_model = "log_fc_gaussian"` it is the likelihood-ratio threshold (N30).
- On the ABL2 subnetwork only 1 to 2 of 15 to 16 interior parameters per model were two-sided estimates (N27).
- **Input weights (N38):** KinOpt workbooks written before KinOpt 0.11.0 build each kinase's activity from another
  protein's series, so every α and β in them is suspect; use KinOpt 0.11.0 or later and TFOpt 0.2.0 or later.
- KinOpt and TFOpt solutions can sit on simplex vertices, which removes edges in effect
  ([N32](https://bibymaths.github.io/phoskintime/Documentation/global/index.html)).

All known scientific and modelling issues: [KNOWN_ISSUES.md](https://github.com/bibymaths/phoskintime/blob/develop/KNOWN_ISSUES.md).

## Design principle

PhosKinTime is meant to be agnostic to data, disease and condition. Its core is the models, the solver and the
optimiser. Every study-specific fact (files, identifiers, time points, value kind, reference, conditions) is meant to
enter through the inputs, never as a constant in the code (KNOWN_ISSUES N37; the input refactor on the
[roadmap](https://github.com/bibymaths/phoskintime/blob/develop/ROADMAP.md)).

## Ecosystem

| project | role |
|---|---|
| [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)) | kinase–phosphosite weights ([doi:10.5281/zenodo.24676890](https://doi.org/10.5281/zenodo.24676890)) |
| [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)) | TF–target weights ([doi:10.5281/zenodo.24690567](https://doi.org/10.5281/zenodo.24690567)); originally implemented by Julius Normann, modified and optimized by Abhinav Mishra |
| [PhosKinTime-Vis](https://biovisforge.github.io/phoskintime-vis/) | plots and interactive views of a run, read from its bundle |
| [phoskintime-ude](https://github.com/bibymaths/phoskintime-ude) ([Mishra 2026](https://doi.org/10.5281/zenodo.25448816)) | finds what a fitted model misses, with its parameters frozen |
| [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)), [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026), [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)), [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)), [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)), [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24778724)), [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml) ([König 2026](https://doi.org/10.5281/zenodo.25330826)) | model creation, annotation, fitting, profiles, experiments and exchange |
| [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)), [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)), [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)), [libCellML](https://github.com/cellml/libcellml) ([libCellML Contributors 2026](https://doi.org/10.5281/zenodo.23490502)), [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)), [AMICI](https://github.com/AMICI-dev/AMICI) ([Fröhlich et al. 2021](https://doi.org/10.1093/bioinformatics/btab227)), [pyPESTO](https://github.com/ICB-DCM/pyPESTO) ([Schälte et al. 2023](https://doi.org/10.1093/bioinformatics/btad711)), [fides](https://github.com/fides-dev/fides) ([Fröhlich and Sorger 2022](https://doi.org/10.1371/journal.pcbi.1010322)), [zeus](https://github.com/minaskar/zeus) ([Karamanis et al. 2021](https://doi.org/10.1093/mnras/stab2867); [Karamanis and Beutler 2021](https://doi.org/10.1007/s11222-021-10038-2)) | simulation, standards, sensitivities and sampling |
| [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)), [NumPy](https://github.com/numpy/numpy) ([Harris et al. 2020](https://doi.org/10.1038/s41586-020-2649-2)), [Numba](https://github.com/numba/numba) ([Lam et al. 2015](https://doi.org/10.1145/2833157.2833162)), [SALib](https://github.com/SALib/SALib) ([Herman and Usher 2017](https://doi.org/10.21105/joss.00097); [Iwanaga et al. 2022](https://doi.org/10.18174/sesmo.18155)), [pandas](https://github.com/pandas-dev/pandas) ([McKinney 2010](https://doi.org/10.25080/Majora-92bf1922-00a)), [Matplotlib](https://github.com/matplotlib/matplotlib) ([Hunter 2007](https://doi.org/10.1109/MCSE.2007.55)), [seaborn](https://github.com/mwaskom/seaborn) ([Waskom 2021](https://doi.org/10.21105/joss.03021)), [NetworkX](https://github.com/networkx/networkx) ([Hagberg et al. 2008](https://doi.org/10.25080/TCWV9851)), [mpi4py](https://github.com/mpi4py/mpi4py) ([Dalcin and Fang 2021](https://doi.org/10.1109/MCSE.2021.3083216)), [MyGene.info (mygene)](https://github.com/biothings/mygene.py) ([Xin et al. 2016](https://doi.org/10.1186/s13059-016-0953-9)), [CollecTRI](https://github.com/saezlab/CollecTRI) ([Müller-Dott et al. 2023](https://doi.org/10.1093/nar/gkad841)) | numerics, tables, figures, graphs and inputs |

Versions, licences and how to cite each tool: [Standards and tools](https://bibymaths.github.io/phoskintime/Documentation/standards.html).
Standards, methods and the full reference list: [Cite](https://bibymaths.github.io/phoskintime/Documentation/cite.html).

## Documentation

| to | go to |
|---|---|
| start from zero | [Learn: the beginner path](https://bibymaths.github.io/phoskintime/Learn/index.html) |
| learn the model step by step | [Tutorials](https://bibymaths.github.io/phoskintime/tutorials/index.html) |
| configure a run | [Configuration reference](https://bibymaths.github.io/phoskintime/Documentation/configuration.html) · [Network model options](https://bibymaths.github.io/phoskintime/Documentation/global/options_v0_7.html) |
| understand the biology and the equations | [Global network model](https://bibymaths.github.io/phoskintime/Documentation/global/index.html) · [Model equations](https://bibymaths.github.io/phoskintime/Documentation/equations/index.html) |
| write a mechanism | [Mechanism files](https://bibymaths.github.io/phoskintime/Documentation/mechanisms.html) |
| analyse and compare runs | [Sensitivity analysis](https://bibymaths.github.io/phoskintime/Documentation/sensitivity/index.html) · [Metrics](https://bibymaths.github.io/phoskintime/Documentation/metrics.html) |
| exchange models and results | [Standards and tools](https://bibymaths.github.io/phoskintime/Documentation/standards.html) · [Run bundle](https://bibymaths.github.io/phoskintime/Documentation/bundle.html) · [External tools](https://bibymaths.github.io/phoskintime/Documentation/external_tools.html) |
| call it from Python | [Library](https://bibymaths.github.io/phoskintime/Documentation/library.html) · [API reference](https://bibymaths.github.io/phoskintime/reference.html) |
| contribute | [Contributing](https://bibymaths.github.io/phoskintime/repository/contributing.html) · [Repository layout](https://bibymaths.github.io/phoskintime/repository/layout.html) |

## Development

```bash
pixi run -e dev test            # unit tests (synthetic inputs, no data needed)
pixi run -e dev test -n 4 --dist loadfile  # the same, in parallel (as CI runs them)
pixi run check-import
pixi run -e dev test-notebooks  # executes the tutorial notebooks (notebooks/NN_*.ipynb)
pixi run -e docs docs-build     # documentation (Zensical, zensical.toml); executes the tutorials first
pixi run build-contract         # publish the run-bundle contract and regenerate its docs table
pixi run build-brand            # regenerate the logo and wordmarks
```

Contributing: [CONTRIBUTING.md](https://github.com/bibymaths/phoskintime/blob/develop/CONTRIBUTING.md). AMICI/pyPESTO cross-validation of the exported PEtab problems has
its own environment: [validation/petab](https://github.com/bibymaths/phoskintime/blob/develop/validation/petab/README.md).

## Citation

Cite PhosKinTime with the metadata in [CITATION.cff](https://github.com/bibymaths/phoskintime/blob/develop/CITATION.cff):
[doi:10.5281/zenodo.15334702](https://doi.org/10.5281/zenodo.15334702).
Please also cite the tools your run used: [how to cite PhosKinTime and the works it runs on](https://bibymaths.github.io/phoskintime/Documentation/cite.html).

## License

Code: BSD-3-Clause, see [LICENSE](https://github.com/bibymaths/phoskintime/blob/develop/LICENSE). Documentation: CC BY 4.0, see [LICENSE-docs.md](https://github.com/bibymaths/phoskintime/blob/develop/LICENSE-docs.md);
third-party material: [THIRD_PARTY.md](https://github.com/bibymaths/phoskintime/blob/develop/THIRD_PARTY.md). Research use and no warranty:
[TERMS_OF_USE.md](https://github.com/bibymaths/phoskintime/blob/develop/TERMS_OF_USE.md). Reporting vulnerabilities: [SECURITY.md](https://github.com/bibymaths/phoskintime/blob/develop/SECURITY.md).

---

**AI use:** code-by-intent ([doi:10.5281/zenodo.24626373](https://doi.org/10.5281/zenodo.24626373)).

The SBML ecosystem (libSBML, libroadrunner, sbmlsim, PEtab, AMICI and pyPESTO), SciPy and experimental researchers inspired me to build an open-source framework to study post-translational modifications (PTMs) at the cellular level: models written as plain mechanism files, exchanged as standard SBML and PEtab, and fitted with tools the community already trusts.

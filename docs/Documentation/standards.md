# Standards and tools

PhosKinTime describes, exchanges and simulates its models with the SBML ecosystem of Matthias König and the COMBINE
community. PhosKinTime itself keeps what is specific to it: building the model from the network and the
[mechanism file](mechanisms.md), the data conventions, the objective, priors and bounds, and the run bundle.

## What each tool does here

| task | tool | where in PhosKinTime |
|---|---|---|
| the SBML model of a run (units, SBO terms, the PCHIP drive as piecewise functions) | sbmlutils | `phoskintime/networkmodel/exchange/sbml_model.py` |
| MIRIAM annotations checked against the identifiers.org registry; COMBINE archives | pymetadata | `sbml_model.py`, `phoskintime/networkmodel/exchange/combine.py` |
| the proteins' UniProt accessions | pymetadata (UniProtKB) | `phoskintime/networkmodel/exchange/uniprot.py` |
| the GO terms checked against the Gene Ontology | pymetadata (EBI OLS) | `phoskintime/networkmodel/exchange/gene_ontology.py` |
| simulation of every evaluation (CVODE) | libRoadRunner | `phoskintime/networkmodel/sim/simulate_sbml.py` |
| the fit, profile likelihoods, Laplace posterior, empirical Bayes | sbmlsim | `phoskintime/networkmodel/fit/fit_sbmlsim.py`, `profiles_sbmlsim.py`, `posterior_sbmlsim.py` |
| simulation experiments, global and temporal sensitivity | sbmlsim | `phoskintime/networkmodel/exchange/experiments.py`, `phoskintime/networkmodel/analysis/temporal_sensitivity.py` |
| SBGN Process Description and Activity Flow maps | libsbgnpy | `phoskintime/networkmodel/exchange/sbgn.py`, `sbgn_rules.py` |
| the ordinary differential equations of a model | sbmlode | `tools/build_equations.py` (the [model equations](equations/index.md) pages), the standards archive |
| CellML | sbml2cellml, libCellML | `phoskintime/networkmodel/exchange/cellml.py` |
| SBML reading, writing and consistency checks | libSBML | throughout |

## The standards archive

```bash
pixi run phoskintime export standards --run <run folder> --out <folder>
```

writes one COMBINE archive, `<folder>/phoskintime_model.omex`, with the model of the run at its fitted values:

| location | content |
|---|---|
| `model.xml` (master) | the SBML Level 3 Version 1 model |
| `equations.md` | its ordinary differential equations |
| `diagrams/model_pd.sbgn`, `model_af.sbgn` | SBGN Process Description and Activity Flow maps |
| `cellml/model.cellml` | the model in CellML 2.0, with its metadata (`model.rdf`) |
| `experiments/timecourse.json`, `experiments/d5_*.json` | sbmlsim simulations: the timecourse, and design D5 of the experiment-design report (each kinase's `ck` and each gene's `A` halved, one simulation each) |
| `experiments.sedml` | the same experiments as a SED-ML Level 1 Version 4 document, for a COMBINE tool that does not know sbmlsim |
| `sensitivity/global_morris.nc` (+ `global_morris_design.json`) | a global sensitivity (Morris; `--sensitivity sobol` for Sobol indices) of the species amounts, each rate parameter uniform within ±50 % of its fitted value, as netCDF4 |
| `petab/` | the PEtab v2 problem of the fit at its fitted values, with the measurements (`--no-petab` leaves it out) |
| `README.md` | the files, how to run them, and the citations |

The export checks what it writes and records the checks in `<folder>/phoskintime_model_standards_report.json`; it
exits with code 1 if one fails:

- the SBML model passes libSBML's consistency checks (all categories, units included) without errors;
- every annotation is valid in the identifiers.org registry;
- every GO term the model names is a current `biological_process` that the Gene Ontology itself defines (see
  [What the annotations carry](#what-the-annotations-carry));
- the SBGN maps pass libsbgnpy's validation (XSD, specification rules, schematron). The schematron rules are
  libsbgnpy's own, checked in linear time (`exchange/sbgn_rules.py`: their whole-document lookups go through XSLT
  keys and the predicates of their rule contexts move into the assertions; the issues are libsbgnpy's, tested on
  mutated maps). libsbgnpy's own check is quadratic in the size of the map: 9 minutes for one protein with 116 sites;
- the CellML model passes libCellML's validator and analyser without errors;
- the SED-ML document passes libSEDML's reader without an error and every reference in it resolves (each `modelReference`, `simulationReference`, `taskReference` and `dataReference`, and the model's `source`);
- the archive reads back: every file is in `manifest.xml` with its format, and the master is the SBML model;
- every experiment runs again in sbmlsim from the extracted archive alone and gives the same result;
- sbmlsim reads the archive's PEtab problem (`PetabReader.from_yaml`) and simulates it.

### What the annotations carry

Every species, reaction and parameter of the model carries an SBO term, and the model itself carries its taxon
(`taxonomy:9606`), its licence, the PhosKinTime version and commit that produced it, the versions of the tools that
built it, and **each input file with its SHA-256** as the run recorded it — so the archive says which data the model
was fitted to without the run folder beside it.

| element | annotation |
|---|---|
| mRNA `R_<gene>` | `BQB_IS_ENCODED_BY` the HGNC gene |
| protein `P_<gene>` | `BQB_IS` its UniProt entry, `BQB_IS_ENCODED_BY` the HGNC gene |
| phospho forms `X_<gene>_<site>`, `M_<gene>_<pattern>` | `BQB_IS_VERSION_OF` the protein, `BQB_HAS_PROPERTY` phosphorylated residue (`mod:MOD:00696`) |
| kinase drive `K_<kinase>` | `BQB_IS_VERSION_OF` the kinase protein |
| each reaction | `BQB_IS_VERSION_OF` its GO biological process |

**UniProt accessions.** The gene symbols are resolved to UniProt accessions through pymetadata — its HTTP client
makes the request, its cache keeps the answer, and `UniprotQuery` verifies that the entry is active and lists the
symbol. pymetadata answers *accession → protein* and has no *symbol → accession* lookup, so the search itself goes
to UniProtKB, restricted to reviewed (Swiss-Prot) human entries and matched on the exact primary gene name. A
symbol with more than one such entry is left unresolved rather than guessed, and its protein then carries only its
HGNC symbol, which is unambiguous.

**GO terms.** identifiers.org only checks that `go/GO:0006351` is *shaped* like a GO term: an id that was
deprecated, merged into another term, or belongs to `molecular_function` passes that check unchanged. The terms are
therefore also checked against the Gene Ontology through the EBI's Ontology Lookup Service — the term exists, is not
obsolete (and if it is, what GO says to use instead), is the primary id and not a secondary one another term
absorbed, is in `biological_process`, and is defined by GO rather than imported from another ontology.

Neither lookup can fail an export because the network was down. pymetadata reports a term the service does not know
as a *warning* (the id is wrong) and a service that cannot answer as an *error* (we cannot tell), so an unreachable
service leaves the terms listed as `unchecked` with the check still passing, while a term that is genuinely wrong
fails it. Both answer from the on-disk cache once warmed; `--no-uniprot` and `--no-gene-ontology` skip the lookups
entirely.

**Simulation experiments.** sbmlsim neither reads nor writes SED-ML. The experiments are sbmlsim's own
simulations (`Simulation.to_dict`), which sbmlsim reads back and runs on the SBML model with no PhosKinTime code:

```python
import json
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

simulation = Simulation.from_dict(json.load(open("experiments/timecourse.json")))
result = Simulator().simulate("model.xml", simulation)
```

The PEtab problem is the standard description of the fit's experiments; sbmlsim turns it into a simulation
experiment (`sbmlsim.fit.petab_v2.reader.PetabReader`).

**The global sensitivity.** `sensitivity/global_<method>.nc` is the one part of the archive that is bulk numbers
rather than a description of the model: the Morris (or Sobol) indices of every species amount, a dense rectangle of
observable x index x parameter x time. On the TNBC model that is 448 x 4 x 1094 x 15 values.

It is written as **netCDF4** (HDF5) by sbmlsim (`SensitivityResult.to_netcdf`), compressed with **gzip** - a filter
of HDF5 itself, so no plugin is needed to read it. netCDF stores the tensor once with its coordinate labels, where
the long CSV of the same values repeated the four label columns for every one of them: on the TNBC run, 0.92 GB of
CSV (and it carried three of the four Morris indices) against 0.12 GB of netCDF, written in seconds instead of
minutes. There is no CSV of these values in the archive;
`phoskintime.networkmodel.exchange.experiments.sensitivity_frame` builds the long table in memory for anyone who
wants one.

What the file holds:

- dimensions `parameter` (the rate parameter varied, labelled with its SBML id) and `time` (the run's observation
  times, in the model's time unit);
- one variable per observable and index, `y_<species>.<index>`, over `(parameter, time)`. For Morris: `mu_star` (the
  mean absolute elementary effect, which ranks influence), `mu` (the mean signed effect), `sigma` (its standard
  deviation, large where the effect is non-linear or interacting) and `mu_star_conf` (the bootstrap confidence
  half-width of `mu_star`). For Sobol: `S1`, `ST` and their `_conf`. The first four carry the unit of the
  observable; the Sobol indices are dimensionless;
- sbmlsim gathers variables of one shape into one array `_sbmlsim_stack0` over a dimension `_sbmlsim_variable0`
  whose labels are those names (from eight such variables on, so a small model keeps one named variable each). That
  is ordinary netCDF either way - an array over a dimension of names - so every reader still reads it;
- the `sbmlsim` attribute of the file is the result's attributes as JSON: the method, its options, the units and the
  provenance of the scan. One thing is left out of that provenance - the sampled value of every parameter at every
  point of the design. sbmlsim writes the attributes as one JSON string, and on the TNBC run those points are 257 MB
  of it against 124 MB of indices; every reader loads an attribute eagerly, and the design record beside them
  (`scan.dimensions[].design`, and `sensitivity/global_<method>_design.json`) reproduces the points. The `values`
  key says so in the file.

Reading it:

```python
# without sbmlsim: the file is netCDF4 (HDF5), gzip-compressed, read by xarray, netCDF-C, R and MATLAB
import xarray as xr

ds = xr.open_dataset("sensitivity/global_morris.nc")          # engine="h5netcdf" or "netcdf4"
si = ds["_sbmlsim_stack0"]                                    # (_sbmlsim_variable0, parameter, time)
si.sel(_sbmlsim_variable0="y_R_EGFR.mu_star")                 # one index of one observable, over (parameter, time)
si.sel(_sbmlsim_variable0="y_R_EGFR.mu_star", parameter="ck_EGFR").values   # its values over time

# with sbmlsim: back into the object the analysis produced
from sbmlsim.sensitivity import SensitivityResult

result = SensitivityResult.from_netcdf("sensitivity/global_morris.nc")
result.ds["y_R_EGFR.mu_star"]                                 # one variable per observable and index
```

`ncdump -h sensitivity/global_morris.nc` prints the dimensions, variables and attributes without any Python. R reads
the file with [ncdf4](https://cran.r-project.org/package=ncdf4) (`nc_open`, `ncvar_get`) or RNetCDF, MATLAB with
`ncinfo`/`ncread`, Julia with NCDatasets.jl, and any HDF5 library (`h5py`, `h5ls`) reads it as HDF5. The archive's
own `README.md` carries the same instructions, so the archive explains itself.

**The SED-ML document.** `experiments.sedml` describes the same experiments for a tool that does not know sbmlsim:
one `model` per experiment (`source` is `./model.xml`, language SBML L3V2; a D5 experiment adds one
`changeAttribute` on the perturbed parameter's `@value`), a `uniformTimeCourse` with CVODE (KISAO:0000019) and the
archive's tolerances, a `task`, and a `report` of time and the species amounts. The manifest lists it as
`http://identifiers.org/combine.specifications/sed-ml.level-1.version-4`; the master entry stays the SBML model.

Two things SED-ML Level 1 Version 4 cannot say about these experiments. They are written in the document's own notes
and in the archive's `README.md` rather than encoded as something else:

- **the output grid is uniform.** The experiments output at the run's observation times, and the timecourse on a
  dense plotting grid as well, which is not a uniform grid. Each `uniformTimeCourse` uses the coarsest uniform grid
  on `[0, T]` that contains every output time of its experiment - a superset, so no requested time is lost - and says
  in its notes how many steps that is. Where no such grid is within reach (more than 50 000 steps), the note names
  the output times the grid omits. `experiments/*.json` stays the exact definition of the output times.
- **the report is the state, not every column.** It lists time and the species amounts; sbmlsim running the JSON
  returns libRoadRunner's whole selection, reaction fluxes among them, and a reaction flux has no portable SED-ML
  target.

The D5 perturbations themselves encode exactly: each is one constant SBML parameter set to a new value before the
model is initialised, which is what a `changeAttribute` on a model means. The Explorer's structural perturbations
(`remove_edge`, which zeroes a regulator's term inside an assignment rule, and `pulse`, a time-dependent change) are
not in this archive and could not be written as a `changeAttribute`; nothing stands in for them.

libSEDML's Python package has libSBML 5.21.1 linked into its extension module while the environment's python-libsbml
is 5.22.0, and both register their libSBML types in SWIG's single shared type table. Importing libsedml after libsbml
therefore breaks libsbml's polymorphic downcasts for the rest of the process (`SBase.getListOfAllElements` returns a
list of `None`, which breaks sbmlode). PhosKinTime never imports libsedml in the process that writes an archive: the
writer and the validator run `python -m phoskintime.networkmodel.exchange.sedml` as a child process.

**Unpublished data.** The PEtab problem contains the run's measurements. Keep archives of unpublished data local, or
export with `--no-petab`.

## Temporal sensitivity

`phoskintime analyze temporal --results-dir <run>` computes Sobol indices of every protein's total amount over time
with sbmlsim. It varies each kinase's `ck` and each TF's `A`, `B`, `C` and `D`, plus `tf_scale`. It replaced a SALib
implementation after the two agreed within 0.02 in every total-order index on synthetic runs of all four model
families.

## Citing the tools

| tool | version | role in PhosKinTime | licence | citation |
|---|---|---|---|---|
| [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)) | 0.28.0 | SBML model creation (R1) | MIT | König, M. (2026). sbmlutils: Python utilities for SBML (version 0.28.0). https://doi.org/10.5281/zenodo.25436874. all versions: https://doi.org/10.5281/zenodo.597149. |
| [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)) | 0.10.0 | annotations, identifiers.org validation, COMBINE archives (R2) | MIT | König, M. (2026). pymetadata are python utilities for working with metadata (version 0.10.0). https://doi.org/10.5281/zenodo.25068557. all versions: https://doi.org/10.5281/zenodo.5308801. |
| [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)) | 0.8.0 | SBGN maps and their validation (R3) | MIT | König, M. (2026). libsbgnpy: python library for SBGN (version 0.8.0). https://doi.org/10.5281/zenodo.25067948. all versions: https://doi.org/10.5281/zenodo.597155. |
| [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24778724)) | 0.3.4 | the models' ordinary differential equations (R4) | MIT | König, M. (2026). sbmlode: ordinary differential equations of SBML models (version 0.3.4). https://doi.org/10.5281/zenodo.24778724. all versions: https://doi.org/10.5281/zenodo.23179199. |
| [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml) ([König 2026](https://doi.org/10.5281/zenodo.25330826)) | 0.7.2 | CellML export (R5) | MIT | König, M. (2026). sbml2cellml: conversion of SBML models to CellML (version 0.7.2). https://doi.org/10.5281/zenodo.25330826. all versions: https://doi.org/10.5281/zenodo.22829187. |
| [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)) | 0.84.0 | fit, profiles, Laplace posterior, simulation experiments, sensitivity (R6) | MIT | König, M. (2026). sbmlsim: SBML simulation made easy (version 0.84.0). https://doi.org/10.5281/zenodo.25401963. all versions: https://doi.org/10.5281/zenodo.3597770. |
| [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026) | 0.99.0 | sbmlsim's simulation engine | MIT (with bundled components under their own licences) | König, M. sbmlsim-core (version 0.99.0). https://github.com/matthiaskoenig/sbmlsim-core (no DOI published). |
| [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)) | 2.12.0.post0.dev793 | SBML simulation (CVODE) | Apache-2.0 | Welsh C, Xu J, Smith L, König M, Choi K, Sauro HM. libRoadRunner 2.0: a high performance SBML simulation and analysis library. Bioinformatics. 2023;39(1):btac770 (version 2.12.0.post0.dev793). https://doi.org/10.1093/bioinformatics/btac770. |
| [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)) | 5.22.0 | SBML reading, writing and consistency checks | LGPL-2.1-or-later | Bergmann F, Hucka M, Beber ME, et al. python-libsbml (version 5.22.0). https://doi.org/10.5281/zenodo.24744585. all versions: https://doi.org/10.5281/zenodo.3975546. |
| [libCellML](https://github.com/cellml/libcellml) ([libCellML Contributors 2026](https://doi.org/10.5281/zenodo.23490502)) | 0.7.2 | CellML validation | Apache-2.0 | libCellML Contributors. libCellML (version 0.7.2). https://doi.org/10.5281/zenodo.23490502. all versions: https://doi.org/10.5281/zenodo.6975548. |
| [libSEDML](https://github.com/fbergmann/libSEDML) (Bergmann) | 2.0.34 | the SED-ML document of the standards archive (R6) | BSD-2-Clause | Bergmann, F. T. libSEDML: a library for reading, writing and manipulating SED-ML files (version 2.0.34). https://github.com/fbergmann/libSEDML (no DOI published). |

Other tools, standards, inputs and methods PhosKinTime runs on (GitHub repository and publication):

| tool or method (publication) | used for | documentation |
|---|---|---|
| [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)) | the ODE integrator of libRoadRunner and AMICI | [docs](https://sundials.readthedocs.io/en/latest/cvode/index.html) |
| [SBML](https://github.com/sbmlteam/sbml-specifications) ([Keating et al. 2020](https://doi.org/10.15252/msb.20199110)) | the model format | [docs](https://sbml.org/documents/specifications/) |
| [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)) | the standards archive | [docs](https://co.mbine.org/standards/omex/) |
| [SBGN / LibSBGN](https://github.com/sbgn/libsbgn) ([Le Novère et al. 2009](https://doi.org/10.1038/nbt.1558); [van Iersel et al. 2012](https://doi.org/10.1093/bioinformatics/bts270)) | the model's maps | [docs](https://sbgn.github.io/), [tutorial](https://sbgn.github.io/learning) |
| [CellML](https://github.com/cellml/cellml-specification) ([Clerx et al. 2020](https://doi.org/10.1515/jib-2020-0021)) | the CellML export | [docs](https://www.cellml.org/specifications) |
| [AMICI](https://github.com/AMICI-dev/AMICI) ([Fröhlich et al. 2021](https://doi.org/10.1093/bioinformatics/btab227)) | sensitivities of the second fit engine | [docs](https://amici.readthedocs.io/en/latest/), [tutorial](https://amici.readthedocs.io/en/latest/python_examples.html) |
| [pyPESTO](https://github.com/ICB-DCM/pyPESTO) ([Schälte et al. 2023](https://doi.org/10.1093/bioinformatics/btad711)) | the second fit engine | [docs](https://pypesto.readthedocs.io/en/latest/), [tutorial](https://pypesto.readthedocs.io/en/latest/example.html) |
| [fides](https://github.com/fides-dev/fides) ([Fröhlich and Sorger 2022](https://doi.org/10.1371/journal.pcbi.1010322)) | the optimiser of the second fit engine | [docs](https://fides-optimizer.readthedocs.io/en/latest/) |
| [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)) | the fit problem's exchange format | [docs](https://petab.readthedocs.io/en/latest/), [tutorial](https://petab.readthedocs.io/en/latest/v2/tutorial/tutorial.html) |
| [zeus](https://github.com/minaskar/zeus) ([Karamanis et al. 2021](https://doi.org/10.1093/mnras/stab2867); [Karamanis and Beutler 2021](https://doi.org/10.1007/s11222-021-10038-2)) | MCMC posterior | [docs](https://zeus-mcmc.readthedocs.io/en/latest/), [tutorial](https://zeus-mcmc.readthedocs.io/en/latest/cookbook.html) |
| [SALib](https://github.com/SALib/SALib) ([Herman and Usher 2017](https://doi.org/10.21105/joss.00097); [Iwanaga et al. 2022](https://doi.org/10.18174/sesmo.18155)) | Morris sensitivity analysis | [docs](https://salib.readthedocs.io/en/latest/), [tutorial](https://salib.readthedocs.io/en/latest/user_guide/basics.html) |
| Morris method ([Morris 1991](https://doi.org/10.1080/00401706.1991.10484804)) | elementary-effects screening | [docs](https://salib.readthedocs.io/en/latest/user_guide/basics.html) |
| Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6); [Saltelli et al. 2010](https://doi.org/10.1016/j.cpc.2009.09.018)) | variance-based sensitivity | [docs](https://matthiaskoenig.github.io/sbmlsim/sensitivity/) |
| PCHIP interpolation ([Fritsch and Carlson 1980](https://doi.org/10.1137/0717021)) | the kinase drive | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html) |
| [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)) | numerics and statistics | [docs](https://docs.scipy.org/doc/scipy/), [tutorial](https://docs.scipy.org/doc/scipy/tutorial/index.html) |
| [NumPy](https://github.com/numpy/numpy) ([Harris et al. 2020](https://doi.org/10.1038/s41586-020-2649-2)) | arrays | [docs](https://numpy.org/doc/stable/), [tutorial](https://numpy.org/doc/stable/user/index.html) |
| [Numba](https://github.com/numba/numba) ([Lam et al. 2015](https://doi.org/10.1145/2833157.2833162)) | compiled kernels | [docs](https://numba.readthedocs.io/en/stable/), [tutorial](https://numba.readthedocs.io/en/stable/user/5minguide.html) |
| [pandas](https://github.com/pandas-dev/pandas) ([McKinney 2010](https://doi.org/10.25080/Majora-92bf1922-00a)) | tables | [docs](https://pandas.pydata.org/docs/), [tutorial](https://pandas.pydata.org/docs/user_guide/index.html) |
| [Matplotlib](https://github.com/matplotlib/matplotlib) ([Hunter 2007](https://doi.org/10.1109/MCSE.2007.55)) | figures | [docs](https://matplotlib.org/stable/), [tutorial](https://matplotlib.org/stable/tutorials/index.html) |
| [seaborn](https://github.com/mwaskom/seaborn) ([Waskom 2021](https://doi.org/10.21105/joss.03021)) | figures | [docs](https://seaborn.pydata.org/), [tutorial](https://seaborn.pydata.org/tutorial.html) |
| [NetworkX](https://github.com/networkx/networkx) ([Hagberg et al. 2008](https://doi.org/10.25080/TCWV9851)) | graphs | [docs](https://networkx.org/), [tutorial](https://networkx.org/documentation/stable/tutorial.html) |
| [mpi4py](https://github.com/mpi4py/mpi4py) ([Dalcin and Fang 2021](https://doi.org/10.1109/MCSE.2021.3083216)) | parallel chains | [docs](https://mpi4py.readthedocs.io/en/stable/), [tutorial](https://mpi4py.readthedocs.io/en/stable/tutorial.html) |
| [h5py](https://github.com/h5py/h5py) | chain checkpoints | [docs](https://docs.h5py.org/en/stable/), [tutorial](https://docs.h5py.org/en/stable/quick.html) |
| [MyGene.info (mygene)](https://github.com/biothings/mygene.py) ([Xin et al. 2016](https://doi.org/10.1186/s13059-016-0953-9)) | gene symbols in preprocessing | [docs](https://docs.mygene.info/projects/mygene-py/en/latest/) |
| [CollecTRI](https://github.com/saezlab/CollecTRI) ([Müller-Dott et al. 2023](https://doi.org/10.1093/nar/gkad841)) | TF-target interactions and their signs | [docs](https://github.com/saezlab/CollecTRI#readme) |
| [OmniPath](https://github.com/saezlab/omnipath) ([Türei et al. 2016](https://doi.org/10.1038/nmeth.4077); [Türei et al. 2021](https://doi.org/10.15252/msb.20209923)) | enzyme-substrate data (an archived developer tool) | [docs](https://omnipath.readthedocs.io/en/latest/), [tutorial](https://omnipath.readthedocs.io/en/latest/api.html) |
| [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)) | kinase-phosphosite weights (external) | [docs](https://bibymaths.github.io/KinOpt/) |
| [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)) | TF-target weights (external) | [docs](https://bibymaths.github.io/TFOpt/) |

How to cite PhosKinTime and these works: [Cite](cite.md).

The release DOIs were checked on Zenodo for the versions PhosKinTime pins, the publications on Crossref and Zenodo.
The tables live in `phoskintime/networkmodel/exchange/credits.py`, and every exported model's notes cite the tools that built it.

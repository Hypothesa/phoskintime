# Third-party material

PhosKinTime itself is licensed under BSD-3-Clause ([`LICENSE`](LICENSE)); its documentation under CC BY 4.0
([`LICENSE-docs.md`](LICENSE-docs.md)). This file lists material from others that is part of, or used by, this
repository. Python libraries that PhosKinTime imports are installed from their own distributions (see `pixi.lock` and
`pyproject.toml`) and are not redistributed here.

## phoskintime-vis design tokens (the app)

`phoskintime/networkmodel/app/static/app.css` contains the design tokens and base styles of phoskintime-vis (`src/app.css`), via
the apps of TFOpt and KinOpt, and the app's layout follows phoskintime-vis's top bar and sidebar. phoskintime-vis is
Copyright (c) 2026, BioVisForge, licensed under BSD-3-Clause (same terms as PhosKinTime's [`LICENSE`](LICENSE):
redistribution with the copyright notice, the conditions and the disclaimer; no endorsement by the copyright holder's
name).

## uPlot and SBML4Humans (the app)

`phoskintime/networkmodel/app/static/uPlot.iife.min.js` and `uPlot.min.css` are [uPlot](https://github.com/leeoniya/uPlot)
1.6.32, Copyright (c) 2022 Leon Sorokin, MIT License (the full text: `static/uPlot.LICENSE`); they are redistributed
unchanged and draw the app's plots. The Experiment Explorer's variable details (definitions with linked symbols,
references, scoped search) follow [SBML4Humans](https://github.com/matthiaskoenig/sbml4humans), Copyright (c) 2021-2026
Matthias König, MIT License; no code of it is copied. `static/cpdust.wasm` is built from PhosKinTime's own
`rust/cpdust/` (BSD-3-Clause), which has no dependencies.

`phoskintime/networkmodel/app/static/katex/` is [KaTeX](https://github.com/KaTeX/KaTeX) 0.16.47 (`katex.min.js`, and
`katex.min.css` with only its woff2 font sources kept, and the woff2 fonts), Copyright (c) 2013-2020 Khan Academy and
other contributors, MIT License (the full text: `static/katex/KaTeX.LICENSE`); it typesets the Explorer's formulas.
KaTeX notes in its sources that some of its glyphs derive from fonts under the SIL Open Font License 1.1.

[SBML2LaTeX](https://github.com/draeger-lab/SBML2LaTeX) (Dräger et al. 2009, GPL-3.0) makes those formulas. It is not
part of PhosKinTime and not distributed with it: `tools/install_sbml2latex.sh` builds it from its own repository into
the user's cache, and the app runs it as a separate program.

The Explorer's web app of a run (`phoskintime/networkmodel/sim/panels_bundle.py`) is drawn by the custom elements of
[sbmlsim-web](https://github.com/matthiaskoenig/sbmlsim-web) 0.16.0, which the installed sbmlsim ships
(`sbmlsim/resources/web/sbmlsim-web/`). They are copied beside each built app and served by the app itself; nothing
is vendored into this repository and nothing is loaded from a content delivery network. Its licence, which every
built app carries beside the elements:

```text
MIT License

Copyright (c) 2026 Matthias König

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

The Explorer's SBGN maps (`phoskintime/networkmodel/app/sbgn.py`, drawn by `phoskintime.networkmodel.exchange.sbgn`) are
written and validated with [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) 0.8.0 (imported, not
redistributed; listed below). Its notice, which every map the app writes also carries in its `<notes>` and the
Explorer shows with the map:

```text
Copyright (c) 2025 Matthias König

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## SBML ecosystem (imported, not redistributed)

PhosKinTime describes, simulates and fits its models with these libraries ([Standards and tools](docs/Documentation/standards.md)).
They are installed from their own distributions. Each asks to be cited as follows; the table is
`phoskintime/networkmodel/exchange/credits.py`; the release DOIs were checked on Zenodo for the pinned versions, the publications
on Crossref and Zenodo. All references and how to cite them: [Cite](docs/Documentation/cite.md).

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
| [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026) | 0.99.0 | sbmlsim's simulation engine | MIT (with bundled components under their own licences) | König, M. sbmlsim-core (version 0.99.0). https://github.com/matthiaskoenig/sbmlsim-core (no DOI published). |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) ([Pedregosa et al. 2011](https://jmlr.org/papers/v12/pedregosa11a.html)) | Gaussian processes of the app's Explorer | [docs](https://scikit-learn.org/stable/modules/gaussian_process.html) |
| Gaussian processes ([Rasmussen and Williams 2006](https://doi.org/10.7551/mitpress/3206.001.0001)) | uncertain drives after the data (Explorer) | [docs](https://gaussianprocess.org/gpml/) |
| Optimal partitioning ([Jackson et al. 2005](https://doi.org/10.1109/LSP.2001.838216)) | changepoints (Explorer, `rust/cpdust`) | [docs](https://arxiv.org/abs/math/0309285) |
| PELT ([Killick et al. 2012](https://doi.org/10.1080/01621459.2012.737745)) | changepoints: the reference the pruning is tested against | [docs](https://arxiv.org/abs/1101.1438) |
| DUST ([Runge et al. 2025](https://doi.org/10.48550/arXiv.2507.02467)) | changepoints: the pruning | [docs](https://github.com/vrunge/dust) |
| MBIC ([Zhang and Siegmund 2007](https://doi.org/10.1111/j.1541-0420.2006.00662.x)) | changepoints: the penalty | [docs](https://cran.r-project.org/package=changepoint) |
| M4 ([Jugel et al. 2014](https://doi.org/10.14778/2732951.2732953)) | plot decimation in the Explorer | — |
| [SBML2LaTeX](https://github.com/draeger-lab/SBML2LaTeX) ([Dräger et al. 2009](https://doi.org/10.1093/bioinformatics/btp170)) | the Explorer's formulas in LaTeX (external, GPL-3.0) | [docs](https://github.com/draeger-lab/SBML2LaTeX#readme) |
| [KaTeX](https://github.com/KaTeX/KaTeX) | typesetting the Explorer's formulas (bundled, MIT) | [docs](https://katex.org/docs/supported.html) |
| [sbmlsim-web](https://github.com/matthiaskoenig/sbmlsim-web) | the Explorer's web app of a run (bundled with sbmlsim, MIT) | [docs](https://matthiaskoenig.github.io/sbmlsim-web/) |

## Documentation site (loaded from a CDN, not distributed)

| Library | Version | License | Used for |
|---|---|---|---|
| KaTeX | 0.16.0 | MIT | Mathematics in the documentation |
| Mermaid | 10 | MIT | Diagrams in the documentation |

The site is built with Zensical (MIT), mkdocstrings and pymdown-extensions (build tools). The published site contains
the Zensical theme's assets, including the Lucide icons (ISC) and Font Awesome Free icons (icons CC BY 4.0, fonts SIL
OFL 1.1, code MIT), under their own licenses as noted in the site files.

## Inputs and data

The repository contains no measured data. The example project (`phoskintime example`) writes invented curves; the
KinOpt and TFOpt workbooks it reads are produced by two separate BSD-3-Clause tools,
[KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)) and
[TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)).

# Cite

## PhosKinTime

The citation metadata of PhosKinTime is [CITATION.cff](https://github.com/bibymaths/phoskintime/blob/develop/CITATION.cff)
(GitHub's "Cite this repository" button reads it).

Mishra, A. (2026). phoskintime: ODE-based modeling of phosphorylation kinetics and transcriptional time-series
(version 0.7.0a1) [Computer software]. <https://github.com/bibymaths/phoskintime>

```bibtex
@software{mishra_phoskintime,
  author  = {Mishra, Abhinav},
  title   = {phoskintime: ODE-based modeling of phosphorylation kinetics and transcriptional time-series},
  version = {0.7.0a1},
  year    = {2026},
  doi     = {10.5281/zenodo.24679580},
  url     = {https://github.com/bibymaths/phoskintime}
}
```

| Zenodo record | DOI |
|---|---|
| all versions | [10.5281/zenodo.15334702](https://doi.org/10.5281/zenodo.15334702) |
| version 0.7.0a1 | [10.5281/zenodo.24679580](https://doi.org/10.5281/zenodo.24679580) |
| version 0.4.0 | [10.5281/zenodo.15351017](https://doi.org/10.5281/zenodo.15351017) |

Cite the DOI of the version you ran; `metadata.json` of a run records it.

## What to cite for a run

Cite PhosKinTime and the works behind the parts your run used. Every work the code cites, verified by its DOI, is on [References in the code](references.md).

| if you used | also cite |
|---|---|
| any fit or simulation (default engine) | [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)), [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026), [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)), [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)), [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)), [SBML](https://github.com/sbmlteam/sbml-specifications) ([Keating et al. 2020](https://doi.org/10.15252/msb.20199110)), [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)), [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)), [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)), PCHIP interpolation ([Fritsch and Carlson 1980](https://doi.org/10.1137/0717021)), [SciPy](https://github.com/scipy/scipy) ([Virtanen et al. 2020](https://doi.org/10.1038/s41592-019-0686-2)), [NumPy](https://github.com/numpy/numpy) ([Harris et al. 2020](https://doi.org/10.1038/s41586-020-2649-2)) |
| the second fit engine (`fit_engine = "pypesto"`) | [pyPESTO](https://github.com/ICB-DCM/pyPESTO) ([Schälte et al. 2023](https://doi.org/10.1093/bioinformatics/btad711)), [AMICI](https://github.com/AMICI-dev/AMICI) ([Fröhlich et al. 2021](https://doi.org/10.1093/bioinformatics/btab227)), [fides](https://github.com/fides-dev/fides) ([Fröhlich and Sorger 2022](https://doi.org/10.1371/journal.pcbi.1010322)), [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)), [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)) |
| the MCMC posterior | [zeus](https://github.com/minaskar/zeus) ([Karamanis et al. 2021](https://doi.org/10.1093/mnras/stab2867); [Karamanis and Beutler 2021](https://doi.org/10.1007/s11222-021-10038-2)), [mpi4py](https://github.com/mpi4py/mpi4py) ([Dalcin and Fang 2021](https://doi.org/10.1109/MCSE.2021.3083216)), [h5py](https://github.com/h5py/h5py) |
| Morris sensitivity analysis | [SALib](https://github.com/SALib/SALib) ([Herman and Usher 2017](https://doi.org/10.21105/joss.00097); [Iwanaga et al. 2022](https://doi.org/10.18174/sesmo.18155)), Morris method ([Morris 1991](https://doi.org/10.1080/00401706.1991.10484804)) |
| temporal Sobol sensitivity (`analyze temporal`) | [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)), Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6); [Saltelli et al. 2010](https://doi.org/10.1016/j.cpc.2009.09.018)) |
| the standards archive and exports | [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)), [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)), [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24778724)), [SBGN / LibSBGN](https://github.com/sbgn/libsbgn) ([Le Novère et al. 2009](https://doi.org/10.1038/nbt.1558); [van Iersel et al. 2012](https://doi.org/10.1093/bioinformatics/bts270)), [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)), [CellML](https://github.com/cellml/cellml-specification) ([Clerx et al. 2020](https://doi.org/10.1515/jib-2020-0021)), [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml) ([König 2026](https://doi.org/10.5281/zenodo.25330826)), [libCellML](https://github.com/cellml/libcellml) ([libCellML Contributors 2026](https://doi.org/10.5281/zenodo.23490502)), [PEtab](https://github.com/PEtab-dev/PEtab) ([Schmiester et al. 2021](https://doi.org/10.1371/journal.pcbi.1008646)) |
| KinOpt or TFOpt result workbooks | [KinOpt](https://github.com/bibymaths/KinOpt) ([Mishra 2026](https://doi.org/10.5281/zenodo.24676890)), [TFOpt](https://github.com/bibymaths/TFOpt) ([Normann and Mishra 2026](https://doi.org/10.5281/zenodo.24690567)) |
| CollecTRI interactions or signs | [CollecTRI](https://github.com/saezlab/CollecTRI) ([Müller-Dott et al. 2023](https://doi.org/10.1093/nar/gkad841)) |
| preprocessing (`prep`) | [MyGene.info (mygene)](https://github.com/biothings/mygene.py) ([Xin et al. 2016](https://doi.org/10.1186/s13059-016-0953-9)), [pandas](https://github.com/pandas-dev/pandas) ([McKinney 2010](https://doi.org/10.25080/Majora-92bf1922-00a)) |
| figures, tables and subnetworks | [Matplotlib](https://github.com/matplotlib/matplotlib) ([Hunter 2007](https://doi.org/10.1109/MCSE.2007.55)), [seaborn](https://github.com/mwaskom/seaborn) ([Waskom 2021](https://doi.org/10.21105/joss.03021)), [pandas](https://github.com/pandas-dev/pandas) ([McKinney 2010](https://doi.org/10.25080/Majora-92bf1922-00a)), [NetworkX](https://github.com/networkx/networkx) ([Hagberg et al. 2008](https://doi.org/10.25080/TCWV9851)), [Numba](https://github.com/numba/numba) ([Lam et al. 2015](https://doi.org/10.1145/2833157.2833162)) |

## Tools, standards and methods

| tool or method (publication) | used for | documentation |
|---|---|---|
| [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) ([König 2026](https://doi.org/10.5281/zenodo.25436874)) | SBML model creation | [docs](https://matthiaskoenig.github.io/sbmlutils/), [tutorial](https://matthiaskoenig.github.io/sbmlutils/creation/) |
| [pymetadata](https://github.com/matthiaskoenig/pymetadata) ([König 2026](https://doi.org/10.5281/zenodo.25068557)) | annotations and COMBINE archives | [docs](https://matthiaskoenig.github.io/pymetadata/), [tutorial](https://matthiaskoenig.github.io/pymetadata/omex/) |
| [libsbgnpy](https://github.com/matthiaskoenig/libsbgnpy) ([König 2026](https://doi.org/10.5281/zenodo.25067948)) | SBGN-ML maps and their validation | [docs](https://matthiaskoenig.github.io/libsbgnpy/) |
| [sbmlode](https://github.com/matthiaskoenig/sbmlode) ([König 2026](https://doi.org/10.5281/zenodo.24778724)) | ordinary differential equations of SBML models | [docs](https://matthiaskoenig.github.io/sbmlode/), [tutorial](https://matthiaskoenig.github.io/sbmlode/formats/) |
| [sbml2cellml](https://github.com/matthiaskoenig/sbml2cellml) ([König 2026](https://doi.org/10.5281/zenodo.25330826)) | CellML export | [docs](https://matthiaskoenig.github.io/sbml2cellml/), [tutorial](https://matthiaskoenig.github.io/sbml2cellml/conversion/) |
| [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)) | fit, profiles, posterior, experiments, sensitivity | [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/tutorial/) |
| [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (König 2026) | sbmlsim's engine | [docs](https://matthiaskoenig.github.io/sbmlsim-core/), [tutorial](https://matthiaskoenig.github.io/sbmlsim-core/simulating/) |
| [libRoadRunner](https://github.com/sys-bio/roadrunner) ([Welsh et al. 2023](https://doi.org/10.1093/bioinformatics/btac770)) | SBML simulation | [docs](https://libroadrunner.readthedocs.io/en/latest/), [tutorial](https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html) |
| [SUNDIALS CVODE](https://github.com/LLNL/sundials) ([Hindmarsh et al. 2005](https://doi.org/10.1145/1089014.1089020)) | the ODE integrator of libRoadRunner and AMICI | [docs](https://sundials.readthedocs.io/en/latest/cvode/index.html) |
| [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)) | SBML reading, writing and consistency checks | [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/) |
| [SBML](https://github.com/sbmlteam/sbml-specifications) ([Keating et al. 2020](https://doi.org/10.15252/msb.20199110)) | the model format | [docs](https://sbml.org/documents/specifications/) |
| [COMBINE archive (OMEX)](https://github.com/combine-org/combine-specifications) ([Bergmann et al. 2014](https://doi.org/10.1186/s12859-014-0369-z)) | the standards archive | [docs](https://co.mbine.org/standards/omex/) |
| [SBGN / LibSBGN](https://github.com/sbgn/libsbgn) ([Le Novère et al. 2009](https://doi.org/10.1038/nbt.1558); [van Iersel et al. 2012](https://doi.org/10.1093/bioinformatics/bts270)) | the model's maps | [docs](https://sbgn.github.io/), [tutorial](https://sbgn.github.io/learning) |
| [CellML](https://github.com/cellml/cellml-specification) ([Clerx et al. 2020](https://doi.org/10.1515/jib-2020-0021)) | the CellML export | [docs](https://www.cellml.org/specifications) |
| [libCellML](https://github.com/cellml/libcellml) ([libCellML Contributors 2026](https://doi.org/10.5281/zenodo.23490502)) | CellML validation | [docs](https://libcellml.org/) |
| [libSEDML](https://github.com/fbergmann/libSEDML) (Bergmann) | the SED-ML document of the standards archive | [docs](https://github.com/fbergmann/libSEDML) |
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
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) ([Pedregosa et al. 2011](https://jmlr.org/papers/v12/pedregosa11a.html)) | Gaussian processes of the app's Explorer | [docs](https://scikit-learn.org/stable/modules/gaussian_process.html) |
| Gaussian processes ([Rasmussen and Williams 2006](https://doi.org/10.7551/mitpress/3206.001.0001)) | uncertain drives after the data (Explorer) | [docs](https://gaussianprocess.org/gpml/) |
| Optimal partitioning ([Jackson et al. 2005](https://doi.org/10.1109/LSP.2001.838216)) | changepoints (Explorer, `rust/cpdust`) | [docs](https://arxiv.org/abs/math/0309285) |
| PELT ([Killick et al. 2012](https://doi.org/10.1080/01621459.2012.737745)) | changepoints: the reference the pruning is tested against | [docs](https://arxiv.org/abs/1101.1438) |
| DUST ([Runge et al. 2025](https://doi.org/10.48550/arXiv.2507.02467)) | changepoints: the pruning | [docs](https://github.com/vrunge/dust) |
| MBIC ([Zhang and Siegmund 2007](https://doi.org/10.1111/j.1541-0420.2006.00662.x)) | changepoints: the penalty | [docs](https://cran.r-project.org/package=changepoint) |
| M4 ([Jugel et al. 2014](https://doi.org/10.14778/2732951.2732953)) | plot decimation in the Explorer | — |
| [SBML2LaTeX](https://github.com/draeger-lab/SBML2LaTeX) ([Dräger et al. 2009](https://doi.org/10.1093/bioinformatics/btp170)) | the Explorer's formulas in LaTeX (external, GPL-3.0) | [docs](https://github.com/draeger-lab/SBML2LaTeX#readme) |
| [KaTeX](https://github.com/KaTeX/KaTeX) | typesetting the Explorer's formulas (bundled, MIT) | [docs](https://katex.org/docs/supported.html) |
| [uPlot](https://github.com/leeoniya/uPlot) | the app's plots (bundled, MIT) | [docs](https://github.com/leeoniya/uPlot#readme) |
| [SBML4Humans](https://github.com/matthiaskoenig/sbml4humans) | the Explorer's variable details follow it (MIT) | [docs](https://sbml4humans.de/) |
| [sbmlsim-web](https://github.com/matthiaskoenig/sbmlsim-web) | the Explorer's web app of a run (bundled with sbmlsim, MIT) | [docs](https://matthiaskoenig.github.io/sbmlsim-web/) |

Pinned versions, licences and release DOIs of the SBML ecosystem: [Standards and tools](standards.md#citing-the-tools).
An exported model's notes and a standards archive's `README.md` already carry citations of the tools that built it.

## References

- Bergmann, F. et al. (2026). python-libsbml, release 5.22.0. Zenodo. <https://doi.org/10.5281/zenodo.24744585>
- Bergmann, F. T. et al. (2014). COMBINE archive and OMEX format: one file to share all information to reproduce a modeling project. BMC Bioinformatics 15, 369. <https://doi.org/10.1186/s12859-014-0369-z>
- Bergmann, F. T. libSEDML: a library for reading, writing and manipulating SED-ML files (version 2.0.34). No DOI published.
- Bornstein, B. J. et al. (2008). LibSBML: an API library for SBML. Bioinformatics 24(6), 880-881. <https://doi.org/10.1093/bioinformatics/btn051>
- Clerx, M. et al. (2020). CellML 2.0. Journal of Integrative Bioinformatics 17(2-3), 20200021. <https://doi.org/10.1515/jib-2020-0021>
- Dalcin, L. and Fang, Y.-L. L. (2021). mpi4py: status update after 12 years of development. Computing in Science and Engineering 23(4), 47-54. <https://doi.org/10.1109/MCSE.2021.3083216>
- Fritsch, F. N. and Carlson, R. E. (1980). Monotone piecewise cubic interpolation. SIAM Journal on Numerical Analysis 17(2), 238-246. <https://doi.org/10.1137/0717021>
- Fröhlich, F. and Sorger, P. K. (2022). Fides: reliable trust-region optimization for parameter estimation of ordinary differential equation models. PLOS Computational Biology 18(7), e1010322. <https://doi.org/10.1371/journal.pcbi.1010322>
- Fröhlich, F. et al. (2021). AMICI: high-performance sensitivity analysis for large ordinary differential equation models. Bioinformatics 37(20), 3676-3677. <https://doi.org/10.1093/bioinformatics/btab227>
- Hagberg, A. A., Schult, D. A. and Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. Proceedings of the 7th Python in Science Conference, 11-15. <https://doi.org/10.25080/TCWV9851>
- Harris, C. R. et al. (2020). Array programming with NumPy. Nature 585(7825), 357-362. <https://doi.org/10.1038/s41586-020-2649-2>
- Herman, J. and Usher, W. (2017). SALib: an open-source Python library for sensitivity analysis. Journal of Open Source Software 2(9), 97. <https://doi.org/10.21105/joss.00097>
- Hindmarsh, A. C. et al. (2005). SUNDIALS: suite of nonlinear and differential/algebraic equation solvers. ACM Transactions on Mathematical Software 31(3), 363-396. <https://doi.org/10.1145/1089014.1089020>
- Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. Computing in Science and Engineering 9(3), 90-95. <https://doi.org/10.1109/MCSE.2007.55>
- Iwanaga, T., Usher, W. and Herman, J. (2022). Toward SALib 2.0: advancing the accessibility and interpretability of global sensitivity analyses. Socio-Environmental Systems Modelling 4, 18155. <https://doi.org/10.18174/sesmo.18155>
- Karamanis, M. and Beutler, F. (2021). Ensemble slice sampling. Statistics and Computing 31(5), 61. <https://doi.org/10.1007/s11222-021-10038-2>
- Karamanis, M., Beutler, F. and Peacock, J. A. (2021). zeus: a Python implementation of ensemble slice sampling for efficient Bayesian parameter inference. Monthly Notices of the Royal Astronomical Society 508(3), 3589-3603. <https://doi.org/10.1093/mnras/stab2867>
- Keating, S. M. et al. (2020). SBML Level 3: an extensible format for the exchange and reuse of biological models. Molecular Systems Biology 16(8), MSB199110. <https://doi.org/10.15252/msb.20199110>
- König, M. (2026). libsbgnpy: python library for SBGN (version 0.8.0). Zenodo. <https://doi.org/10.5281/zenodo.25067948>
- König, M. (2026). pymetadata are python utilities for working with metadata (version 0.10.0). Zenodo. <https://doi.org/10.5281/zenodo.25068557>
- König, M. (2026). sbml2cellml: conversion of SBML models to CellML (version 0.7.2). Zenodo. <https://doi.org/10.5281/zenodo.25330826>
- König, M. (2026). sbmlode: ordinary differential equations of SBML models (version 0.3.4). Zenodo. <https://doi.org/10.5281/zenodo.24778724>
- König, M. (2026). sbmlsim-core (version 0.99.0). No DOI published.
- König, M. (2026). sbmlsim: SBML simulation made easy (version 0.84.0). Zenodo. <https://doi.org/10.5281/zenodo.25401963>
- König, M. (2026). sbmlutils: Python utilities for SBML (version 0.28.0). Zenodo. <https://doi.org/10.5281/zenodo.25436874>
- Lam, S. K., Pitrou, A. and Seibert, S. (2015). Numba: a LLVM-based Python JIT compiler. Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC, 1-6. <https://doi.org/10.1145/2833157.2833162>
- Le Novère, N. et al. (2009). The Systems Biology Graphical Notation. Nature Biotechnology 27(8), 735-741. <https://doi.org/10.1038/nbt.1558>
- libCellML Contributors (2026). libCellML (version 0.7.2). Zenodo. <https://doi.org/10.5281/zenodo.23490502>
- McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the 9th Python in Science Conference, 56-61. <https://doi.org/10.25080/Majora-92bf1922-00a>
- Mishra, A. (2026). KinOpt: optimization-based estimation of cumulative kinase effects on substrate phosphorylation. Zenodo. <https://doi.org/10.5281/zenodo.24676890>
- Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. Technometrics 33(2), 161-174. <https://doi.org/10.1080/00401706.1991.10484804>
- Müller-Dott, S. et al. (2023). Expanding the coverage of regulons from high-confidence prior knowledge for accurate estimation of transcription factor activities. Nucleic Acids Research 51(20), 10934-10949. <https://doi.org/10.1093/nar/gkad841>
- Normann, P. L. and Mishra, A. (2026). TFOpt: optimization-based estimation of transcription-factor contributions to mRNA time-series expression. Zenodo. <https://doi.org/10.5281/zenodo.24690567>
- Saltelli, A. et al. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. Computer Physics Communications 181(2), 259-270. <https://doi.org/10.1016/j.cpc.2009.09.018>
- Schmiester, L. et al. (2021). PEtab: interoperable specification of parameter estimation problems in systems biology. PLOS Computational Biology 17(1), e1008646. <https://doi.org/10.1371/journal.pcbi.1008646>
- Schälte, Y. et al. (2023). pyPESTO: a modular and scalable tool for parameter estimation for dynamic models. Bioinformatics 39(11), btad711. <https://doi.org/10.1093/bioinformatics/btad711>
- Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models and their Monte Carlo estimates. Mathematics and Computers in Simulation 55(1-3), 271-280. <https://doi.org/10.1016/S0378-4754(00)00270-6>
- Türei, D. et al. (2021). Integrated intra- and intercellular signaling knowledge for multicellular omics analysis. Molecular Systems Biology 17(3), MSB20209923. <https://doi.org/10.15252/msb.20209923>
- Türei, D., Korcsmáros, T. and Saez-Rodriguez, J. (2016). OmniPath: guidelines and gateway for literature-curated signaling pathway resources. Nature Methods 13(12), 966-967. <https://doi.org/10.1038/nmeth.4077>
- van Iersel, M. P. et al. (2012). Software support for SBGN maps: SBGN-ML and LibSBGN. Bioinformatics 28(15), 2016-2021. <https://doi.org/10.1093/bioinformatics/bts270>
- Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods 17(3), 261-272. <https://doi.org/10.1038/s41592-019-0686-2>
- Waskom, M. L. (2021). seaborn: statistical data visualization. Journal of Open Source Software 6(60), 3021. <https://doi.org/10.21105/joss.03021>
- Welsh, C. et al. (2023). libRoadRunner 2.0: a high performance SBML simulation and analysis library. Bioinformatics 39(1), btac770. <https://doi.org/10.1093/bioinformatics/btac770>
- Xin, J. et al. (2016). High-performance web services for querying gene and variant annotation. Genome Biology 17, 91. <https://doi.org/10.1186/s13059-016-0953-9>

The Explorer's methods and its bundled libraries (not in the table of tools above):

- König, M. (2026). sbmlsim-web: web components for interactive SBML simulation. <https://github.com/matthiaskoenig/sbmlsim-web>
- Dräger, A. et al. (2009). SBML2LaTeX: conversion of SBML files into human-readable reports. Bioinformatics 25(11), 1455-1456. <https://doi.org/10.1093/bioinformatics/btp170>
- Jackson, B. et al. (2005). An algorithm for optimal partitioning of data on an interval. IEEE Signal Processing Letters 12(2), 105-108. <https://doi.org/10.1109/LSP.2001.838216>
- Jugel, U., Jerzak, Z., Hackenbroich, G. and Markl, V. (2014). M4: a visualization-oriented time series data aggregation. Proceedings of the VLDB Endowment 7(10), 797-808. <https://doi.org/10.14778/2732951.2732953>
- Killick, R., Fearnhead, P. and Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. Journal of the American Statistical Association 107(500), 1590-1598. <https://doi.org/10.1080/01621459.2012.737745>
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. Journal of Machine Learning Research 12, 2825-2830. <https://jmlr.org/papers/v12/pedregosa11a.html>
- Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press. <https://doi.org/10.7551/mitpress/3206.001.0001>
- Runge, V., Truong, C. and Querné, S. (2025). DUST: a duality-based pruning method for exact multiple change-point detection. arXiv:2507.02467. <https://doi.org/10.48550/arXiv.2507.02467>
- Zhang, N. R. and Siegmund, D. O. (2007). A modified Bayes information criterion with applications to the analysis of comparative genomic hybridization data. Biometrics 63(1), 22-32. <https://doi.org/10.1111/j.1541-0420.2006.00662.x>

## Work that uses PhosKinTime

This page lists no publications that used PhosKinTime: the repository records none. If you publish work that runs it,
please [open an issue](https://github.com/bibymaths/phoskintime/issues) with the reference.

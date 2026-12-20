"""The external tools and methods PhosKinTime runs on, and how each asks to be cited (owner decision PHASE_FINAL_ADD4,
"Credits").

Two tables, one source. ``TOOLS`` holds the versions, licences and release DOIs of the SBML ecosystem, used by the
exported models' notes (``sbml_model``), the README of a standards archive (``standards``), the docs page "Standards
and tools" and THIRD_PARTY.md. ``REFERENCES`` holds, for every external tool, standard and method, its GitHub
repository, its publication as "Author et al. YEAR" with the DOI, and its documentation and tutorial pages; the
"See Also" parts of the docstrings (``see_also``) and the docs page "Cite" (``reference_table``) are written from it.

The release DOIs were checked on Zenodo on 2026-12-02 for the versions pinned in pyproject.toml, and again on
2026-12-20 (Zenodo and DataCite) for sbmlutils 0.28.0, libsbgnpy 0.8.0, sbml2cellml 0.7.2, sbmlsim 0.84.0 and
python-libsbml 5.22.0; ``cite`` gives the release DOI of the installed version when it is the pinned one, and the
concept DOI (all versions) otherwise. The
publications (Crossref, Zenodo) and links of ``REFERENCES`` were checked on 2026-12-03.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

#: distribution -> (display name, role, pinned version, release DOI, concept DOI, licence, author/title text)
TOOLS: dict[str, dict[str, str]] = {
    "sbmlutils": {
        "name": "sbmlutils", "role": "SBML model creation (R1)", "version": "0.28.0",
        "doi": "10.5281/zenodo.25436874", "concept": "10.5281/zenodo.597149", "license": "MIT",
        "text": "König, M. (2026). sbmlutils: Python utilities for SBML"},
    "pymetadata": {
        "name": "pymetadata", "role": "annotations, identifiers.org validation, COMBINE archives (R2)",
        "version": "0.10.0", "doi": "10.5281/zenodo.25068557", "concept": "10.5281/zenodo.5308801", "license": "MIT",
        "text": "König, M. (2026). pymetadata are python utilities for working with metadata"},
    "libsbgnpy": {
        "name": "libsbgnpy", "role": "SBGN maps and their validation (R3)", "version": "0.8.0",
        "doi": "10.5281/zenodo.25067948", "concept": "10.5281/zenodo.597155", "license": "MIT",
        "text": "König, M. (2026). libsbgnpy: python library for SBGN"},
    "sbmlode": {
        "name": "sbmlode", "role": "the models' ordinary differential equations (R4)", "version": "0.3.4",
        "doi": "10.5281/zenodo.24778724", "concept": "10.5281/zenodo.23179199", "license": "MIT",
        "text": "König, M. (2026). sbmlode: ordinary differential equations of SBML models"},
    "sbml2cellml": {
        "name": "sbml2cellml", "role": "CellML export (R5)", "version": "0.7.2",
        "doi": "10.5281/zenodo.25330826", "concept": "10.5281/zenodo.22829187", "license": "MIT",
        "text": "König, M. (2026). sbml2cellml: conversion of SBML models to CellML"},
    "sbmlsim": {
        "name": "sbmlsim", "role": "fit, profiles, Laplace posterior, simulation experiments, sensitivity (R6)",
        "version": "0.84.0", "doi": "10.5281/zenodo.25401963", "concept": "10.5281/zenodo.3597770",
        "license": "MIT", "text": "König, M. (2026). sbmlsim: SBML simulation made easy"},
    "sbmlsim-core": {
        "name": "sbmlsim-core", "role": "sbmlsim's simulation engine", "version": "0.99.0", "doi": "",
        "concept": "", "license": "MIT (with bundled components under their own licences)",
        "text": "König, M. sbmlsim-core", "url": "https://github.com/matthiaskoenig/sbmlsim-core (no DOI published)"},
    "libroadrunner": {
        "name": "libRoadRunner", "role": "SBML simulation (CVODE)", "version": "2.12.0.post0.dev793",
        "doi": "10.1093/bioinformatics/btac770", "concept": "", "license": "Apache-2.0",
        "text": "Welsh C, Xu J, Smith L, König M, Choi K, Sauro HM. libRoadRunner 2.0: a high performance SBML "
                "simulation and analysis library. Bioinformatics. 2023;39(1):btac770"},
    "python-libsbml": {
        "name": "libSBML", "role": "SBML reading, writing and consistency checks", "version": "5.22.0",
        "doi": "10.5281/zenodo.24744585", "concept": "10.5281/zenodo.3975546", "license": "LGPL-2.1-or-later",
        "text": "Bergmann F, Hucka M, Beber ME, et al. python-libsbml"},
    "libcellml": {
        "name": "libCellML", "role": "CellML validation", "version": "0.7.2",
        "doi": "10.5281/zenodo.23490502", "concept": "10.5281/zenodo.6975548", "license": "Apache-2.0",
        "text": "libCellML Contributors. libCellML"},
    "python-libsedml": {
        "name": "libSEDML", "role": "the SED-ML document of the standards archive (R6)", "version": "2.0.34",
        "doi": "", "concept": "", "license": "BSD-2-Clause",
        "text": "Bergmann, F. T. libSEDML: a library for reading, writing and manipulating SED-ML files",
        "url": "https://github.com/fbergmann/libSEDML (no DOI published)"},
}


def installed(dist: str) -> str:
    """Installed version of a distribution, or ``"not installed"``."""
    try:
        return version(dist)
    except PackageNotFoundError:
        return "not installed"


def cite(dist: str) -> str:
    """The citation of a tool: its text, the installed version and the DOI (release DOI of the pinned version, the
    concept DOI alongside)."""
    t = TOOLS[dist]
    v = installed(dist)
    pinned = v == t["version"]
    parts = [f"{t['text']} (version {v})"]
    if t["doi"] and (pinned or not t["concept"]):
        parts.append(f"https://doi.org/{t['doi']}")
    if t["concept"]:
        parts.append(f"all versions: https://doi.org/{t['concept']}")
    if t.get("url"):
        parts.append(t["url"])
    return ". ".join(parts) + "."


def markdown_table() -> str:
    """The tools as a Markdown table (tool with repository and publication, version, role, licence, citation)."""
    lines = ["| tool | version | role in PhosKinTime | licence | citation |", "|---|---|---|---|---|"]
    for dist, t in TOOLS.items():
        lines.append(f"| {credit(dist)} | {t['version']} | {t['role']} | {t['license']} | {cite(dist)} |")
    return "\n".join(lines)


def _ref(name, github="", pubs=(), docs="", tutorial="", role="", topics=None):
    return {"name": name, "github": github, "pubs": tuple(pubs), "docs": docs, "tutorial": tutorial, "role": role,
            "topics": dict(topics or {})}


def _pub(short, doi, full):
    return {"short": short, "doi": doi, "full": full}


_GH = "https://github.com/"
_KOENIG = "https://matthiaskoenig.github.io/"


def _koenig(dist, repo, role, tutorial="", topics=None):
    """A König tool without a paper: its release (Zenodo) is the citable work."""
    t = TOOLS[dist]
    full = f"König, M. (2026). {t['text'].split('). ', 1)[1]} (version {t['version']}). Zenodo."
    return _ref(t["name"], _GH + "matthiaskoenig/" + repo, [_pub("König 2026", t["doi"], full)],
                _KOENIG + repo + "/", tutorial, role, topics)


#: key (the distribution name where there is one) -> name, GitHub repository, publications, documentation, tutorial,
#: role. A method without a repository of its own has an empty "github"; a tool without a publication has no "pubs".
REFERENCES: dict[str, dict] = {
    "sbmlutils": _koenig("sbmlutils", "sbmlutils", "SBML model creation", _KOENIG + "sbmlutils/creation/"),
    "pymetadata": _koenig("pymetadata", "pymetadata", "annotations and COMBINE archives",
                          _KOENIG + "pymetadata/omex/", {"annotations": _KOENIG + "pymetadata/annotations/"}),
    "libsbgnpy": _koenig("libsbgnpy", "libsbgnpy", "SBGN-ML maps and their validation"),
    "sbmlode": _koenig("sbmlode", "sbmlode", "ordinary differential equations of SBML models",
                       _KOENIG + "sbmlode/formats/"),
    "sbml2cellml": _koenig("sbml2cellml", "sbml2cellml", "CellML export", _KOENIG + "sbml2cellml/conversion/"),
    "sbmlsim": _koenig("sbmlsim", "sbmlsim", "fit, profiles, posterior, experiments, sensitivity",
                       _KOENIG + "sbmlsim/tutorial/",
                       {name: f"{_KOENIG}sbmlsim/{name}/" for name in
                        ("fitting", "identifiability", "uncertainty", "experiments", "simulation", "sensitivity",
                         "petab", "webapp")}),
    "sbmlsim-core": _ref("sbmlsim-core", _GH + "matthiaskoenig/sbmlsim-core",
                         [_pub("König 2026", "", f"König, M. (2026). sbmlsim-core (version "
                                                    f"{TOOLS['sbmlsim-core']['version']}). No DOI published.")],
                         _KOENIG + "sbmlsim-core/", _KOENIG + "sbmlsim-core/simulating/", "sbmlsim's engine"),
    "libroadrunner": _ref(
        "libRoadRunner", _GH + "sys-bio/roadrunner",
        [_pub("Welsh et al. 2023", "10.1093/bioinformatics/btac770",
              "Welsh, C. et al. (2023). libRoadRunner 2.0: a high performance SBML simulation and analysis library. "
              "Bioinformatics 39(1), btac770.")],
        "https://libroadrunner.readthedocs.io/en/latest/",
        "https://libroadrunner.readthedocs.io/en/latest/tutorial/tutorial.html", "SBML simulation"),
    "sundials": _ref(
        "SUNDIALS CVODE", _GH + "LLNL/sundials",
        [_pub("Hindmarsh et al. 2005", "10.1145/1089014.1089020",
              "Hindmarsh, A. C. et al. (2005). SUNDIALS: suite of nonlinear and differential/algebraic equation "
              "solvers. ACM Transactions on Mathematical Software 31(3), 363-396.")],
        "https://sundials.readthedocs.io/en/latest/cvode/index.html", "",
        "the ODE integrator of libRoadRunner and AMICI"),
    "python-libsbml": _ref(
        "libSBML", _GH + "sbmlteam/libsbml",
        [_pub("Bornstein et al. 2008", "10.1093/bioinformatics/btn051",
              "Bornstein, B. J. et al. (2008). LibSBML: an API library for SBML. Bioinformatics 24(6), 880-881."),
         _pub("Bergmann et al. 2026", "10.5281/zenodo.24744585",
              "Bergmann, F. et al. (2026). python-libsbml, release 5.22.0. Zenodo.")],
        "https://sbml.org/software/libsbml/", "https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/",
        "SBML reading, writing and consistency checks"),
    "sbml": _ref(
        "SBML", _GH + "sbmlteam/sbml-specifications",
        [_pub("Keating et al. 2020", "10.15252/msb.20199110",
              "Keating, S. M. et al. (2020). SBML Level 3: an extensible format for the exchange and reuse of "
              "biological models. Molecular Systems Biology 16(8), MSB199110.")],
        "https://sbml.org/documents/specifications/", "", "the model format"),
    "combine": _ref(
        "COMBINE archive (OMEX)", _GH + "combine-org/combine-specifications",
        [_pub("Bergmann et al. 2014", "10.1186/s12859-014-0369-z",
              "Bergmann, F. T. et al. (2014). COMBINE archive and OMEX format: one file to share all information to "
              "reproduce a modeling project. BMC Bioinformatics 15, 369.")],
        "https://co.mbine.org/standards/omex/", "", "the standards archive"),
    "sbgn": _ref(
        "SBGN / LibSBGN", _GH + "sbgn/libsbgn",
        [_pub("Le Novère et al. 2009", "10.1038/nbt.1558",
              "Le Novère, N. et al. (2009). The Systems Biology Graphical Notation. Nature Biotechnology 27(8), "
              "735-741."),
         _pub("van Iersel et al. 2012", "10.1093/bioinformatics/bts270",
              "van Iersel, M. P. et al. (2012). Software support for SBGN maps: SBGN-ML and LibSBGN. Bioinformatics "
              "28(15), 2016-2021.")],
        "https://sbgn.github.io/", "https://sbgn.github.io/learning", "the model's maps"),
    "cellml": _ref(
        "CellML", _GH + "cellml/cellml-specification",
        [_pub("Clerx et al. 2020", "10.1515/jib-2020-0021",
              "Clerx, M. et al. (2020). CellML 2.0. Journal of Integrative Bioinformatics 17(2-3), 20200021.")],
        "https://www.cellml.org/specifications", "", "the CellML export"),
    "libcellml": _ref(
        "libCellML", _GH + "cellml/libcellml",
        [_pub("libCellML Contributors 2026", "10.5281/zenodo.23490502",
              "libCellML Contributors (2026). libCellML (version 0.7.2). Zenodo.")],
        "https://libcellml.org/", "", "CellML validation"),
    "python-libsedml": _ref(
        "libSEDML", _GH + "fbergmann/libSEDML",
        [_pub("Bergmann", "", "Bergmann, F. T. libSEDML: a library for reading, writing and manipulating SED-ML "
              "files (version 2.0.34). No DOI published.")],
        "https://github.com/fbergmann/libSEDML", "", "the SED-ML document of the standards archive"),
    "amici": _ref(
        "AMICI", _GH + "AMICI-dev/AMICI",
        [_pub("Fröhlich et al. 2021", "10.1093/bioinformatics/btab227",
              "Fröhlich, F. et al. (2021). AMICI: high-performance sensitivity analysis for large ordinary "
              "differential equation models. Bioinformatics 37(20), 3676-3677.")],
        "https://amici.readthedocs.io/en/latest/", "https://amici.readthedocs.io/en/latest/python_examples.html",
        "sensitivities of the second fit engine"),
    "pypesto": _ref(
        "pyPESTO", _GH + "ICB-DCM/pyPESTO",
        [_pub("Schälte et al. 2023", "10.1093/bioinformatics/btad711",
              "Schälte, Y. et al. (2023). pyPESTO: a modular and scalable tool for parameter estimation for dynamic "
              "models. Bioinformatics 39(11), btad711.")],
        "https://pypesto.readthedocs.io/en/latest/", "https://pypesto.readthedocs.io/en/latest/example.html",
        "the second fit engine"),
    "fides": _ref(
        "fides", _GH + "fides-dev/fides",
        [_pub("Fröhlich and Sorger 2022", "10.1371/journal.pcbi.1010322",
              "Fröhlich, F. and Sorger, P. K. (2022). Fides: reliable trust-region optimization for parameter "
              "estimation of ordinary differential equation models. PLOS Computational Biology 18(7), e1010322.")],
        "https://fides-optimizer.readthedocs.io/en/latest/", "", "the optimiser of the second fit engine"),
    "petab": _ref(
        "PEtab", _GH + "PEtab-dev/PEtab",
        [_pub("Schmiester et al. 2021", "10.1371/journal.pcbi.1008646",
              "Schmiester, L. et al. (2021). PEtab: interoperable specification of parameter estimation problems in "
              "systems biology. PLOS Computational Biology 17(1), e1008646.")],
        "https://petab.readthedocs.io/en/latest/", "https://petab.readthedocs.io/en/latest/v2/tutorial/tutorial.html",
        "the fit problem's exchange format",
        {"v1": "https://petab.readthedocs.io/en/latest/v1/tutorial/tutorial.html"}),
    "zeus": _ref(
        "zeus", _GH + "minaskar/zeus",
        [_pub("Karamanis et al. 2021", "10.1093/mnras/stab2867",
              "Karamanis, M., Beutler, F. and Peacock, J. A. (2021). zeus: a Python implementation of ensemble slice "
              "sampling for efficient Bayesian parameter inference. Monthly Notices of the Royal Astronomical Society "
              "508(3), 3589-3603."),
         _pub("Karamanis and Beutler 2021", "10.1007/s11222-021-10038-2",
              "Karamanis, M. and Beutler, F. (2021). Ensemble slice sampling. Statistics and Computing 31(5), 61.")],
        "https://zeus-mcmc.readthedocs.io/en/latest/", "https://zeus-mcmc.readthedocs.io/en/latest/cookbook.html",
        "MCMC posterior"),
    "salib": _ref(
        "SALib", _GH + "SALib/SALib",
        [_pub("Herman and Usher 2017", "10.21105/joss.00097",
              "Herman, J. and Usher, W. (2017). SALib: an open-source Python library for sensitivity analysis. "
              "Journal of Open Source Software 2(9), 97."),
         _pub("Iwanaga et al. 2022", "10.18174/sesmo.18155",
              "Iwanaga, T., Usher, W. and Herman, J. (2022). Toward SALib 2.0: advancing the accessibility and "
              "interpretability of global sensitivity analyses. Socio-Environmental Systems Modelling 4, 18155.")],
        "https://salib.readthedocs.io/en/latest/", "https://salib.readthedocs.io/en/latest/user_guide/basics.html",
        "Morris sensitivity analysis"),
    "morris": _ref(
        "Morris method", "",
        [_pub("Morris 1991", "10.1080/00401706.1991.10484804",
              "Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. "
              "Technometrics 33(2), 161-174.")],
        "https://salib.readthedocs.io/en/latest/user_guide/basics.html", "", "elementary-effects screening"),
    "sobol": _ref(
        "Sobol indices", "",
        [_pub("Sobol 2001", "10.1016/S0378-4754(00)00270-6",
              "Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models and their Monte "
              "Carlo estimates. Mathematics and Computers in Simulation 55(1-3), 271-280."),
         _pub("Saltelli et al. 2010", "10.1016/j.cpc.2009.09.018",
              "Saltelli, A. et al. (2010). Variance based sensitivity analysis of model output. Design and estimator "
              "for the total sensitivity index. Computer Physics Communications 181(2), 259-270.")],
        "https://matthiaskoenig.github.io/sbmlsim/sensitivity/", "", "variance-based sensitivity"),
    "pchip": _ref(
        "PCHIP interpolation", "",
        [_pub("Fritsch and Carlson 1980", "10.1137/0717021",
              "Fritsch, F. N. and Carlson, R. E. (1980). Monotone piecewise cubic interpolation. SIAM Journal on "
              "Numerical Analysis 17(2), 238-246.")],
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html", "",
        "the kinase drive"),
    "scipy": _ref(
        "SciPy", _GH + "scipy/scipy",
        [_pub("Virtanen et al. 2020", "10.1038/s41592-019-0686-2",
              "Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. "
              "Nature Methods 17(3), 261-272.")],
        "https://docs.scipy.org/doc/scipy/", "https://docs.scipy.org/doc/scipy/tutorial/index.html",
        "numerics and statistics"),
    "numpy": _ref(
        "NumPy", _GH + "numpy/numpy",
        [_pub("Harris et al. 2020", "10.1038/s41586-020-2649-2",
              "Harris, C. R. et al. (2020). Array programming with NumPy. Nature 585(7825), 357-362.")],
        "https://numpy.org/doc/stable/", "https://numpy.org/doc/stable/user/index.html", "arrays"),
    "numba": _ref(
        "Numba", _GH + "numba/numba",
        [_pub("Lam et al. 2015", "10.1145/2833157.2833162",
              "Lam, S. K., Pitrou, A. and Seibert, S. (2015). Numba: a LLVM-based Python JIT compiler. Proceedings of "
              "the Second Workshop on the LLVM Compiler Infrastructure in HPC, 1-6.")],
        "https://numba.readthedocs.io/en/stable/", "https://numba.readthedocs.io/en/stable/user/5minguide.html",
        "compiled kernels"),
    "pandas": _ref(
        "pandas", _GH + "pandas-dev/pandas",
        [_pub("McKinney 2010", "10.25080/Majora-92bf1922-00a",
              "McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the 9th "
              "Python in Science Conference, 56-61.")],
        "https://pandas.pydata.org/docs/", "https://pandas.pydata.org/docs/user_guide/index.html", "tables"),
    "matplotlib": _ref(
        "Matplotlib", _GH + "matplotlib/matplotlib",
        [_pub("Hunter 2007", "10.1109/MCSE.2007.55",
              "Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. Computing in Science and Engineering "
              "9(3), 90-95.")],
        "https://matplotlib.org/stable/", "https://matplotlib.org/stable/tutorials/index.html", "figures"),
    "seaborn": _ref(
        "seaborn", _GH + "mwaskom/seaborn",
        [_pub("Waskom 2021", "10.21105/joss.03021",
              "Waskom, M. L. (2021). seaborn: statistical data visualization. Journal of Open Source Software 6(60), "
              "3021.")],
        "https://seaborn.pydata.org/", "https://seaborn.pydata.org/tutorial.html", "figures"),
    "networkx": _ref(
        "NetworkX", _GH + "networkx/networkx",
        [_pub("Hagberg et al. 2008", "10.25080/TCWV9851",
              "Hagberg, A. A., Schult, D. A. and Swart, P. J. (2008). Exploring network structure, dynamics, and "
              "function using NetworkX. Proceedings of the 7th Python in Science Conference, 11-15.")],
        "https://networkx.org/", "https://networkx.org/documentation/stable/tutorial.html", "graphs"),
    "mpi4py": _ref(
        "mpi4py", _GH + "mpi4py/mpi4py",
        [_pub("Dalcin and Fang 2021", "10.1109/MCSE.2021.3083216",
              "Dalcin, L. and Fang, Y.-L. L. (2021). mpi4py: status update after 12 years of development. Computing "
              "in Science and Engineering 23(4), 47-54.")],
        "https://mpi4py.readthedocs.io/en/stable/", "https://mpi4py.readthedocs.io/en/stable/tutorial.html",
        "parallel chains"),
    "h5py": _ref("h5py", _GH + "h5py/h5py", [], "https://docs.h5py.org/en/stable/",
                 "https://docs.h5py.org/en/stable/quick.html", "chain checkpoints"),
    "mygene": _ref(
        "MyGene.info (mygene)", _GH + "biothings/mygene.py",
        [_pub("Xin et al. 2016", "10.1186/s13059-016-0953-9",
              "Xin, J. et al. (2016). High-performance web services for querying gene and variant annotation. Genome "
              "Biology 17, 91.")],
        "https://docs.mygene.info/projects/mygene-py/en/latest/", "", "gene symbols in preprocessing"),
    "collectri": _ref(
        "CollecTRI", _GH + "saezlab/CollecTRI",
        [_pub("Müller-Dott et al. 2023", "10.1093/nar/gkad841",
              "Müller-Dott, S. et al. (2023). Expanding the coverage of regulons from high-confidence prior knowledge "
              "for accurate estimation of transcription factor activities. Nucleic Acids Research 51(20), "
              "10934-10949.")],
        "https://github.com/saezlab/CollecTRI#readme", "", "TF-target interactions and their signs"),
    "omnipath": _ref(
        "OmniPath", _GH + "saezlab/omnipath",
        [_pub("Türei et al. 2016", "10.1038/nmeth.4077",
              "Türei, D., Korcsmáros, T. and Saez-Rodriguez, J. (2016). OmniPath: guidelines and gateway for "
              "literature-curated signaling pathway resources. Nature Methods 13(12), 966-967."),
         _pub("Türei et al. 2021", "10.15252/msb.20209923",
              "Türei, D. et al. (2021). Integrated intra- and intercellular signaling knowledge for multicellular "
              "omics analysis. Molecular Systems Biology 17(3), MSB20209923.")],
        "https://omnipath.readthedocs.io/en/latest/", "https://omnipath.readthedocs.io/en/latest/api.html",
        "enzyme-substrate data (an archived developer tool)"),
    "kinopt": _ref(
        "KinOpt", _GH + "bibymaths/KinOpt",
        [_pub("Mishra 2026", "10.5281/zenodo.24676890",
              "Mishra, A. (2026). KinOpt: optimization-based estimation of cumulative kinase effects on substrate "
              "phosphorylation. Zenodo.")],
        "https://bibymaths.github.io/KinOpt/", "", "kinase-phosphosite weights (external)"),
    "tfopt": _ref(
        "TFOpt", _GH + "bibymaths/TFOpt",
        [_pub("Normann and Mishra 2026", "10.5281/zenodo.24690567",
              "Normann, P. L. and Mishra, A. (2026). TFOpt: optimization-based estimation of transcription-factor "
              "contributions to mRNA time-series expression. Zenodo.")],
        "https://bibymaths.github.io/TFOpt/", "", "TF-target weights (external)"),
}


def _link(text: str, url: str) -> str:
    return f"[{text}]({url})" if url else text


def bracket(key: str) -> str:
    """The publications of a reference as "(Author et al. YEAR; ...)", each linked to its DOI; "" without one."""
    pubs = REFERENCES[key]["pubs"]
    if not pubs:
        return ""
    return "(" + "; ".join(_link(p["short"], "https://doi.org/" + p["doi"] if p["doi"] else "") for p in pubs) + ")"


def credit(key: str) -> str:
    """The credit line of a tool in Markdown: its GitHub repository and, in brackets, its publication."""
    r = REFERENCES[key]
    return " ".join(x for x in (_link(r["name"], r["github"]), bracket(key)) if x)


def see_also(*keys: str) -> str:
    """The "See Also" part of a docstring (Google style, unindented) for the given references. A key may name a
    topic page of the documentation as the tutorial, e.g. ``"sbmlsim:fitting"``."""
    lines = ["See Also:"]
    for key in keys:
        key, _, topic = key.partition(":")
        r = REFERENCES[key]
        links = [_link("docs", r["docs"])] if r["docs"] else []
        tutorial = r["topics"][topic] if topic else r["tutorial"]
        if tutorial and tutorial != r["docs"]:
            links.append(_link("tutorial", tutorial))
        lines.append(f"    - {credit(key)}:")
        lines.append("      " + ", ".join(links))
    return "\n".join(lines)


def reference_table(keys=None) -> str:
    """The references (all, or those of ``keys``) as a Markdown table (tool or method with its publication, role,
    documentation)."""
    lines = ["| tool or method (publication) | used for | documentation |", "|---|---|---|"]
    for key in (REFERENCES if keys is None else keys):
        r = REFERENCES[key]
        links = [_link("docs", r["docs"])] + ([_link("tutorial", r["tutorial"])] if r["tutorial"] else [])
        lines.append(f"| {credit(key)} | {r['role']} | {', '.join(links)} |")
    return "\n".join(lines)


def bibliography() -> str:
    """The publications of ``REFERENCES`` as a Markdown list, in alphabetical order."""
    pubs = sorted((p for r in REFERENCES.values() for p in r["pubs"]), key=lambda p: p["full"].casefold())
    return "\n".join(f"- {p['full']}" + (f" <https://doi.org/{p['doi']}>" if p["doi"] else "") for p in pubs)

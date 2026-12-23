"""Simulation experiments and global sensitivity of a model in sbmlsim (R6, owner decision PHASE_FINAL_ADD4).

sbmlsim 0.63 neither reads nor writes SED-ML (owner decision 2026-12-02: describe the experiments as sbmlsim's own
simulations). Each experiment is an ``sbmlsim.simulation.Simulation`` written as JSON (``Simulation.to_dict``), which
sbmlsim reads back (``Simulation.from_dict``) and runs on the SBML model alone, with no PhosKinTime code:

- ``timecourse``: the model at its parameter values (θ̂ for a fitted run) at the observation times and on a dense grid;
- ``d5_<parameter>``: design D5 of T1.6 (``phoskintime.networkmodel.uncertainty.experiment_design``) as perturbations: each kinase inhibited
  to 50 % (``ck_<kinase>`` × 0.5) and each gene's transcription halved (``A_<gene>`` × 0.5), one simulation each, as
  a change of the parameter before the model is initialised.

``global_sensitivity`` runs a Morris or Sobol design of sbmlsim over parameters of the model (uniform within
± ``relative`` of their values) and returns the indices of the species amounts per time point as sbmlsim's own
``sbmlsim.sensitivity.SensitivityResult`` (``sbmlsim.sensitivity.indices``), an xarray Dataset of one variable
``y_<species>.<index>`` over ``(parameter, time)``.

That result is a dense 4-D rectangle (observable x index x parameter x time): on the 206-gene benchmark model 448 x 4 x 1094 x 15
values. ``write_sensitivity`` writes it as compressed netCDF4 (``SensitivityResult.to_netcdf``), which stores the
tensor once with its coordinate labels; ``sensitivity_frame`` is the same values as the long table
(observable, parameter, time, index, value) for a caller that wants one, built without a Python loop over the values.

``run_experiment`` is what a reader of the archive does: load the JSON, simulate it in sbmlsim.

See Also:
    - [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) ([König 2026](https://doi.org/10.5281/zenodo.25401963)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/), [tutorial](https://matthiaskoenig.github.io/sbmlsim/experiments/)
    - Morris method ([Morris 1991](https://doi.org/10.1080/00401706.1991.10484804)):
      [docs](https://salib.readthedocs.io/en/latest/user_guide/basics.html)
    - Sobol indices ([Sobol 2001](https://doi.org/10.1016/S0378-4754(00)00270-6); [Saltelli et al. 2010](https://doi.org/10.1016/j.cpc.2009.09.018)):
      [docs](https://matthiaskoenig.github.io/sbmlsim/sensitivity/)
    - [libSBML](https://github.com/sbmlteam/libsbml) ([Bornstein et al. 2008](https://doi.org/10.1093/bioinformatics/btn051); [Bergmann et al. 2026](https://doi.org/10.5281/zenodo.24744585)):
      [docs](https://sbml.org/software/libsbml/), [tutorial](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

#: integrator settings of the experiments (as the parity checks)
TOLERANCES = {"relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}

RUN_SNIPPET = """\
import json
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

simulation = Simulation.from_dict(json.load(open("experiments/timecourse.json")))
simulator = Simulator()
simulator.set_integrator_settings(relative_tolerance=1e-10, absolute_tolerance=1e-12)
result = simulator.simulate("model.xml", simulation)   # result.columns, result.values
"""

#: compression of the sensitivity netCDF (``sbmlsim.result.netcdf``). gzip is a filter of HDF5 itself, so every
#: netCDF4/HDF5 reader decompresses the file without a plugin; zstd, sbmlsim's default, is the HDF5 filter 32015 and
#: needs hdf5plugin or a netCDF-C built with libzstd. Measured on the 206-gene benchmark run's indices (448 x 3 x 1094 x 15 values,
#: 176.4 MB of float64): gzip 80.7 MB in 6.0 s, zstd 77.7 MB in 3.9 s, no compression 176.6 MB in 3.3 s - 3.9 % more
#: bytes for a file that opens anywhere, which is what the archive is for.
SENSITIVITY_COMPRESSION = "gzip"

SENSITIVITY_SNIPPET = """\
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
"""


def parameter_values(sbml_path) -> dict[str, float]:
    """The constant parameters of an SBML model and their values."""
    import libsbml

    model = libsbml.readSBMLFromFile(str(sbml_path)).getModel()
    return {p.getId(): float(p.getValue()) for p in model.getListOfParameters()
            if p.getConstant() and p.isSetValue()}


def timecourse(times, *, dense: int = 0):
    """A timecourse from 0 to the last time, output at ``times`` (and ``dense`` equidistant points when > 0).

    Returns:
        sbmlsim.simulation.Simulation: The simulation.
    """
    from sbmlsim.simulation import Simulation

    times = sorted({float(t) for t in times} | {0.0})
    if dense:
        end = times[-1]
        times = sorted(set(times) | {float(x) for x in np.linspace(0.0, end, int(dense) + 1)})
    return Simulation(end=times[-1], start=0.0, times=times)


def d5_simulations(sbml_path, times, *, kinases=None, genes=None, factor: float = 0.5) -> dict[str, Any]:
    """Design D5 as one simulation per perturbation: ``ck_<kinase>`` and ``A_<gene>`` times ``factor``.

    Args:
        sbml_path: The SBML model (its parameter values are the reference).
        times: Output times.
        kinases, genes: Restrict the perturbations (default: every ``ck_*`` and ``A_*`` parameter of the model).
        factor (float): The perturbation factor.

    Returns:
        dict[str, Simulation]: ``d5_<parameter>`` -> simulation.
    """
    from sbmlsim.simulation import Simulation

    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    table = ParameterTable.default()
    gain, synth = table.one("kinase_gain").sbml + "_", table.one("synthesis").sbml + "_"  # ck_<kinase>, A_<gene>
    vals = parameter_values(sbml_path)
    targets = [p for p in vals if (p.startswith(gain) and (kinases is None or p[len(gain):] in kinases))
               or (p.startswith(synth) and (genes is None or p[len(synth):] in genes))]
    base = timecourse(times)
    return {f"d5_{p}": Simulation(end=base.end, start=0.0, times=list(base.times),
                                  preinit_changes={p: factor * vals[p]}) for p in sorted(targets)}


def write_simulation(simulation, path) -> Path:
    """Write a simulation as JSON (``Simulation.to_dict``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(simulation.to_dict(), indent=1), encoding="utf-8")
    return path


def run_experiment(sbml_path, json_path):
    """Read a simulation JSON and run it on the SBML model in sbmlsim (what a reader of the archive does).

    Returns:
        tuple[list[str], np.ndarray]: The columns and the values (time first).
    """
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    simulation = Simulation.from_dict(json.loads(Path(json_path).read_text(encoding="utf-8")))
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    result = simulator.simulate(Path(sbml_path), simulation)
    return list(result.columns), np.asarray(result.values, dtype=float)


def species_ids(sbml_path, *, boundary: bool = False) -> list[str]:
    """The species of an SBML model (without boundary species unless ``boundary``)."""
    import libsbml

    model = libsbml.readSBMLFromFile(str(sbml_path)).getModel()
    return [s.getId() for s in model.getListOfSpecies() if boundary or not s.getBoundaryCondition()]


def global_sensitivity(sbml_path, parameters, times, *, method: str = "morris", n: int = 16, relative: float = 0.5,
                       seed: int = 0, observables=None):
    """A global sensitivity analysis in sbmlsim.

    Each parameter is uniform in ``[1 - relative, 1 + relative]`` times its value in the model; the outputs are the
    amounts of ``observables`` (default: every species that is not a boundary species) at ``times``.

    Args:
        sbml_path: The SBML model.
        parameters (list[str]): Parameter ids.
        times: Output times.
        method (str): ``"morris"`` (``n`` trajectories, levels 4) or ``"sobol"`` (base sample ``n``, a power of two).
        n (int): See ``method``.
        relative (float): Half-width of the uniform range, relative to the value.
        seed (int): Seed of the design.
        observables (list[str] | None): Species ids.

    Returns:
        tuple[sbmlsim.sensitivity.SensitivityResult, dict]: The indices (an xarray Dataset of one variable
        ``y_<species>.<index>`` over ``(parameter, time)``; ``sensitivity_frame`` turns it into the long table) and
        the record of the design (``Design.to_dict``), which reproduces its points.
    """
    from sbmlsim.sensitivity import indices
    from sbmlsim.simulation import Scan
    from sbmlsim.simulation.observables import Formula
    from sbmlsim.simulation.sampling import designs
    from sbmlsim.simulation.sampling.distributions import Uniform
    from sbmlsim.simulator import Simulator

    sbml_path = Path(sbml_path)
    sim = timecourse(times)
    dist = {p: Uniform(relative=float(relative)) for p in parameters}
    if method == "morris":
        dim = designs.morris(dist, int(n), levels=4, seed=int(seed), model=sbml_path, simulation=sim)
    elif method == "sobol":
        dim = designs.sobol(dist, int(n), seed=int(seed), model=sbml_path, simulation=sim)
    else:
        raise ValueError(f"method must be 'morris' or 'sobol', got {method!r}")
    obs_ids = list(observables) if observables is not None else species_ids(sbml_path)
    obs = [Formula(id=f"y_{s}", formula=s) for s in obs_ids]
    simulator = Simulator()
    simulator.set_integrator_settings(**TOLERANCES)
    result = simulator.run(sbml_path, Scan(simulation=sim, dimensions=(dim,)), obs)
    si = indices.morris(result) if method == "morris" else indices.sobol(result)
    design = dim.design.to_dict() if dim.design is not None else {}
    return si, design


def sensitivity_frame(si, *, index_names=None):
    """The indices of a ``SensitivityResult`` as the long table (observable, parameter, time, index, value).

    The values are the dataset's, reshaped: no Python loop runs over them (the 206-gene benchmark model has 29 million of them).
    The archive stores the dataset itself as netCDF (``write_sensitivity``); this is for a caller that wants a table,
    e.g. to group or plot a few observables.

    Args:
        si (sbmlsim.sensitivity.SensitivityResult): The result of ``global_sensitivity``.
        index_names (list[str] | None): Keep only these indices (default: every one the result has, which for Morris
            includes ``mu_star_conf``).

    Returns:
        pandas.DataFrame: Columns ``observable`` (the species, without the ``y_`` prefix of the result's variables),
        ``parameter``, ``time``, ``index``, ``value``.
    """
    names = [str(name) for name in si.ds.data_vars]
    if index_names is not None:
        keep = set(index_names)
        names = [name for name in names if name.rsplit(".", 1)[-1] in keep]
    wide = si.ds[names].to_dataframe().reset_index()
    ids = [c for c in wide.columns if c not in names]
    long = wide.melt(id_vars=ids, var_name="variable", value_name="value")
    split = long.pop("variable").str.rsplit(".", n=1, expand=True)
    long["observable"] = split[0].str.removeprefix("y_")
    long["index"] = split[1]
    return long[["observable", "parameter", "time", "index", "value"]]


#: what replaces the sampled points of the scan in the file's attributes, see ``write_sensitivity``
SAMPLED_POINTS_NOTE = ("the sampled values of the design are not stored in this file: the design record "
                       "(scan.dimensions[].design, and global_<method>_design.json next to it) reproduces them")


def write_sensitivity(si, path) -> Path:
    """Write a ``SensitivityResult`` as compressed netCDF4 (``SensitivityResult.to_netcdf``).

    The file is the dense tensor of the indices with its coordinate labels (``parameter``, ``time``, the variable
    names) stored once, and the method, its options, the units and the provenance of the scan as attributes. See
    ``SENSITIVITY_COMPRESSION`` for the compression and ``SENSITIVITY_SNIPPET`` for how to read it with and without
    sbmlsim.

    One thing is left out of the provenance: ``scan.dimensions[].values``, the sampled value of every parameter at
    every point of the design. sbmlsim writes the attributes as one JSON string, and on the 206-gene benchmark run those points
    are 257 MB of it against 124 MB of indices - two thirds of a file whose point is to be small, repeated from the
    design record beside them (``scan.dimensions[].design``, and ``global_<method>_design.json``, which reproduce
    the points), and a 257 MB attribute is loaded eagerly by every reader that opens the file. ``SAMPLED_POINTS_NOTE``
    takes their place; everything else sbmlsim writes is written.

    Returns:
        Path: The file.
    """
    from sbmlsim.sensitivity import SensitivityResult

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = si.ds.copy(deep=False)  # the same arrays, attributes of its own
    ds.attrs = _without_sampled_points(si.ds.attrs)
    SensitivityResult(ds).to_netcdf(path, compression=SENSITIVITY_COMPRESSION)
    return path


def _without_sampled_points(attrs: dict) -> dict:
    """The attributes of a ``SensitivityResult`` without the sampled points of its design (``write_sensitivity``)."""
    scan = attrs.get("scan")
    dims = scan.get("dimensions") if isinstance(scan, dict) else None
    if not isinstance(dims, list):
        return dict(attrs)
    kept = []
    for dim in dims:
        if not isinstance(dim, dict) or "values" not in dim:
            kept.append(dim)
            continue
        kept.append({**{k: v for k, v in dim.items() if k != "values"}, "values": SAMPLED_POINTS_NOTE})
    return {**attrs, "scan": {**scan, "dimensions": kept}}

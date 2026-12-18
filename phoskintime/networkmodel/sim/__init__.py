"""In-silico experiments on a fitted PhosKinTime model (issues #90-#92, #95, #96).

The fitted model is the run's SBML model; this package never has a model definition of its own and imports nothing
from the fitting stack (``tests/test_sim.py`` checks that). It is reached the three ways PhosKinTime is used:

- library: ``phoskintime.networkmodel.sim`` (or ``phoskintime.networkmodel.run.api.simulate``);
- command line: ``phoskintime simulate``;
- app: the "Experiments" step of a finished run.

Modules: ``model`` (load a run folder, a run bundle, a COMBINE archive or an SBML file), ``experiments`` (the
experiment specification and its presets), ``run`` (simulate, with bands over posterior draws), ``bundle`` (the
experiment bundle with its lineage), ``web`` (the browser engine: SBML compiled to WebAssembly) and ``conformance``
(every runtime must reproduce the golden trajectories).
"""
from phoskintime.networkmodel.sim.experiments import Experiment, Perturbation, preset, read_spec, write_spec
from phoskintime.networkmodel.sim.model import FittedModel, load
from phoskintime.networkmodel.sim.run import Result, load_draws, simulate

__all__ = ["Experiment", "FittedModel", "Perturbation", "Result", "load", "load_draws", "preset", "read_spec",
           "simulate", "write_spec"]

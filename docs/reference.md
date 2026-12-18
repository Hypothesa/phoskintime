# API Reference

## Data Standardization & Cleanup

::: phoskintime.processing.cleanup 

## Optimization Results Mapping

::: phoskintime.processing.map

## Configuration, logging and utilities

::: phoskintime.config.cli
::: phoskintime.config.constants
::: phoskintime.config.logconf
::: phoskintime.common.utils.display
::: phoskintime.common.utils.tables

## Global ODE Model

### Core Data Structures & Topology

::: phoskintime.networkmodel.network
::: phoskintime.networkmodel.BuildMatrix
::: phoskintime.networkmodel.params

### Configuration & Data Loading

::: phoskintime.networkmodel.config
::: phoskintime.networkmodel.dataset
::: phoskintime.networkmodel.io

### Mechanism files and the SBML model

::: phoskintime.networkmodel.mechanism
::: phoskintime.networkmodel.simulate_sbml
::: phoskintime.networkmodel.exchange.sbml_model
::: phoskintime.networkmodel.kinase_drive

### Simulation and initial state

::: phoskintime.networkmodel.simulate
::: phoskintime.networkmodel.SteadyStateAnalysis
::: phoskintime.networkmodel.InitialConditions
::: phoskintime.networkmodel.baselines

### Numba kernels

::: phoskintime.networkmodel.models
::: phoskintime.networkmodel.TimeBucket

### Problem, objective and fit

::: phoskintime.networkmodel.problem
::: phoskintime.networkmodel.objective_np
::: phoskintime.networkmodel.backend
::: phoskintime.networkmodel.noise
::: phoskintime.networkmodel.parameterisation
::: phoskintime.networkmodel.PosteriorObjective
::: phoskintime.networkmodel.fit_sbmlsim
::: phoskintime.networkmodel.fit_pypesto
::: phoskintime.networkmodel.runner

### Analysis & Visualization

::: phoskintime.networkmodel.sensitivity
::: phoskintime.networkmodel.export
::: phoskintime.networkmodel.mode_outputs

### Utilities

::: phoskintime.networkmodel.utils
::: phoskintime.networkmodel.cache

## Library, bundle, analyses and exports

::: phoskintime.networkmodel.api
::: phoskintime.networkmodel.example
::: phoskintime.common.bundle.build
::: phoskintime.common.bundle.contract
::: phoskintime.common.bundle.synthetic
::: phoskintime.networkmodel.analysis
::: phoskintime.networkmodel.exchange
::: phoskintime.networkmodel.exchange.sbml
::: phoskintime.networkmodel.exchange.petab

## External tools: exchange standards, experiments and analyses

::: phoskintime.networkmodel.exchange.credits
::: phoskintime.networkmodel.exchange.combine
::: phoskintime.networkmodel.exchange.sbgn
::: phoskintime.networkmodel.exchange.cellml
::: phoskintime.networkmodel.exchange.experiments
::: phoskintime.networkmodel.exchange.standards
::: phoskintime.networkmodel.sim.model
::: phoskintime.networkmodel.sim.experiments
::: phoskintime.networkmodel.sim.run
::: phoskintime.networkmodel.sim.web
::: phoskintime.networkmodel.sim.conformance
::: phoskintime.networkmodel.profile_walk
::: phoskintime.networkmodel.analysis.temporal_sensitivity
::: phoskintime.networkmodel.analysis.posterior_ensemble
::: phoskintime.networkmodel.analysis.mechanistic_insights
::: phoskintime.networkmodel.analysis.curve_similarity
::: phoskintime.networkmodel.analysis.kinopt_ensemble
::: phoskintime.networkmodel.analysis.export_subnetworks
::: phoskintime.common.frechet.distance

## Options, profiles and the posterior (v0.7.0)

::: phoskintime.networkmodel.options
::: phoskintime.networkmodel.run_settings
::: phoskintime.networkmodel.sections
::: phoskintime.networkmodel.priors
::: phoskintime.networkmodel.tf_orphans
::: phoskintime.networkmodel.profiles_sbmlsim
::: phoskintime.networkmodel.posterior_sbmlsim
::: phoskintime.networkmodel.posterior_zeus
::: phoskintime.networkmodel.empirical_bayes
::: phoskintime.networkmodel.empirical_bayes_sbmlsim
::: phoskintime.networkmodel.sensitivity_matrix
::: phoskintime.networkmodel.experiment_design
::: phoskintime.networkmodel.time_resolved
::: phoskintime.common.external_results
::: phoskintime.common.results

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

::: phoskintime.networkmodel.model.network
::: phoskintime.networkmodel.model.build_matrix
::: phoskintime.networkmodel.model.params

### Configuration & Data Loading

::: phoskintime.networkmodel.run.config
::: phoskintime.networkmodel.data.dataset
::: phoskintime.networkmodel.data.io

### Mechanism files and the SBML model

::: phoskintime.networkmodel.model.mechanism
::: phoskintime.networkmodel.sim.simulate_sbml
::: phoskintime.networkmodel.exchange.sbml_model
::: phoskintime.networkmodel.model.kinase_drive

### Simulation and initial state

::: phoskintime.networkmodel.sim.trajectory
::: phoskintime.networkmodel.uncertainty.steady_state_analysis
::: phoskintime.networkmodel.model.initial_conditions
::: phoskintime.networkmodel.data.baselines

### Mechanism files

::: phoskintime.networkmodel.model.forms
::: phoskintime.networkmodel.model.parameter_table
::: phoskintime.networkmodel.model.bound_rules
::: phoskintime.networkmodel.model.expressions
::: phoskintime.networkmodel.model.inputs
::: phoskintime.networkmodel.model.observables
::: phoskintime.networkmodel.model.assignments
::: phoskintime.networkmodel.model.unfitted
::: phoskintime.networkmodel.model.form_table
::: phoskintime.networkmodel.model.templates
::: phoskintime.networkmodel.model.edges
::: phoskintime.networkmodel.model.conservation

### Problem, objective and fit

::: phoskintime.networkmodel.fit.problem
::: phoskintime.networkmodel.fit.objective_np
::: phoskintime.networkmodel.model.backend
::: phoskintime.networkmodel.fit.noise
::: phoskintime.networkmodel.fit.dirichlet
::: phoskintime.networkmodel.model.parameterisation
::: phoskintime.networkmodel.fit.posterior_objective
::: phoskintime.networkmodel.fit.fit_sbmlsim
::: phoskintime.networkmodel.fit.fit_pypesto
::: phoskintime.networkmodel.run.runner

### Analysis & Visualization

::: phoskintime.networkmodel.uncertainty.sensitivity
::: phoskintime.networkmodel.run.export
::: phoskintime.networkmodel.run.mode_outputs

### Utilities

::: phoskintime.networkmodel.utils
::: phoskintime.networkmodel.data.cache

## Library, bundle, analyses and exports

The library interface (`run.api`, the [Library](Documentation/library.md) page) first, then the modules its
functions wrap.

::: phoskintime.networkmodel.run.api
::: phoskintime.networkmodel.model.explain
::: phoskintime.networkmodel.model.provenance
::: phoskintime.networkmodel.model.theta_v07
::: phoskintime.networkmodel.run.example
::: phoskintime.common.bundle.build
::: phoskintime.common.bundle.contract
::: phoskintime.common.bundle.synthetic
::: phoskintime.networkmodel.analysis
::: phoskintime.networkmodel.exchange
::: phoskintime.networkmodel.exchange.sbml
::: phoskintime.networkmodel.exchange.petab
::: phoskintime.networkmodel.exchange.petab_conditions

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
::: phoskintime.networkmodel.uncertainty.profile_walk
::: phoskintime.networkmodel.analysis.temporal_sensitivity
::: phoskintime.networkmodel.analysis.posterior_ensemble
::: phoskintime.networkmodel.analysis.mechanistic_insights
::: phoskintime.networkmodel.analysis.curve_similarity
::: phoskintime.networkmodel.analysis.kinopt_ensemble
::: phoskintime.networkmodel.analysis.export_subnetworks
::: phoskintime.common.frechet.distance

## Options, profiles and the posterior (v0.7.0)

::: phoskintime.networkmodel.run.options
::: phoskintime.networkmodel.run.run_settings
::: phoskintime.networkmodel.run.sections
::: phoskintime.networkmodel.fit.priors
::: phoskintime.networkmodel.data.tf_orphans
::: phoskintime.networkmodel.uncertainty.profiles_sbmlsim
::: phoskintime.networkmodel.uncertainty.posterior_sbmlsim
::: phoskintime.networkmodel.uncertainty.posterior_zeus
::: phoskintime.networkmodel.uncertainty.empirical_bayes
::: phoskintime.networkmodel.uncertainty.empirical_bayes_sbmlsim
::: phoskintime.networkmodel.uncertainty.sensitivity_matrix
::: phoskintime.networkmodel.uncertainty.experiment_design
::: phoskintime.networkmodel.sim.time_resolved
::: phoskintime.common.external_results
::: phoskintime.common.results

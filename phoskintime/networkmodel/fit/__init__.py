"""The estimation problem and the objectives evaluated on it.

``problem`` builds the parameter vector, its bounds and its priors; ``objective_np`` is the objective on the SBML
trajectory; ``fit_sbmlsim`` and ``fit_pypesto`` are the two engines that minimise it; ``priors`` and ``noise`` are
the prior and the measurement-noise model; ``posterior_objective`` is the objective a posterior sampler reads.
"""

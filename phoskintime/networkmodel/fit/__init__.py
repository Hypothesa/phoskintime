"""The estimation problem and the objectives evaluated on it.

``problem`` builds the parameter vector, its bounds and its priors; ``objective_np`` is the objective on the SBML
trajectory; ``fit_sbmlsim``, ``fit_pypesto`` and ``fit_scipy`` are the engines that minimise it (``engine``: the
module of a ``fit_engine``); ``priors`` and ``noise`` are the prior and the measurement-noise model;
``posterior_objective`` is the objective a posterior sampler reads.
"""

#: fit_engine -> its module (each has ``fit``, ``unsupported``, ``RUNS_DIR``)
ENGINES = {"sbmlsim": "fit_sbmlsim", "pypesto": "fit_pypesto", "scipy": "fit_scipy"}


def engine(name: str):
    """The module of a fit engine (``fit_engine``: ``ENGINES``).

    Args:
        name (str): sbmlsim | pypesto | scipy.

    Returns:
        module: ``phoskintime.networkmodel.fit.fit_<engine>``.
    """
    from importlib import import_module

    return import_module(f"phoskintime.networkmodel.fit.{ENGINES[str(name)]}")

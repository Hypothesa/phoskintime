"""Post-run analyses of PhosKinTime (``phoskintime analyze <name> ...``, the app's Results page, the library).

Each analysis is a module with its own argparse options (``phoskintime analyze <name> --help``); `ANALYSES` is the
one registry the command line and the app read. They run as ``python -m <module>`` subprocesses, so each keeps its own
process setup (multiprocessing start method, solver state).
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

#: name -> (module, one-line description)
ANALYSES = {
    "summary": ("phoskintime.networkmodel.analysis.summary_table",
                "One row per run: objective, convergence, accepted starts, KKT, wall time, labels (--runs NAME=DIR ...)."),
    "profiles": ("phoskintime.networkmodel.analysis.milestone_profiles",
                 "Data-only profile likelihoods of every free parameter of finished runs, with labels and intervals."),
    "design": ("phoskintime.networkmodel.analysis.design_report",
               "Experiment-design report (T1.6): local Fisher information, near-null directions, designs D1-D6."),
    "insights": ("phoskintime.networkmodel.analysis.mechanistic_insights",
                 "Mechanistic discovery on a fitted run (--output-dir RUN)."),
    "temporal": ("phoskintime.networkmodel.analysis.temporal_sensitivity",
                 "Global sensitivity analysis over time (Saltelli/Sobol) of a fitted run (--results-dir RUN)."),
    "ensemble": ("phoskintime.networkmodel.analysis.posterior_ensemble",
                 "Dense posterior ensemble of a run: bands, phase portraits, flux, smoothing, equations (--run RUN)."),
    "kinopt-ensemble": ("phoskintime.networkmodel.analysis.kinopt_ensemble",
                        "One fit per accepted KinOpt start and the spread of parameters and labels."),
    "counts": ("phoskintime.networkmodel.analysis.analyze_tf_kin_counts",
               "Kinase and TF counts and weights from the KinOpt/TFOpt workbooks."),
    "similarity": ("phoskintime.networkmodel.analysis.curve_similarity",
                   "Fréchet distance between Observed and Estimated curves of the KinOpt/TFOpt workbooks."),
    "kinopt-tables": ("phoskintime.common.utils.tables", "Per-site LaTeX/CSV alpha/beta tables from a KinOpt workbook."),
    "subnetworks": ("phoskintime.networkmodel.analysis.export_subnetworks",
                    "Per-node subnetworks of the kinase (input2) and TF (input4) networks, in the input layouts."),
    "accumulators": ("phoskintime.networkmodel.analysis.find_protein_accumulators",
                     "Proteins whose predicted protein rises while mRNA does not (the run's model_trajectories.csv)."),
}

#: the variable naming the network model's config file (phoskintime.networkmodel.run.config.CONFIG_ENV_VAR)
CONFIG_ENV_VAR = "PHOSKINTIME_NETWORKMODEL_CONFIG"
#: the options through which an analysis names the finished run(s) it reads
RUN_OPTIONS = ("--runs", "--results-dir", "--output-dir", "--run")


def command(module: str, argv=()) -> list[str]:
    """The subprocess command of ``python -m <module> <argv>``.

    Args:
        module (str): Dotted module name.
        argv: Arguments, converted to strings.

    Returns:
        list[str]: Command list using the current interpreter (``sys.executable``).
    """
    return [sys.executable, "-m", module, *[str(a) for a in argv]]


def run_module(module: str, argv=(), *, config=None, **kwargs) -> int:
    """Run ``python -m <module> <argv>`` with the repository root on the path; returns the exit code.

    The repository root is prepended to ``PYTHONPATH``; the working directory is ``cwd`` from ``kwargs`` (default:
    the current directory). The other ``kwargs`` go to subprocess.run (e.g. stdout).

    Args:
        module (str): Dotted module name.
        argv: Arguments for the module.
        config: The network model's config file for the subprocess ($PHOSKINTIME_NETWORKMODEL_CONFIG); None keeps
            this process's environment.
        **kwargs: ``cwd`` and further ``subprocess.run`` options.

    Returns:
        int: Exit code of the subprocess.
    """
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    if config is not None:
        env[CONFIG_ENV_VAR] = str(config)
    return subprocess.run(command(module, argv), cwd=kwargs.pop("cwd", None), env=env, **kwargs).returncode


def run_analysis(name: str, argv=(), **kwargs) -> int:
    """Run the analysis ``name`` (a key of `ANALYSES`) with its command-line options; returns the exit code.

    Args:
        name (str): Analysis name, a key of ``ANALYSES``.
        argv: Command-line arguments for the analysis module.
        **kwargs: Passed to ``run_module``.

    Returns:
        int: Exit code of the subprocess.

    Raises:
        KeyError: If ``name`` is not a known analysis.
    """
    if name not in ANALYSES:
        raise KeyError(f"unknown analysis {name!r}; known: {', '.join(ANALYSES)}")
    config = None if os.environ.get(CONFIG_ENV_VAR) else analysed_run_config(argv)
    return run_module(ANALYSES[name][0], argv, config=config, **kwargs)


def run_config(run) -> Path | None:
    """The config file a finished run was made with: the ``--conf`` of its ``command.txt``, when that file exists.

    Args:
        run: The run folder.

    Returns:
        Path | None: The config file, or None when the run does not name one that exists.
    """
    cmd = Path(run) / "command.txt"
    if not cmd.is_file():
        return None
    try:
        words = shlex.split(cmd.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if "--conf" in words and words.index("--conf") + 1 < len(words):
        p = Path(words[words.index("--conf") + 1])
        return p if p.is_file() else None
    return None


def analysed_run_config(argv) -> Path | None:
    """The config of the run(s) an analysis reads, for an analysis started without $PHOSKINTIME_NETWORKMODEL_CONFIG.

    The runs are the values of `RUN_OPTIONS` in ``argv`` (``--runs`` takes several, each ``DIR`` or ``NAME=DIR``).
    Without this, the analysis would rebuild a run from the repository's configs/config.toml, which names no data.

    Args:
        argv: The analysis's command-line arguments.

    Returns:
        Path | None: The one config file all named runs were made with; None when no run names one, or when the runs
        name different files (the caller then sets $PHOSKINTIME_NETWORKMODEL_CONFIG itself).
    """
    runs, option = [], None
    for word in map(str, argv):
        if word.startswith("-"):
            option, _, value = word.partition("=")
            if value and option in RUN_OPTIONS:
                runs.append(value)
        elif option in RUN_OPTIONS:
            runs.append(word)
            option = option if option == "--runs" else None  # only --runs takes several
    confs = {run_config(r.split("=", 1)[-1]) for r in runs} - {None}
    return confs.pop() if len(confs) == 1 else None

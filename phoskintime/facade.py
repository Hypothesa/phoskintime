"""PhosKinTime from Python in a few lines: ``phoskintime.Model`` and ``phoskintime.compare`` (the facade).

The facade opens doors to what PhosKinTime already does; every method calls the existing function and returns what
it returns. It adds no science: no model, objective, default or file format of its own.

- ``Model(study_folder)``: a study folder (``phoskintime.study``). ``.fit(**settings)`` runs it (``study.run``) and
  returns the model; a folder whose ``results/`` holds a finished run opens on the newest one (``.run_dir``).
- Reading the run: ``.explain()``, ``.equations()``, ``.parameters()``, ``.trajectories()``, ``.sensitivity()``,
  ``.steady_state()``, ``.tables()`` (``api.read_results``); figures ``.plot_fit()``, ``.plot_sensitivity()``.
- ``Model.lab``: in-silico experiments on the fitted model (``api.simulate``): ``.knockout``, ``.inhibit``,
  ``.knockdown``, ``.dose_response``, ``.pulse``, ``.cut``, and ``.next_experiment()`` (``analyze design``).
- ``.export(folder)``, ``.make_bundle()``, ``.explore()``; ``compare(models)`` (``api.compare_runs``).

Ids are PhosKinTime's own: proteins as in the data, sites as ``psite`` (``S_15``), observables as SBML ids.
Nothing here is imported by ``import phoskintime``: ``phoskintime.Model`` loads this module on first use.
"""
from __future__ import annotations

import tempfile
import tomllib
from pathlib import Path

__all__ = ["Lab", "Model", "NotFitted", "compare"]

#: fit(...) keyword -> the runner option it sets (the config keys of the study, for this run only)
SETTINGS = {"likelihood": "--observation-model", "posterior": "--posterior-method", "priors": "--prior-file"}


class NotFitted(RuntimeError):
    """The study has no finished run yet: call ``.fit()`` first."""


def _finished(run: Path) -> bool:
    """A run folder whose fit finished (``metadata.json`` ``multistart.status = "complete"``)."""
    import json

    meta = run / "metadata.json"
    if not meta.is_file():
        return False
    try:
        return (json.loads(meta.read_text(encoding="utf-8")).get("multistart") or {}).get("status") == "complete"
    except ValueError:
        return False


def newest_run(results) -> Path | None:
    """The newest finished run in ``results``: the folder itself when it is a run (``study.run``'s default output),
    else its newest finished sub-folder; None when there is none."""
    results = Path(results)
    if not results.is_dir():
        return None
    if _finished(results):
        return results
    runs = [p for p in results.iterdir() if p.is_dir() and _finished(p)]
    return max(runs, key=lambda p: (p / "metadata.json").stat().st_mtime_ns) if runs else None


def runner_args(likelihood=None, posterior=None, priors=None) -> list[str]:
    """The runner options of ``Model.fit``'s three settings (``SETTINGS``): ``likelihood`` (``--observation-model``),
    ``posterior`` (``--posterior-method``) and ``priors`` (``--prior-file``, made absolute); None leaves the study's
    config.toml in charge."""
    out = []
    for key, value in (("likelihood", likelihood), ("posterior", posterior), ("priors", priors)):
        if value is not None:
            out += [SETTINGS[key], str(Path(value).expanduser().resolve()) if key == "priors" else str(value)]
    return out


class Model:
    """A study folder and its fitted run.

    Args:
        study_folder (str | Path): A study folder (``phoskintime study init``).

    Attributes:
        root (Path): The study folder.
        run_dir (Path | None): The run the model reads: the newest finished run in ``<study>/results``, or the one
            ``.fit()`` made; None before the first fit.
    """

    def __init__(self, study_folder):
        self.root = Path(study_folder).expanduser().resolve()
        if not (self.root / "config.toml").is_file():
            raise FileNotFoundError(f"{self.root}: not a study folder (no config.toml; phoskintime study init makes one)")
        self.run_dir = newest_run(self.root / "results")
        self._results = None

    def __repr__(self) -> str:
        return f"Model({str(self.root)!r}, run_dir={None if self.run_dir is None else str(self.run_dir)!r})"

    # ---- the fit ------------------------------------------------------------------------------------------------
    def fit(self, *, likelihood: str | None = None, posterior: str | None = None, priors=None, extra_args=(),
            output_dir=None, log=None) -> "Model":
        """Run the study (``phoskintime.study.run``) and open its run.

        Args:
            output_dir (str | Path | None): The run folder (default: ``<study>/results``, as ``study run``).
            log: The run's console output (``api.run``); default: the caller's.
            likelihood (str | None): The ``observation_model`` of this run (``log_fc_gaussian``, ...).
            posterior (str | None): ``[networkmodel.posterior] method`` of this run (``none``, ``laplace``, ``mcmc``).
            priors (str | Path | None): The priors file of this run (``prior_file``).
            extra_args (Iterable): Further runner options as on the command line (``["--cores", "2"]``;
                ``python -m phoskintime.networkmodel.run.runner --help``).

            A setting left out is the study's config.toml's, as ``phoskintime study run``; none is written to it.

        Returns:
            Model: self, opened on the new run.
        """
        from phoskintime import study

        args = [*runner_args(likelihood, posterior, priors), *[str(a) for a in extra_args]]
        self.run_dir = Path(study.run(self.root, output_dir, args, log=log))
        self._results = None
        return self

    @property
    def _run(self) -> Path:
        if self.run_dir is None:
            raise NotFitted(f"{self.root}: no finished run in results/; call .fit() first")
        return self.run_dir

    # ---- reading the run --------------------------------------------------------------------------------------------
    def explain(self) -> str:
        """The study's mechanism in words, reaction by reaction (``api.explain_mechanism``)."""
        from phoskintime.networkmodel.run import api
        from phoskintime.study.folder import DEFAULT_MECHANISM

        st = tomllib.loads((self.root / "config.toml").read_text(encoding="utf-8")).get("study") or {}
        return api.explain_mechanism(self.root / st.get("mechanism", DEFAULT_MECHANISM))

    def equations(self) -> str:
        """The ODEs of the fitted model as Markdown, as the standards export writes ``equations.md`` (sbmlode on the
        run's SBML model, ``api.export_sbml``)."""
        from sbmlode import OdeSystem

        from phoskintime.networkmodel.run import api

        with tempfile.TemporaryDirectory(prefix="phoskintime-equations-") as tmp:
            xml = api.export_sbml(self._run, Path(tmp))  # a run folder: <out>/networkmodel_reactions.xml
            return OdeSystem.from_sbml(str(xml)).render("markdown")

    def tables(self) -> dict:
        """Every table of the run (``api.read_results``), with ``missing`` (table -> reason) and ``conditions``."""
        if self._results is None:
            from phoskintime.networkmodel.run import api

            self._results = api.read_results(self._run)
        return self._results

    def _table(self, name: str):
        res = self.tables()
        if name not in res:
            reason = res["missing"].get(name, "the run does not write it")
            raise KeyError(f"{self._run.name} has no table {name!r}: {reason}")
        return res[name]

    def parameters(self):
        """The fitted parameters (table ``parameters``), with the source of each value (``parameter_provenance``)
        joined on the name when the run records it."""
        par = self._table("parameters")
        prov = self.tables().get("parameter_provenance")
        if prov is None:
            return par
        extra = prov.drop(columns=[c for c in ("workflow", "group") if c in prov]).rename(columns={"parameter": "name"})
        return par.merge(extra, on="name", how="left")

    def trajectories(self):
        """Data and model at the observed times (table ``trajectories``: layer, protein, psite, time, value_obs,
        value_pred, ...)."""
        return self._table("trajectories")

    def steady_state(self):
        """The steady state of each protein (table ``steady_state``)."""
        return self._table("steady_state")

    def sensitivity(self, site: str | None = None):
        """Morris indices of the run.

        Args:
            site (str | None): None: the run-wide table ``sensitivity`` (one metric over the model). A site: its rows
                of the per-observable analysis (``sensitivity_indices_by_observable.csv``, written with
                ``sensitivity_by_observable = true``), the observable whose id is ``site`` or the one whose id ends
                in ``_<site>`` (``P10001_S_5`` for ``X_P10001_S_5``).

        Raises:
            KeyError: The run has no such table, or no such observable (the message lists those there are).
        """
        if site is None:
            return self._table("sensitivity")
        import pandas as pd

        from phoskintime.networkmodel.sim.sensitivity import BY_OBSERVABLE_CSV

        hits = sorted(self._run.rglob(BY_OBSERVABLE_CSV))
        if not hits:
            raise KeyError(f"{self._run.name} has no {BY_OBSERVABLE_CSV}: run with sensitivity = true and "
                           "sensitivity_by_observable = true")
        df = pd.read_csv(hits[0])
        names = sorted(df["observable"].astype(str).unique())
        match = [n for n in names if n == str(site)] or [n for n in names if n.endswith(f"_{site}")]
        if len(match) != 1:
            raise KeyError(f"{'no' if not match else 'more than one'} observable for {site!r} in {hits[0].name}"
                           f"{': ' + ', '.join(match) if match else ''}; it has {names[:20]}")
        return df[df["observable"].astype(str) == match[0]].reset_index(drop=True)

    # ---- figures ----------------------------------------------------------------------------------------------------
    def plot_fit(self, layer: str | None = None, site: str | None = None):
        """Data (points) against the model (lines) from ``trajectories()``: one panel per layer.

        Args:
            layer (str | None): One layer (``protein``, ``rna``, ``phospho``; as in the table) or all.
            site (str | None): A protein or a psite (``S_15``) to draw alone; default every series.

        Returns:
            matplotlib.figure.Figure
        """
        from matplotlib.figure import Figure

        df = self.trajectories()
        if layer is not None:
            df = df[df["layer"].astype(str).str.lower() == str(layer).lower()]
        if site is not None:
            df = df[(df["protein"].astype(str) == site) | (df["psite"].astype(str) == site)]
        if df.empty:
            raise KeyError(f"no trajectories for layer={layer!r}, site={site!r}")
        layers = list(dict.fromkeys(df["layer"].astype(str)))
        fig = Figure(figsize=(5 * len(layers), 3.6), layout="constrained")
        for ax, lay in zip(fig.subplots(1, len(layers), squeeze=False)[0], layers):
            part = df[df["layer"].astype(str) == lay]
            for key, s in part.groupby([part["protein"].astype(str), part["psite"].fillna("").astype(str)]):
                s = s.sort_values("time")
                label = " ".join(k for k in key if k)
                line = ax.plot(s["time"], s["value_pred"], label=label)[0]
                ax.plot(s["time"], s["value_obs"], "o", color=line.get_color(), ms=3)
            ax.set(title=lay, xlabel="time (min)", ylabel="value")
            if part.groupby(["protein", "psite"], dropna=False).ngroups <= 12:
                ax.legend(fontsize=7)
        return fig

    def plot_sensitivity(self, site: str | None = None, top: int = 15):
        """The Morris mu* of the parameters for ``site``, largest first, from ``sensitivity(site)`` (None: run-wide).

        Returns:
            matplotlib.figure.Figure
        """
        from matplotlib.figure import Figure

        df = self.sensitivity(site)
        pcol = "parameter" if "parameter" in df else "Parameter"
        df = df.sort_values("mu_star", ascending=False).head(int(top))
        fig = Figure(figsize=(6, 0.3 * len(df) + 1.2), layout="constrained")
        ax = fig.subplots()
        ax.barh(df[pcol].astype(str)[::-1], df["mu_star"][::-1])
        ax.set(xlabel="mu*", title=site or "run-wide")
        return fig

    # ---- experiments, exports ---------------------------------------------------------------------------------------
    @property
    def lab(self) -> "Lab":
        """In-silico experiments on the fitted model (``Lab``); none of them changes the fit."""
        return Lab(self)

    def export(self, folder, **options) -> dict:
        """The COMBINE archive of the run (``api.export_standards``: SBML, equations, SBGN, CellML, SED-ML, PEtab)."""
        from phoskintime.networkmodel.run import api

        return api.export_standards(self._run, folder, **options)

    def make_bundle(self, out=None, **options) -> Path:
        """The run bundle for the viewers (``api.make_bundle``)."""
        from phoskintime.networkmodel.run import api

        return api.make_bundle(self._run, out, **options)

    def explore(self, **options) -> int:
        """Open the run in the app and serve until Ctrl+C (``networkmodel.app.server.serve``)."""
        from phoskintime.networkmodel.app.server import serve

        return serve(source=self._run, **options)


class Lab:
    """In-silico experiments on a fitted ``Model`` (``api.simulate``).

    Each method returns the ``phoskintime.networkmodel.sim.Result`` of ``api.simulate``, with the unperturbed time
    course (scenario ``timecourse``) beside the experiment; with bands when the run has posterior draws (Laplace,
    else MCMC). Targets and sites are PhosKinTime's ids.
    """

    def __init__(self, model: Model):
        self.model = model

    def _draws(self):
        from phoskintime.networkmodel import sim
        from phoskintime.networkmodel.sim.experiments import SpecError

        for source in ("laplace", "mcmc"):
            try:
                return sim.load_draws(self.model._run, source)
            except SpecError:
                continue
        return None

    def _run(self, experiments):
        from phoskintime.networkmodel import sim
        from phoskintime.networkmodel.run import api

        fitted = sim.load(self.model._run)
        base = sim.preset("timecourse", fitted)
        return api.simulate(fitted, base + list(experiments(fitted)), draws=self._draws())

    def _preset(self, name: str, **options):
        from phoskintime.networkmodel import sim

        return self._run(lambda fitted: sim.preset(name, fitted, **options))

    def knockout(self, target: str):
        """``target`` removed (preset ``knockout``)."""
        return self._preset("knockout", target=target)

    def inhibit(self, target: str, fraction: float):
        """``target`` kinase inhibited by ``fraction`` (preset ``inhibit``)."""
        return self._preset("inhibit", target=target, fraction=fraction)

    def knockdown(self, target: str, fraction: float):
        """Transcription of ``target`` reduced by ``fraction`` (preset ``knockdown``)."""
        return self._preset("knockdown", target=target, fraction=fraction)

    def dose_response(self, target: str):
        """``target`` kinase inhibited at 0, 10, 25, 50, 75, 90 and 100 % (preset ``dose_response``)."""
        return self._preset("dose_response", target=target)

    def pulse(self, target: str, off: float, tau: float):
        """The stimulus of ``target`` kinase withdrawn at ``off`` minutes, decaying with ``tau`` minutes (preset
        ``pulse``). Both are required: the engine has no default time scale."""
        return self._preset("pulse", target=target, t_off=off, tau=tau)

    def cut(self, kinase: str, site: str):
        """The edge ``kinase`` -> ``site`` removed (``Perturbation("remove_edge")``)."""
        from phoskintime.networkmodel.sim import Experiment, Perturbation

        return self._run(lambda fitted: [Experiment(f"cut_{kinase}_{site}",
                                                    (Perturbation("remove_edge", kinase=kinase, site=site),))])

    def next_experiment(self, **options):
        """The experiment designs D1-D6 scored at the fitted parameters (``api.analyze("design")``, written to
        ``<run>/analysis/design/``): one row per design, in the report's order.

        Args:
            **options: The analysis's options by name (``points=10``, ``seed=0``, ``rank_tol=1e-6``, ``design=file``).

        Returns:
            pandas.DataFrame: ``design``, ``description``, ``rank``, ``delta_log_det``, ``flat_min_eigenvalue``,
                ``two_sided``, and ``status`` (``ok``, or why a design was not scored).

        Raises:
            RuntimeError: The analysis failed (its exit code; its output says why).
        """
        import json

        import pandas as pd

        from phoskintime.networkmodel.run import api

        run = self.model._run
        args = ["--runs", str(run)]
        for key, value in options.items():
            args += ["--" + key.replace("_", "-"), str(value)]
        code = api.analyze("design", args)
        if code != 0:
            raise RuntimeError(f"phoskintime analyze design failed (exit {code}) on {run}")
        res = json.loads((run / "analysis" / "design" / run.name / "experiment_design.json").read_text())
        hat = (res.get("points") or {}).get("theta_hat") or {}
        rows = []
        for d in ("D1", "D2", "D3", "D4", "D5", "D6"):
            r = hat.get(d, {})
            rows.append({"design": d, "description": r.get("design", ""), "rank": r.get("rank"),
                         "delta_log_det": r.get("delta_log_det"), "flat_min_eigenvalue": r.get("flat_min_eigenvalue"),
                         "two_sided": r.get("two_sided"),
                         "status": "ok" if "rank" in r else str(r.get("failed", r.get("skipped", "not scored")))})
        return pd.DataFrame(rows)


def compare(models):
    """AIC, AICc and BIC of fitted models on the same data (``api.compare_runs`` on their run folders).

    Args:
        models (Iterable[Model | str | Path]): Models, or run folders.

    Returns:
        pandas.DataFrame: ``api.compare_runs``'s table (its refusals stay as they are).
    """
    from phoskintime.networkmodel.run import api

    return api.compare_runs([m._run if isinstance(m, Model) else Path(m) for m in models])

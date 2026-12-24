"""The inputs of a model: forcing series declared in the mechanism file (``[[inputs]]``, mechanism v2 step 6).

An input is a prescribed function of time that drives the model. It is never an observation and has its own time
grid, separate from the measurement grid. Two inputs have fixed ids: the kinase drive (``id = "kinase_drive"``,
``per = "kinase"``): the kinase activity K_k = c_k · u_k(t) of every kinase k, which then enters the site inflow
S = W · K as before; and the TF drive (``id = "tf_drive"``, ``per = "tf"``, see below).

Kinds:

- ``data`` (the default without an ``[[inputs]]`` entry): v0.7.1's drive, PCHIP through each kinase's protein fold
  changes at the run's protein time points (``exchange.sbml.piecewise_pchip``);
- ``expr``: an expression in ``t`` (minutes), e.g. ``"exp(-0.05 * t)"`` (the functions of ``model.expressions``);
  the SBML model gets the expression itself, so there is no interpolation. ``grid`` gives the times at which it is
  recorded (the bounds' ``kinase_drive`` and the tables);
- ``table``: values at given knots, linear between them; ``pchip``: values at given knots, PCHIP between them (the
  same cubic as ``data``). ``knots`` is the input's own grid; ``values`` is one list for every kinase or a table
  ``{kinase = [...]}``.
- ``kinopt_activity`` (T1's root kinases): built from the data like ``data``, but the knot value of a kinase it
  covers is KinOpt's β-weighted mean of the kinase's protein fold change and the fold changes of its own phosphosites
  (the run's phospho data before the site filters), (β0·P(t) + Σ_s β_s·x_s(t)) / (β0 + Σ_s β_s), over the series
  that have data (a site series is PCHIP-interpolated onto the protein grid). Without ``kinases`` it covers the
  kinases that are not proteins of the model; the others read their protein data. A covered kinase without site β
  in the workbook reads its protein data (logged); one without a usable series is an error. It needs the KinOpt
  workbook.
- ``smoothing_spline`` (λ option 2, opt-in; owner decision 2026-12-19): built from the data like ``data``, but the knot
  values of a kinase it covers are a cubic smoothing spline through the kinase's protein fold changes
  (``scipy.interpolate.make_smoothing_spline``) evaluated at the run's protein time points, instead of the
  measured points themselves; the SBML drive stays the PCHIP through those knots. λ (the weight of ∫f''² against the
  squared residuals) is chosen per kinase by generalised cross-validation, or fixed by ``lam``; the chosen λ, the
  effective degrees of freedom and the number of points are logged and recorded (``smoothing``). It needs at least
  5 time points per kinase; below 10 it warns that GCV is unreliable with few time points. Without ``kinases`` it
  covers every kinase with protein data.

- ``ptmcurve`` (T2.2, #83; CONTRACTS.md §3): per kinase, the smooth curve of a series of a ptmcurve bundle (format
  3, ptmcurve >= 0.5.0): ``bundle`` the folder (relative to the mechanism file), ``series = {kinase = "<site_id>"}``,
  ``condition`` (needed when the bundle has more than one), and optionally ``draw = <n>``: that posterior sample of
  ``samples.csv`` instead of the mean curve of ``curves.csv``. The values are turned into fold changes by the
  bundle's ``dataset.value_type`` (a log2 value by 2^v; an intensity over its value at the observations' reference
  time, read as the study reads it: ``contrasts.csv``, else ``statistics.ref_time``, else the curve's first time;
  a sample over its own value there), the times into minutes by ``dataset.time_unit``; the knots are the curve's grid,
  PCHIP between them (as ``pchip``). A curve is a model of the data, not the data: it is a prescribed input, and the
  run's fit reads the raw observations only. The record (``origin``) names the bundle, its package version and
  format, the files' sha256, the series, the curve or draw, and the 95 % band of the mean curve (mean ± 1.96 sd,
  the posterior SD of f(t), as fold changes).

``kinases`` (optional): the kinases the input drives; the other kinases read their protein data. Without it, a
``table``/``pchip`` with a table of values drives the kinases of its table, any other input every kinase. A kinase
without protein data must be driven by an input: otherwise the model is refused (owner decision V52).

``extrapolate``: after the last knot, ``hold`` (the last value; the default) or, for ``pchip``, ``baseline``. Before
the first knot the first value.

A kinase without a value, a missing or non-finite value, or knots that do not increase is an error. The input is
never filled with 1 (v0.7.1's data drive still sets a kinase without data to 1, with a warning: KNOWN_ISSUES).

``gain`` (kinase_drive only; no-hardcoding run, phase 4): the per-kinase parameter group that scales the drive,
K_k = gain_k · u_k(t), by its id (default: the one group tagged ``kinase_gain``, c_k in the presets), or ``"none"``: a
drive without gain, K_k = u_k(t) (the file's K then need not read a gain, and no c_k exists). Inhibit and knockout
experiments scale the gain, so a model without one refuses them.

``tf_drive`` (TFOpt#31, owner decision 2026-12-24; CONTRACTS.md §5): the activity of a TF without data, in place
of ``data_drive_fallback``: the TF keeps its edges and its activity in the TF input is the curve (the SBML species
``TFD_<tf>``, as a data-driven TF's). Kinds ``expr``, ``table``, ``pchip`` and ``ptmcurve``, evaluated as for the
kinase drive; ``tfs`` (optional) the TFs it drives, else a table's keys (``values`` or ``series``), else every TF
without data. It has no gain: the curve is a fold change, divided by its own value at the run's reference time
(``stimulus_time`` when set, else the first time of the run's grids) so that it is 1 there, as TFOpt scales it; a
value at or below 0 there, or at a knot (``expr``: on its grid), is an error. A named TF must be a TF of the network
without its own data drive and without its own protein with phosphosites in the kinase network (a modelled protein);
otherwise the run is refused. Every condition reads the same curve.

Global inputs (no-hardcoding run, phase 4): an entry with another id and ``per = "global"`` is an input species of its
own, one series for the whole model (a ligand, a stimulus): kind ``expr``, ``table`` or ``pchip``, its ``values`` one
list. The SBML model has it as the boundary species ``U_<id>``, set by its formula; the formulas read it as
``{input.<id>}`` and a file's own edge set (model.edges) with ``source = "input"`` as ``{source}``.

Entry points: ``Input``, ``parse_inputs`` (the loader), ``levels`` (values on a grid), ``sbml_formula``.

References:
    - PCHIP (``kind = "pchip"`` and the data drive): Fritsch F.N., Carlson R.E. (1980) Monotone piecewise cubic
      interpolation. SIAM J Numer Anal 17(2): 238–246. https://doi.org/10.1137/0717021
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field

import numpy as np

KINDS = ("data", "expr", "table", "pchip", "kinopt_activity", "smoothing_spline", "ptmcurve")
#: kinds whose knots are built from the run's data (the SBML drive is make_plan's PCHIP through KinaseInput.Kmat)
FROM_DATA = ("data", "kinopt_activity", "smoothing_spline")
#: smoothing_spline: fewer points than this and GCV is reported as unreliable (warning); scipy needs 5
GCV_FEW_POINTS = 10
IDS = ("kinase_drive", "tf_drive")
#: the ``per`` of each fixed id
PER_OF = {"kinase_drive": "kinase", "tf_drive": "tf"}
#: the kinds of the TF drive (its own curve; a TF without data has no data to build one from)
TF_KINDS = ("expr", "table", "pchip", "ptmcurve")
#: the kinds of a global input (its own series; not from the data)
GLOBAL_KINDS = ("expr", "table", "pchip")
#: the kinds whose knots are interpolated by PCHIP (ptmcurve: a curve's grid, T2.2)
PCHIP_KINDS = ("pchip", "ptmcurve")
#: ptmcurve: the bundle formats read (ptmcurve >= 0.5.0 writes 3; CONTRACTS.md §3)
PTMCURVE_FORMATS = (3,)
#: ptmcurve: the band recorded for the mean curve, mean ± Z_BAND sd (95 %)
Z_BAND = 1.959963984540054
#: ``gain = "none"``: a kinase drive without gain
NO_GAIN = "none"
_KEYS = {"id", "per", "kind", "value", "grid", "knots", "values", "extrapolate", "doc", "source", "kinases", "lam",
         "gain", "bundle", "series", "condition", "draw", "tfs"}
#: the keys only kind "ptmcurve" takes
_PTMCURVE_KEYS = {"bundle", "series", "condition", "draw"}


class InputError(ValueError):
    """An ``[[inputs]]`` entry the library cannot use (the message names the entry and the problem)."""


@dataclass(frozen=True)
class Input:
    """One ``[[inputs]]`` entry (see the module docstring)."""

    id: str
    per: str
    kind: str
    expression: object = None          # model.expressions.Expression (expr)
    grid: tuple = ()                   # expr: recording grid; table/pchip: the knots
    values: object = None              # table/pchip: tuple (every kinase) or dict kinase -> tuple
    extrapolate: str = "hold"
    kinases: tuple | None = None       # the kinases it drives (None: see covers)
    doc: str = ""
    source: str = ""
    lam: float | None = None           # smoothing_spline: a fixed λ (None: chosen by GCV)
    #: kinase_drive: the gain's group id, "none" (no gain) or "" (the group tagged kinase_gain)
    gain: str = ""
    raw: dict = field(default_factory=dict, compare=False)
    #: ptmcurve (T2.2): where the curves come from (bundle, version, files' sha256, series, curve or draw, band)
    origin: dict = field(default_factory=dict, compare=False)
    tfs: tuple | None = None           # tf_drive: the TFs it drives (None: see covers)
    #: tf_drive: name -> the curve's value at the run's reference time, by which it is divided (``scaled``)
    divisors: dict = field(default_factory=dict, compare=False)

    @property
    def is_global(self) -> bool:
        """A global input: its own species U_<id>, one series (not the kinase drive)."""
        return self.per == "global"

    @property
    def scope(self) -> tuple | None:
        """The names it was declared for (``kinases``; for the TF drive ``tfs``), or None."""
        return self.tfs if self.per == "tf" else self.kinases

    def covers(self, kinase: str) -> bool:
        """Whether this input drives ``kinase`` (a kinase, or a TF for the TF drive): ``kinases``/``tfs``; else a
        table's keys; else every one."""
        if self.kind == "data":
            return False
        if self.scope is not None:
            return str(kinase) in self.scope
        if isinstance(self.values, dict):
            return str(kinase) in self.values
        return True

    def scaled(self, divisors: dict) -> "Input":
        """This input divided per name by ``divisors`` (the TF drive: 1 at the run's reference time)."""
        import dataclasses

        return dataclasses.replace(self, divisors={str(k): float(v) for k, v in divisors.items()})

    def values_of(self, kinase: str) -> np.ndarray:
        """The knot values of one kinase (table/pchip)."""
        if isinstance(self.values, dict):
            if kinase not in self.values:
                raise InputError(f"[[inputs]] {self.id}: no values for kinase {kinase!r} (a missing value is an "
                                 f"error, never 1); the table has {sorted(self.values)}")
            v = self.values[kinase]
        else:
            v = self.values
        return np.asarray(v, dtype=float) / self.divisors.get(str(kinase), 1.0)


def _floats(x, what: str) -> tuple:
    if not isinstance(x, (list, tuple)) or not x:
        raise InputError(f"{what} must be a non-empty list of numbers")
    out = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise InputError(f"{what}: {v!r} is not a finite number (a missing value is an error, never 1)")
        out.append(float(v))
    return tuple(out)


def _increasing(grid: tuple, what: str, *, at_least: int) -> None:
    if len(grid) < at_least or any(b <= a for a, b in zip(grid, grid[1:])):
        raise InputError(f"{what} must be at least {at_least} strictly increasing times, got {list(grid)}")


def parse_inputs(entries, where: str, *, base=None) -> dict:
    """The ``[[inputs]]`` entries of a file as id -> Input (raises InputError, naming ``where`` and the entry).

    ``base``: the folder a relative ``bundle`` (kind ``ptmcurve``) is read from: the mechanism file's."""
    from phoskintime.networkmodel.model.expressions import ExpressionError, parse

    if not isinstance(entries, list):
        raise InputError(f"{where}: [[inputs]] must be an array of tables")
    out = {}
    for n, e in enumerate(entries, start=1):
        what = f"{where}: [[inputs]] #{n} ({e.get('id', '?')})"
        extra = sorted(set(e) - _KEYS)
        if extra:
            raise InputError(f"{what}: unknown key(s) {extra}; allowed {sorted(_KEYS)}")
        iid, kind = e.get("id"), e.get("kind")
        per = e.get("per", PER_OF.get(iid) if isinstance(iid, str) else None)
        if not isinstance(iid, str) or not iid.isidentifier():
            raise InputError(f"{what}: id must be {list(IDS)} or a global input's name (an identifier), got {iid!r}")
        if iid in out:
            raise InputError(f"{what}: {iid!r} is declared twice")
        if iid in IDS and per != PER_OF[iid]:
            raise InputError(f"{what}: per must be {PER_OF[iid]!r} for {iid!r}, got {per!r}")
        if iid not in IDS and per != "global":
            raise InputError(f"{what}: an input other than {list(IDS)} is a global input: per = \"global\" (one "
                             f"series for the model), got {per!r}")
        allowed = {"kinase": KINDS, "tf": TF_KINDS}.get(per, GLOBAL_KINDS)
        if kind not in allowed:
            raise InputError(f"{what}: kind must be one of {list(allowed)}, got {kind!r}")
        gain = e.get("gain", "")
        if gain and per != "kinase":
            raise InputError(f"{what}: gain is for the kinase_drive")
        if not isinstance(gain, str) or (gain and not gain.isidentifier()):
            raise InputError(f"{what}: gain must be a per-kinase parameter group's id or \"{NO_GAIN}\", got {gain!r}")
        if per == "global" and (e.get("kinases") is not None or isinstance(e.get("values"), dict)):
            raise InputError(f"{what}: a global input is one series: no kinases, values one list")
        ext = e.get("extrapolate", "hold")
        if ext not in ("hold", "baseline") or (ext == "baseline" and kind not in PCHIP_KINDS):
            raise InputError(f"{what}: extrapolate must be 'hold' (or 'baseline' for kind 'pchip' or 'ptmcurve'), "
                             f"got {ext!r}")
        if kind != "ptmcurve" and set(e) & _PTMCURVE_KEYS:
            raise InputError(f"{what}: {sorted(set(e) & _PTMCURVE_KEYS)} are for kind 'ptmcurve'")
        if per == "tf" and e.get("kinases") is not None:
            raise InputError(f"{what}: the TF drive names its TFs with tfs, not kinases")
        if per != "tf" and e.get("tfs") is not None:
            raise InputError(f"{what}: tfs is for the tf_drive")
        scope_key = "tfs" if per == "tf" else "kinases"
        kin = e.get(scope_key)
        if kin is not None and (not isinstance(kin, list) or not kin or not all(isinstance(k, str) for k in kin)):
            raise InputError(f"{what}: {scope_key} must be a non-empty list of names, got {kin!r}")
        if kin is not None and kind == "data":
            raise InputError(f"{what}: kind 'data' takes no kinases")
        if kin is not None and isinstance(e.get("values"), dict) and set(kin) - set(e["values"]):
            raise InputError(f"{what}: {scope_key} {sorted(set(kin) - set(e['values']))} have no values in the table "
                             "(a missing value is an error, never 1)")
        common = dict(id=iid, per=per, kind=kind, extrapolate=ext,
                      kinases=tuple(kin) if kin and per != "tf" else None, tfs=tuple(kin) if kin and per == "tf" else None,
                      doc=str(e.get("doc", "")), gain=str(gain),
                      source=str(e.get("source", "")), raw=dict(e))
        lam = e.get("lam")
        if lam is not None and kind != "smoothing_spline":
            raise InputError(f"{what}: lam is for kind 'smoothing_spline' only")
        if lam is not None and (isinstance(lam, bool) or not isinstance(lam, (int, float)) or not lam >= 0
                                or not math.isfinite(float(lam))):
            raise InputError(f"{what}: lam must be a finite number >= 0 (omit it to choose λ by GCV), got {lam!r}")
        if kind == "ptmcurve":
            if set(e) & {"value", "grid", "knots", "values"}:
                raise InputError(f"{what}: kind 'ptmcurve' takes no value, grid, knots or values (it reads the "
                                 "bundle's curves)")
            if kin is not None:
                raise InputError(f"{what}: kind 'ptmcurve' drives the names of its series table; no {scope_key}")
            knots, values, origin = ptmcurve_curves(e, what, base)
            out[iid] = Input(grid=knots, values=values, origin=origin, **common)
        elif kind in FROM_DATA:
            if set(e) & {"value", "grid", "knots", "values"}:
                raise InputError(f"{what}: kind {kind!r} takes no value, grid, knots or values (it reads the data)")
            out[iid] = Input(lam=None if lam is None else float(lam), **common)
        elif kind == "expr":
            if not isinstance(e.get("value"), str):
                raise InputError(f"{what}: kind 'expr' needs value = \"<expression in t>\"")
            try:
                ex = parse(e["value"])
            except ExpressionError as err:
                raise InputError(f"{what}: {err}") from None
            if ex.names - {"t"} or ex.arrays:
                raise InputError(f"{what}: an expr input may only read t, got {sorted(ex.names - {'t'})}")
            grid = _floats(e.get("grid"), f"{what}: grid")
            _increasing(grid, f"{what}: grid", at_least=2)
            out[iid] = Input(expression=ex, grid=grid, **common)
            try:  # finite on its own grid, or an error now (not in the solver)
                levels(out[iid], "", np.asarray(grid))
            except (ExpressionError, ArithmeticError, ValueError) as err:
                raise InputError(f"{what}: {err}") from None
        else:
            knots = _floats(e.get("knots"), f"{what}: knots")
            _increasing(knots, f"{what}: knots", at_least=2)
            vals = e.get("values")
            if isinstance(vals, dict):
                table = {}
                for k, v in vals.items():
                    table[str(k)] = _floats(v, f"{what}: values of {k!r}")
                    if len(table[str(k)]) != len(knots):
                        raise InputError(f"{what}: values of {k!r} has {len(table[str(k)])} entries for "
                                         f"{len(knots)} knots")
                values = table
            else:
                values = _floats(vals, f"{what}: values")
                if len(values) != len(knots):
                    raise InputError(f"{what}: {len(values)} values for {len(knots)} knots")
            out[iid] = Input(grid=knots, values=values, **common)
        if per == "tf":
            _positive(out[iid], what)
    return out


def _positive(inp: Input, what: str) -> None:
    """The TF drive is an activity, a fold change: every knot value (``expr``: its value on its grid) above 0."""
    if inp.kind == "expr":
        vals = {"": levels(inp, "", np.asarray(inp.grid))}
    elif isinstance(inp.values, dict):
        vals = {k: np.asarray(v, float) for k, v in inp.values.items()}
    else:
        vals = {"": np.asarray(inp.values, float)}
    for name, v in vals.items():
        if not np.all(v > 0.0):
            raise InputError(f"{what}: a TF drive is an activity (a fold change), so every value must be above 0"
                             f"{' (' + name + ')' if name else ''}; got {[float(x) for x in v]}")


def _bundle_value_type(meta: dict, what: str) -> str:
    from phoskintime.study.convert import ConvertError, value_type

    try:
        return value_type((meta.get("dataset") or {}).get("value_type"), f"{what}: metadata.json dataset")
    except ConvertError as err:
        raise InputError(str(err)) from None


def _to_fc(v: np.ndarray, vtype: str, ref: float) -> np.ndarray:
    """Values of the bundle's scale as fold changes (``ref``: the value at the reference time, intensities only)."""
    if vtype == "linear_fc":
        return v
    if vtype == "log2_fc":
        return np.exp2(v)
    if vtype == "intensity":
        return v / ref
    return np.exp2(v - ref)  # log2_intensity


def ptmcurve_curves(e: dict, what: str, base=None) -> tuple:
    """The knots, the per-kinase fold-change values and the record of a ``kind = "ptmcurve"`` input (T2.2).

    Reads ``metadata.json``, ``curves.csv`` and, with ``draw``, ``samples.csv`` of the bundle (columns by name).

    Returns:
        tuple: (knots in min, {kinase: values}, origin record).

    Raises:
        InputError: A missing bundle, file, series or condition, another format, a time grid that differs between
            the kinases, or a curve that is not positive where it is a fold change.
    """
    import hashlib
    import json
    from pathlib import Path

    import pandas as pd

    from phoskintime.networkmodel.data.time_columns import unit_factor

    folder = e.get("bundle")
    if not isinstance(folder, str) or not folder.strip():
        raise InputError(f"{what}: kind 'ptmcurve' needs bundle = \"<the ptmcurve bundle folder>\"")
    path = Path(folder).expanduser()
    if not path.is_absolute() and base is not None:
        path = Path(base) / path
    series = e.get("series")
    if not isinstance(series, dict) or not series or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in series.items()):
        raise InputError(f"{what}: kind 'ptmcurve' needs series = {{ <kinase> = \"<site_id in the bundle>\" }}, "
                         f"got {series!r}")
    draw = e.get("draw")
    if draw is not None and (isinstance(draw, bool) or not isinstance(draw, int) or draw < 0):
        raise InputError(f"{what}: draw must be a sample number (a whole number >= 0), got {draw!r}")
    files = {"metadata.json": path / "metadata.json", "curves.csv": path / "curves.csv"}
    if draw is not None:
        files["samples.csv"] = path / "samples.csv"
    for name, f in files.items():
        if not f.is_file():
            hint = " (ptmcurve writes it only with smooth --samples N)" if name == "samples.csv" else ""
            raise InputError(f"{what}: {f} not found{hint}")
    meta = json.loads(files["metadata.json"].read_text(encoding="utf-8"))
    if meta.get("format_version") not in PTMCURVE_FORMATS:
        raise InputError(f"{what}: {path.name}: format_version {meta.get('format_version')!r}; the ptmcurve drive "
                         f"reads formats {list(PTMCURVE_FORMATS)} (ptmcurve >= 0.5.0)")
    vtype = _bundle_value_type(meta, what)
    try:
        to_min = unit_factor(str((meta.get("dataset") or {}).get("time_unit") or "min"))
    except ValueError as err:
        raise InputError(f"{what}: {err}") from None
    table = pd.read_csv(files["curves.csv"], dtype={"site_id": str, "condition": str}, keep_default_na=False)
    need = {"site_id", "condition", "time", "mean", "sd"}
    if need - set(table.columns):
        raise InputError(f"{what}: curves.csv lacks {sorted(need - set(table.columns))}")
    conds = sorted(set(table["condition"]))
    cond = e.get("condition")
    if cond is None:
        if len(conds) != 1:
            raise InputError(f"{what}: the bundle has the conditions {conds}: name one with condition = \"...\"")
        cond = conds[0]
    if cond not in conds:
        raise InputError(f"{what}: condition {cond!r} is not in the bundle ({conds})")
    samples = None
    if draw is not None:
        samples = pd.read_csv(files["samples.csv"], dtype={"site_id": str, "condition": str}, keep_default_na=False)
        if {"site_id", "condition", "sample", "time", "value"} - set(samples.columns):
            raise InputError(f"{what}: samples.csv lacks "
                             f"{sorted({'site_id', 'condition', 'sample', 'time', 'value'} - set(samples.columns))}")
    from phoskintime.study.sources import SourceError, reference_time

    try:  # the observations' reference: contrasts.csv, else statistics.ref_time (study.sources, as the study reads)
        ref_time, ref_from = reference_time(path, meta)
    except SourceError as err:
        raise InputError(f"{what}: {err}") from None
    knots, values, band, refs = None, {}, {}, {}
    for kinase, sid in sorted(series.items()):
        rows = table[(table["site_id"] == sid) & (table["condition"] == cond)]
        if rows.empty:
            raise InputError(f"{what}: no curve for {kinase} (site_id {sid!r}, condition {cond!r}) in curves.csv")
        rows = rows.assign(time=pd.to_numeric(rows["time"]) * to_min).sort_values("time")
        t = rows["time"].to_numpy(float)
        mean, sd = pd.to_numeric(rows["mean"]).to_numpy(float), pd.to_numeric(rows["sd"]).to_numpy(float)
        if not (np.isfinite(mean).all() and np.isfinite(sd).all()):
            raise InputError(f"{what}: the curve of {kinase} ({sid!r}) has missing values")
        own = ref_time.get((sid, cond)) if isinstance(ref_time, dict) else ref_time
        tref = float(own) * to_min if isinstance(own, (int, float)) else float(t[0])
        if not t[0] - 1e-9 <= tref <= t[-1] + 1e-9:
            raise InputError(f"{what}: the reference time {tref:g} min of {kinase} ({sid!r}) is outside its curve "
                             f"({t[0]:g} to {t[-1]:g} min)")
        refs[str(kinase)] = tref
        ref = float(np.interp(tref, t, mean))
        v, ref_v = mean, ref
        if samples is not None:
            got = samples[(samples["site_id"] == sid) & (samples["condition"] == cond)
                          & (pd.to_numeric(samples["sample"]) == draw)]
            if got.empty:
                raise InputError(f"{what}: samples.csv has no sample {draw} for {kinase} ({sid!r}, {cond!r})")
            got = got.assign(time=pd.to_numeric(got["time"]) * to_min).sort_values("time")
            if not np.allclose(got["time"].to_numpy(float), t):
                raise InputError(f"{what}: the sample times of {kinase} differ from its curve's")
            v = pd.to_numeric(got["value"]).to_numpy(float)
            ref_v = float(np.interp(tref, t, v))  # a sample is a fold change of its own value at the reference
        fc = _to_fc(v, vtype, ref_v)
        if not (np.isfinite(fc).all() and (fc > 0).all()):
            raise InputError(f"{what}: the {'sample' if samples is not None else 'curve'} of {kinase} ({sid!r}) is "
                             "not a positive fold change at every time (a linear value type below 0?)")
        if knots is None:
            knots = tuple(float(x) for x in t)
        elif not np.allclose(knots, t):
            raise InputError(f"{what}: the curves of the kinases have different time grids; smooth them on one grid")
        values[str(kinase)] = tuple(float(x) for x in fc)
        lo, hi = _to_fc(mean - Z_BAND * sd, vtype, ref), _to_fc(mean + Z_BAND * sd, vtype, ref)
        band[str(kinase)] = {"mean": [float(x) for x in _to_fc(mean, vtype, ref)],
                             "lower": [float(x) for x in lo], "upper": [float(x) for x in hi]}
    _increasing(knots, f"{what}: the curves' times", at_least=2)
    origin = {"package": meta.get("package", "ptmcurve"), "version": meta.get("version"),
              "format_version": meta.get("format_version"), "bundle": str(folder),
              "sha256": {n: hashlib.sha256(f.read_bytes()).hexdigest() for n, f in files.items()},
              "series": dict(sorted(series.items())), "condition": cond,
              "curve": "mean" if draw is None else f"sample {draw}", "value_type": vtype,
              # ptmcurve's opt-in per-series noise changes curves.csv sd (metadata.json noise.mode); absent: default
              "noise_mode": str((meta.get("noise") or {}).get("mode") or "default"),
              "reference_time": {"by_kinase": refs, "from": ref_from or "the curve's first time"},
              "band": {"level": 0.95, "of": "the mean curve (posterior SD of f(t), not measurement noise)",
                       "times": list(knots), "by_kinase": band}}
    return knots, values, origin


def smoothing_spline(t, y, lam=None) -> tuple:
    """A cubic smoothing spline through (t, y) and its λ (``scipy.interpolate.make_smoothing_spline``).

    With ``lam`` None, λ minimises the generalised cross-validation score n·RSS(λ) / (n − tr H(λ))² over ln λ, H(λ)
    being the smoother's hat matrix (its columns: the splines through the unit vectors), the criterion scipy uses for
    ``lam=None``; computing it here makes λ known, which scipy does not return.

    Returns:
        tuple: (spline, λ, effective degrees of freedom tr H).
    """
    from scipy.interpolate import make_smoothing_spline
    from scipy.optimize import minimize_scalar

    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    n = t.size
    eye = np.eye(n)

    def trace(lam):
        return float(np.trace(make_smoothing_spline(t, eye, lam=lam)(t)))

    if lam is None:
        def gcv(log_lam):
            lam_ = float(np.exp(log_lam))
            rss = float(np.sum((make_smoothing_spline(t, y, lam=lam_)(t) - y) ** 2))
            return n * rss / max(n - trace(lam_), 1e-12) ** 2

        span = float(t[-1] - t[0])
        lo, hi = np.log(1e-12 * span ** 3), np.log(1e6 * span ** 3)  # λ has units time³: the range scales with T³
        grid = np.linspace(lo, hi, 61)
        k = int(np.argmin([gcv(g) for g in grid]))
        res = minimize_scalar(gcv, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]), method="bounded",
                              options={"xatol": 1e-6})
        lam = float(np.exp(res.x))
    return make_smoothing_spline(t, y, lam=float(lam)), float(lam), trace(float(lam))


def levels(inp: Input, kinase: str, times) -> np.ndarray:
    """The input of one kinase at ``times`` (expr: the expression; table: linear; pchip: the PCHIP cubic)."""
    t = np.asarray(times, dtype=float)
    if inp.kind == "expr":
        out = np.empty(t.size)
        for i, ti in enumerate(t.ravel()):
            v = inp.expression.evaluate({"t": float(ti)})
            if not math.isfinite(float(v)):
                raise InputError(f"[[inputs]] {inp.id}: {inp.expression.text!r} is not finite at t = {ti:g}")
            out[i] = float(v)
        return out.reshape(t.shape) / inp.divisors.get(str(kinase), 1.0)
    knots = np.asarray(inp.grid, dtype=float)
    vals = inp.values_of(kinase)
    if inp.kind == "table":
        return np.interp(t, knots, vals)  # constant before the first and after the last knot (hold)
    if inp.kind in PCHIP_KINDS:
        from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

        drive = KinaseDrive(knots, vals[None, :], extrapolation=inp.extrapolate)
        return np.asarray([drive.evaluate(float(ti))[0] for ti in t.ravel()]).reshape(t.shape)
    raise InputError(f"[[inputs]] {inp.id}: kind {inp.kind!r} has no levels of its own (it reads the data)")


# ---- SBML ----------------------------------------------------------------------------------------------------------
_SBML_FN = {"exp": "exp", "log": "ln", "sqrt": "sqrt", "abs": "abs"}
_SBML_CMP = {ast.Lt: "lt", ast.LtE: "leq", ast.Gt: "gt", ast.GtE: "geq", ast.Eq: "eq", ast.NotEq: "neq"}
_SBML_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}


def _sbml(node) -> str:
    from phoskintime.networkmodel.exchange.sbml import num

    if isinstance(node, ast.Expression):
        return _sbml(node.body)
    if isinstance(node, ast.Constant):
        return num(float(node.value))
    if isinstance(node, ast.Name):
        if node.id != "t":
            raise InputError(f"name {node.id!r} has no SBML form in an input")
        return "time"
    if isinstance(node, ast.UnaryOp):
        return f"({'-' if isinstance(node.op, ast.USub) else '+'}{_sbml(node.operand)})"
    if isinstance(node, ast.BinOp):
        return f"({_sbml(node.left)} {_SBML_BIN[type(node.op)]} {_sbml(node.right)})"
    if isinstance(node, ast.Compare):
        return f"{_SBML_CMP[type(node.ops[0])]}({_sbml(node.left)}, {_sbml(node.comparators[0])})"
    if isinstance(node, ast.Call):
        name, args = node.func.id, [_sbml(a) for a in node.args]
        if name in _SBML_FN:
            return f"{_SBML_FN[name]}({', '.join(args)})"
        if name in ("min", "max"):
            out = args[0]
            for a in args[1:]:  # nested piecewise: the L3V1 core has no min/max
                cmp = "lt" if name == "min" else "gt"
                out = f"piecewise({out}, {cmp}({out}, {a}), {a})"
            return out
        if name == "clip":
            x, lo, hi = args
            return f"piecewise({lo}, lt({x}, {lo}), piecewise({hi}, gt({x}, {hi}), {x}))"
        if name == "if_else":
            c, a, b = args
            return f"piecewise({a}, {c}, {b})"
    raise InputError(f"{ast.unparse(node)!r} has no SBML form in an input (the reductions read arrays)")


def sbml_formula(inp: Input, kinase: str) -> str:
    """The SBML infix formula of one kinase's input, in ``time``."""
    from phoskintime.networkmodel.exchange.sbml import num, piecewise_pchip

    if inp.kind == "expr":
        d = inp.divisors.get(str(kinase), 1.0)
        return _sbml(inp.expression.tree) if d == 1.0 else f"({_sbml(inp.expression.tree)}) / {num(d)}"
    knots = np.asarray(inp.grid, dtype=float)
    vals = inp.values_of(kinase)
    if inp.kind in PCHIP_KINDS:
        from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

        drive = KinaseDrive(knots, vals[None, :], extrapolation=inp.extrapolate)
        return piecewise_pchip(knots, vals, drive.slopes[0], drive.extrapolation, drive.tau)
    if inp.kind == "table":
        terms = [num(vals[0]), f"lt(time, {num(knots[0])})"]
        for i in range(knots.size - 1):
            slope = (vals[i + 1] - vals[i]) / (knots[i + 1] - knots[i])
            terms += [f"{num(vals[i])} + {num(slope)} * (time - {num(knots[i])})", f"lt(time, {num(knots[i + 1])})"]
        terms.append(num(vals[-1]))
        return f"piecewise({', '.join(terms)})"
    raise InputError(f"[[inputs]] {inp.id}: kind 'data' is written by make_plan from the data")


def record(inp: Input) -> dict:
    """What a model records about an input (manifest, bundle): it is prescribed, not observed."""
    rec = {"id": inp.id, "per": inp.per, "kind": inp.kind, "role": "input", "observed": False,
           **({"kinases": list(inp.kinases)} if inp.kinases else {}),
           **({"tfs": list(inp.tfs)} if inp.tfs else {}),
           **({"lam": inp.lam} if inp.lam is not None else {}),
           **({"gain": inp.gain} if inp.gain else {}),
           "extrapolate": inp.extrapolate, "source": inp.source, "doc": inp.doc}
    if inp.kind == "expr":
        rec.update(value=inp.expression.text, grid=list(inp.grid))
    elif inp.kind in ("table", *PCHIP_KINDS):
        rec.update(knots=list(inp.grid), values=({k: list(v) for k, v in inp.values.items()}
                                                 if isinstance(inp.values, dict) else list(inp.values)))
    if inp.origin:
        rec["origin"] = inp.origin
    if inp.divisors:  # tf_drive: divided by its value at the run's reference time (the record keeps the file's)
        rec["value_at_reference"] = dict(inp.divisors)
    return rec


def global_inputs(inputs: dict) -> list:
    """The global inputs of a file's ``[[inputs]]`` (id -> Input), in file order."""
    return [i for i in inputs.values() if i.is_global]


def gain_group(mech, table=None):
    """The parameter group that scales the kinase drive (``gain``; parameter_table.Group), or None for a drive
    without gain (``gain = "none"``).

    Default (no ``gain``): the one group tagged ``kinase_gain`` (c_k in the presets).

    Raises:
        InputError: ``gain`` names no per-kinase group, or without ``gain`` the table has not exactly one group
            tagged ``kinase_gain``.
    """
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    t = ParameterTable.of(mech) if table is None else table
    inp = (getattr(mech, "inputs", None) or {}).get("kinase_drive")
    gain = getattr(inp, "gain", "") if inp is not None else ""
    if gain == NO_GAIN:
        return None
    if gain:
        g = next((g for g in t.groups if g.id == gain), None)
        if g is None or g.per != "kinase":
            raise InputError(f"{getattr(mech, 'path', '?')}: [[inputs]] kinase_drive gain = {gain!r} is not a "
                             f"per-kinase parameter group of the file ({[x.id for x in t.groups if x.per == 'kinase']})")
        return g
    hits = t.tagged("kinase_gain")
    if len(hits) != 1:
        raise InputError(f"{getattr(mech, 'path', '?')}: the kinase drive's gain is the one per-kinase group tagged "
                         f"'kinase_gain' (c_k in the presets); the file has {[g.id for g in hits]}. Tag one group, "
                         "name it with [[inputs]] kinase_drive gain = \"<group>\", or declare gain = \"none\"")
    return hits[0]

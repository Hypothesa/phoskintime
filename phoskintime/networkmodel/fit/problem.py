"""The PhosKinTime problem definition: one builder for the fit's objective and for every rebuild (D1, D2 P2).

A :class:`Problem` holds what defines the estimation problem of one networkmodel run: the network and ``System`` (ODE
model, kinase/TF drives, initial-condition policy, observation model), the loss data with its baselines, the
parameter layout (names, raw bounds, the zero-influence mask, the start θ), the parameterisation mode, the prior, the
noise model and the objective built from them. It is created by the same code for the fit (``build_problem`` with the
runner's live settings, then ``fit_prior``) and for every rebuild (``load_problem``: the run's recorded settings,
inputs and resolved priors), so the PEtab problem the fit, the profiles, the Laplace posterior and the empirical-Bayes
loop give to sbmlsim (``phoskintime.networkmodel.exchange.petab.export_problem``), the T1.6 design report and the exports all
evaluate the objective the fit minimised.

The objective is the run's SBML model's (:meth:`Problem.numpy_objective`, ``phoskintime.networkmodel.fit.objective_np``): the one
place PhosKinTime evaluates it (``value``, ``terms``).

The model specification ``<run>/model_spec/`` (written ONCE; a write never replaces a file with other content):

- before the fit (``write_model_spec``): ``spec.json`` (the input files with their sha256, the run's recorded
  effective settings and options, parameterisation, observation and noise model, lambdas, seed, the priors file and ``priors_resolved.csv`` with their sha256, the parameter
  names), ``lower.npy``, ``upper.npy``, ``fixed_mask.npy`` (zero-influence coordinates and other fixed ones) and
  ``theta_start.npy`` (the first start of the fit);
- after the fit (``write_fit``): ``theta_hat.npy``, ``fit.json`` (objective total, data term and prior term at θ̂)
  and, with a multistart, ``multistart_solutions.npy`` (the best kept solutions, the profile reference starts).

Paths in ``spec.json`` that point into the run folder are stored relative to it, so a copied or moved run folder is
rebuilt from its own files (this supersedes the V27 fix). A rebuild verifies every recorded sha256 and fails with
:class:`ModelSpecError` if an input changed, and (P2) checks that the rebuilt objective at θ̂ equals ``fit.json``
(relative tolerance ``phoskintime.networkmodel.utils.REBUILD_TOLERANCE_REL`` = 1e-8 of max(1, |f|)); a mismatch raises.

A run folder with ``posterior_payload/`` but no ``model_spec/`` (made before this module) is refused with a clear
message: re-run the fit.
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

SPEC_DIR = "model_spec"
SPEC_FILE = "spec.json"
#: One row per model parameter (mechanism v2, step 4): ``parameter_rows``.
PARAMETER_TABLE_FILE = "parameter_table.tsv"
FIT_FILE = "fit.json"
SPEC_FORMAT = "phoskintime.model_spec/1"
INPUT_KEYS = ("kinase_net", "tf_net", "ms", "rna", "kinopt", "tfopt", "collectri", "conditions", "mechanism")
ARRAY_FILES = {"lower": "lower.npy", "upper": "upper.npy", "fixed_mask": "fixed_mask.npy",
               "theta_start": "theta_start.npy"}
THETA_HAT_FILE = "theta_hat.npy"
SOLUTIONS_FILE = "multistart_solutions.npy"
PAYLOAD_DIR_OLD = "posterior_payload"


class ModelSpecError(RuntimeError):
    """A model specification that cannot be written (another content exists) or rebuilt (missing, changed inputs, a
    different layout, or a rebuilt objective that differs from the fit's)."""


# ----------------------------------------------------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------------------------------------------------
def spec_dir(run_dir) -> Path:
    """``<run_dir>/model_spec``.

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        Path: The model specification folder.
    """
    return Path(run_dir) / SPEC_DIR


def write_once(path, data: bytes) -> bool:
    """Write ``data`` to ``path`` unless the file exists; an existing file must hold exactly ``data``.

    A resumed run in the same folder writes the same bytes again, which is accepted (nothing is replaced). The write
    goes to a temporary file in the same folder first, which is then renamed onto ``path``.

    Args:
        path (str | Path): Target file.
        data (bytes): Content.

    Returns:
        bool: True if the file was written, False if it existed with the same content.

    Raises:
        ModelSpecError: If the file exists with other content.
    """
    path = Path(path)
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise ModelSpecError(f"{path} exists with other content; the model specification is written once and never "
                             "replaced (use a new output folder, or remove the old run's model_spec/).")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def _npy_bytes(array) -> bytes:
    """The ``.npy`` bytes of ``array``."""
    buf = io.BytesIO()
    np.save(buf, np.asarray(array))
    return buf.getvalue()


def _json_bytes(obj) -> bytes:
    """Indented, key-sorted JSON bytes (deterministic, so a resumed run writes the same bytes)."""
    return (json.dumps(obj, indent=2, sort_keys=True, default=_jsonable) + "\n").encode("utf-8")


def _jsonable(value):
    """JSON form of numpy scalars and arrays (``json.dumps`` default)."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def sha256(path) -> str | None:
    """SHA-256 of a file (``phoskintime.common.results.file_sha256``), None if it is not a file."""
    from phoskintime.common.results import file_sha256

    return file_sha256(path)


def relative_to_run(path, run_dir) -> str:
    """The path as stored in spec.json: relative to the run folder when it points into it, else absolute.

    Args:
        path (str | Path): A file path (relative ones resolve against the working directory, as in the run).
        run_dir (str | Path): The run folder.

    Returns:
        str: POSIX path.
    """
    p = Path(path).expanduser().resolve()
    root = Path(run_dir).expanduser().resolve()
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_in_run(entry: str, run_dir) -> Path:
    """The file a spec.json path names: relative paths are relative to the run folder.

    Args:
        entry (str): Stored path.
        run_dir (str | Path): The run folder.

    Returns:
        Path: The file path.
    """
    p = Path(entry)
    return p if p.is_absolute() else Path(run_dir) / p


def _file_record(path, run_dir) -> dict:
    """``{"path": stored path, "sha256": digest}`` of one file."""
    return {"path": relative_to_run(path, run_dir), "sha256": sha256(path)}


#: The shipped family files switched to the mrna_protein skeleton preset (no-hardcoding run, round 2), and then gained
#: the basal-rate group k_basal (N32, owner decision 2026-12-21; per site with where = "no_kinase", so a network without
#: a site lacking kinase weight -- every run made before N32, which rebuilds with sites_without_kinase = "keep" -- has no
#: parameter of it), and then took k_basal's prior centre, width and start from its design bounds (owner decision
#: 2026-12-22; a run rebuilds with the prior of its own priors_resolved.csv): sha256 of an earlier shipped file -> sha256
#: of the file that replaced it. They compile to the same
#: model (tests/test_skeleton_equivalence.py, the goldens), so a run that recorded an earlier file rebuilds from the
#: current one; the rebuild still checks the objective at theta_hat against fit.json. Table in CHANGELOG.md.
SHIPPED_FILE_SHA256 = {
    # the fitted_mrna_start example gains the basal-rate group k_basal (N32), as the family files did
    "14229763e0ca239838885aa53178ac66530fcfa58322e4bbac6d7ba07f436b1a":
        "f2117d8a21a7a8eb6be25fd3db716fe73ee576c5765c7bb5d7dd3b94ac845a10",  # models/examples/fitted_mrna_start.toml
    # V73 (3), owner decision 2026-12-22: the shipped priors files without c_k's waiver, and c_k's width
    # "design_range/4_within_bounds" (every prior is truncated to its bounds and passes the mass check, the shipped
    # ones too). A rebuild reads the run's own priors_resolved.csv, so its prior term is the one it was fitted with.
    "b043607cc940593368a0edd8a73baaaef075d2f2de8e158b58128b14b824e98b":
        "3717444967d913974ea832841b21c4c86e0e4ce8cc29215ca1f1f8d75c95d3e2",  # configs/priors_lognormal.toml
    "59ba1dab2b404cf3b5ece19972c8bcdc290834cd7ba166e6161294deea268a14":
        "0584f9bb73a05343424ac7995462067603e8505a5ad5f95494207678be25fdbe",  # configs/priors_likelihood.toml
    "e92aac5896150e7ee934d8fc74de601c8cbab400be142eabf1936430284d00b2":  # the waiver-free files of d2ad0a9
        "3717444967d913974ea832841b21c4c86e0e4ce8cc29215ca1f1f8d75c95d3e2",  # configs/priors_lognormal.toml
    "42c74145fc7794acf91ec329e65fda029dd874b67f2059c1b46f33d6b6c85543":
        "0584f9bb73a05343424ac7995462067603e8505a5ad5f95494207678be25fdbe",  # configs/priors_likelihood.toml
    # v0.7.x -> the current file
    "a699ca3954533e35f0a1cd974466510da940a06375ccdd6a416fcccfbb30f540":
        "e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0",  # models/distributive.toml
    "9cc6fc7b7359ea38f60f326f5e438e348aab2d034f9793b7ae7ba7557e101d56":
        "de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc",  # models/sequential.toml
    "e78a8f227e3fe3d6043b47555355e76b62619a7ee57b1e31bacefea0db05147e":
        "a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b",  # models/combinatorial.toml
    "aea966a8a8ecbf6eb9dd5a91ac07826c6fd204f79080d3146d432c0c8b18f5ba":
        "d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a",  # models/saturation.toml
    # the skeleton-preset files (v0.7.2) -> the current file
    "bf5d1ffd59f7d872ace660796da460f5ef772c1a76e372f23e6768b74714cb30":
        "e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0",  # models/distributive.toml
    "54985d4e4261ffa8f6d97a2099df75fb293c3371e77897f0d4c328add19b7154":
        "de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc",  # models/sequential.toml
    "45dfc31aab2b5a1da5be56e8d05efdfbfb871bc868c68d7ea6da9c4a9ef8b994":
        "a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b",  # models/combinatorial.toml
    "88e88e7136f75926b9b60f8cbfde57ce0d6d86cc2d763b83c899f1482e17e39c":
        "d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a",  # models/saturation.toml
    # round 4: the examples declare [mechanism] initial_condition_policy = "data" (read when a run starts, not by
    # the compiled model; a rebuild uses the run's recorded policy)
    "a7db6224992fb2015f02a2a2b88b95b767cb16280bfba5ec7233fc67767774b4":
        "9b1956fe2776b62b6d206e43d3bfdf7cda8c8c9777f7d5c44e265c9c98f98c27",  # models/examples/activator_repressor.toml
    "5f373f3043a6f37649b1a78a9617c519079e2d7cac0460382f69fa2be5661ca3":
        "477988c1e872c7deaa16876f382edba47e50bd943ac889cedb293f37f0bd587e",  # models/examples/activator_repressor_n2.toml
    "887f2fa1df6d0fdaa2f51342d5fb4b425f22a9b9649662709ff77986bd2b32f8":
        "e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0",  # models/distributive.toml (k_basal prior and start from the design bounds, 2026-12-22)
    "36fad44ac4b3ffc1d4a9a5a9a4e01ff8702ecf366f082ed15fcc825dfbada0ed":
        "de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc",  # models/sequential.toml (k_basal prior and start from the design bounds, 2026-12-22)
    "e1de9828128776f16649edbd3b49e473d0efb81240bfb6b011a99f3074dc069d":
        "d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a",  # models/saturation.toml (k_basal prior and start from the design bounds, 2026-12-22)
    "19a2f0a64c9be1f81303527f1b889c5e55208f6660b3a4f07994e30fd47db340":
        "a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b",  # models/combinatorial.toml (k_basal prior and start from the design bounds, 2026-12-22)
    "0aad199451ba7956453a004358303f0d609b4861267da85ae05a36b3af2940e0":
        "f2117d8a21a7a8eb6be25fd3db716fe73ee576c5765c7bb5d7dd3b94ac845a10",  # models/examples/fitted_mrna_start.toml (k_basal prior and start from the design bounds, 2026-12-22)
    "e9af5d5729500f0d4228967c8741cc83eb4e3f4c1066000a1165be37392e45fe":
        "e23c1ddfd5b1c3557e3a68051224f444f2f8f036d31bb3a34c8c33f61d59e8b0",  # models/distributive.toml (v0.7.4: the start values of the eight groups in the file)
    "b41aa9117f4ba55d4dc7b1cb06357a7dcb2f0fb71a16fa425650de60447ed7d8":
        "de67c5586f2cf7f3cfcd3a79c72a07d7afb4dcbf0f2bf1c703ffddbca9ccbddc",  # models/sequential.toml (v0.7.4: the start values of the eight groups in the file)
    "d919c6806cd1f6fe2fc7db00a1c2ad0214d47241db39acdd3a19be53c53b6157":
        "a56d239e1f9796a273f97eb081ef4770789eb1a55bcb47342fc941d379d7bc6b",  # models/combinatorial.toml (v0.7.4: the start values of the eight groups in the file)
    "532c84ebf6df12086bc6ca4b168a73c26910294810707707ff5579bf4e553c79":
        "d4d10dce2d8dc17bc1cbec19268a048a3e9f9878c7137a49aed8b8d60d946a1a",  # models/saturation.toml (v0.7.4: the start values of the eight groups in the file)
}


def verify_files(spec: dict, run_dir) -> dict[str, Path]:
    """Check every file recorded in ``spec`` (inputs, the pruned kinase network, the priors files) against its sha256.

    Args:
        spec (dict): The parsed spec.json.
        run_dir (str | Path): The run folder.

    Returns:
        dict[str, Path]: Input key -> resolved path (the inputs only).

    Raises:
        ModelSpecError: Listing every file that is missing or changed.
    """
    bad, inputs = [], {}
    records = [(f"input {k}", k, r) for k, r in (spec.get("inputs") or {}).items()]
    if spec.get("preprocessed_kinase_net"):
        records.append(("preprocessed_kinase_net", None, spec["preprocessed_kinase_net"]))
    for label in ("file", "resolved"):
        rec = (spec.get("prior") or {}).get(label)
        if rec:
            records.append((f"prior {label}", None, rec))
    for label, key, rec in records:
        path = resolve_in_run(rec["path"], run_dir)
        if key is not None:
            inputs[key] = path
        got = sha256(path)
        if rec.get("sha256") is None:
            continue
        if got is None:
            bad.append(f"{label}: {path} is missing")
        elif got != rec["sha256"] and not ((key == "mechanism" or label == "prior file")
                                           and SHIPPED_FILE_SHA256.get(rec["sha256"]) == got):
            bad.append(f"{label}: {path} changed (sha256 {got[:12]}…, recorded {rec['sha256'][:12]}…)")
    if bad:
        raise ModelSpecError("The run cannot be rebuilt, its recorded files differ: " + "; ".join(bad))
    return inputs


def read_spec(run_dir) -> dict:
    """The parsed ``<run>/model_spec/spec.json``.

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        dict: The specification.

    Raises:
        ModelSpecError: If the run has only the old ``posterior_payload/`` (made before the model specification).
        FileNotFoundError: If the run has no model specification at all.
    """
    path = spec_dir(run_dir) / SPEC_FILE
    if not path.is_file():
        if (Path(run_dir) / PAYLOAD_DIR_OLD).is_dir():
            raise ModelSpecError(
                f"{run_dir} has posterior_payload/ but no {SPEC_DIR}/: the run was made before the model "
                "specification (phoskintime.networkmodel.fit.problem) and cannot be rebuilt by this version; re-run its fit.")
        raise FileNotFoundError(f"{path} not found: no model specification (every fit writes {SPEC_DIR}/).")
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("format") != SPEC_FORMAT:
        raise ModelSpecError(f"{path}: unknown format {spec.get('format')!r} (expected {SPEC_FORMAT}).")
    return spec


def read_fit(run_dir) -> dict | None:
    """``fit.json`` of the run, None before the fit has finished.

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        dict | None: objective, data_term, prior_term (and the breakdown) at θ̂.
    """
    path = spec_dir(run_dir) / FIT_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_arrays(run_dir) -> dict[str, np.ndarray]:
    """The arrays of the model specification: lower, upper, fixed_mask, theta_start and (after the fit) theta_hat and
    multistart_solutions.

    Args:
        run_dir (str | Path): The run folder.

    Returns:
        dict[str, np.ndarray]: The arrays present.
    """
    d = spec_dir(run_dir)
    out = {k: np.load(d / f) for k, f in ARRAY_FILES.items() if (d / f).is_file()}
    for k, f in (("theta_hat", THETA_HAT_FILE), ("multistart_solutions", SOLUTIONS_FILE)):
        if (d / f).is_file():
            out[k] = np.load(d / f)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# the problem
# ----------------------------------------------------------------------------------------------------------------------
def parameter_names(slices, idx, table=None) -> list[str]:
    """Parameter names in θ order (``model.parameter_table``): ``c_k[kinase]``, ``Dp_i[protein_site]``, a global group
    by its id, the other groups as ``<group>[protein]``.

    Args:
        slices (dict): {parameter group: slice of θ}.
        idx: The model index (kinases, proteins, sites).
        table: The model's ParameterTable (None: the shipped table).

    Returns:
        list[str]: One name per model parameter.
    """
    from phoskintime.networkmodel.model.parameter_table import ParameterTable

    return (table or ParameterTable.default()).with_aux(slices).names(slices, idx)


@dataclass
class Problem:
    """One estimation problem (see the module docstring). Built by ``build_problem``; ``finalize`` adds the prior's
    fitted hyperparameters to the θ layout; ``numpy_objective`` is the one objective.

    Attributes:
        net (SimpleNamespace): ``PosteriorObjective.build_run_system``'s result (network, data frames, System).
        settings (dict): The settings the problem was built from (live for the fit, recorded for a rebuild).
        loss_data (dict): The loss arrays (with the baseline indices).
        solver_times (np.ndarray): The solve's time grid.
        data_mode: The fitted modalities (DataMode).
        slices (dict): {parameter group: slice of θ}.
        custom_bounds (dict): The physical design bounds per group: the mechanism file's ``[[parameters]]`` rules
            (``utils.mechanism_bounds``).
        bound_record (dict): The rules and their evaluated values (``utils.mechanism_bounds``).
        design_lower (np.ndarray): Raw design bounds before the zero-influence mask (model block).
        design_upper (np.ndarray): Raw design bounds before the zero-influence mask (model block).
        lower (np.ndarray): Raw lower bounds of θ (mask applied; tails included after ``finalize``).
        upper (np.ndarray): Raw upper bounds of θ.
        fixed_mask (np.ndarray): Coordinates fixed at their start value (zero data influence, N24).
        theta_start (np.ndarray): The first start of the fit (raw).
        parameter_names (list[str]): Names in θ order.
        zero_influence (dict): ``utils.zero_influence_parameters`` record (and ``names``: the fixed parameters).
        lambdas (dict): The weights "protein", "rna", "phospho", "prior" (floats).
        optimizer (str): Label of the fit (recorded in model_spec; the fit is sbmlsim's least squares).
        max_iter (int): Recorded in model_spec (0: sbmlsim's own iteration limit applies).
        tol (float): Optimizer tolerance.
        seed (int): Base seed.
        parameterisation (str): Raw ↔ physical transform ("softplus" or "log"), explicit from the settings.
        observation_model (str): "linear_fc_mse" or "log_fc_gaussian".
        prior: The ``phoskintime.networkmodel.fit.priors.Prior`` (None before ``finalize`` / without a prior).
        noise: The ``phoskintime.networkmodel.fit.noise.NoiseModel`` (set by ``finalize``; the estimated σ_m on the tail of θ).
        finalized (bool): ``finalize`` has run (the θ layout is fixed).
        theta_hat (np.ndarray | None): The fitted θ (a rebuild after the fit).
        fit (dict | None): ``fit.json`` (a rebuild after the fit).
        run_dir (Path | None): The run folder of a rebuild.
        spec (dict | None): spec.json (a rebuild).
        multistart_solutions (np.ndarray | None): The kept multistart solutions (a rebuild after the fit).
        prior_file: The priors file (the fit).
        prior_record (dict): Extra metadata of the fit's prior (n_obs, pseudo-observation weight, c_k centre).
    """
    net: Any
    settings: dict
    loss_data: dict
    solver_times: np.ndarray
    data_mode: Any
    #: θ's layout: group -> slice in θ order (model.params.Layout; ``slices`` is its deprecated name)
    layout: dict
    custom_bounds: dict
    design_lower: np.ndarray
    design_upper: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    fixed_mask: np.ndarray
    theta_start: np.ndarray
    parameter_names: list
    zero_influence: dict
    lambdas: dict
    optimizer: str
    max_iter: int
    tol: float
    seed: int
    parameterisation: str
    observation_model: str
    prior: Any = None
    noise: Any = None
    #: the per-parameter coordinates of this problem (model.parameterisation.Coordinates; None: the run's mode),
    #: set when θ is built; its objectives convert with them (objective_np.Objective)
    coordinates: Any = None
    finalized: bool = False
    theta_hat: np.ndarray | None = None
    fit: dict | None = None
    run_dir: Path | None = None
    spec: dict | None = None
    multistart_solutions: np.ndarray | None = None
    prior_file: Any = None
    prior_record: dict = field(default_factory=dict)
    bound_record: dict = field(default_factory=dict)
    #: every parameter's resolved bounds: parameter, sbml_id, lower, upper, fixed, level, source, reason
    #: (model.bound_select; ``phoskintime bounds show``)
    bound_rows: list = field(default_factory=list)
    _objectives: dict = field(default_factory=dict, repr=False)

    # ---- views ---------------------------------------------------------------------------------------------------
    @property
    def sys(self):
        """The model ``System``."""
        return self.net.sys

    @property
    def idx(self):
        """The model index."""
        return self.net.idx

    @property
    def slices(self) -> dict:
        """Deprecated: ``layout`` (named parameters; a preset's groups keep their names)."""
        from phoskintime.networkmodel.model.params import deprecated_slices

        return deprecated_slices(self.layout)

    @property
    def n_model(self) -> int:
        """Number of model (ODE) parameters: the head of θ covered by the slices."""
        return max(int(sl.stop) for sl in self.layout.values())

    @property
    def n_hyper(self) -> int:
        """Number of fitted prior hyperparameters on the tail of θ (pooling fixed_tau)."""
        return int(getattr(self.prior, "n_hyper", 0) or 0) if self.finalized else 0

    # ---- the objective -------------------------------------------------------------------------------------------
    def set_prior(self, prior) -> None:
        """Replace the prior after ``finalize`` without changing the θ layout (the empirical-Bayes outer loop).

        Args:
            prior: The new ``phoskintime.networkmodel.fit.priors.Prior`` (same hyperparameter count).
        """
        if int(getattr(prior, "n_hyper", 0) or 0) != self.n_hyper:
            raise ValueError("set_prior: the new prior changes the θ layout")
        self.prior = prior
        self._objectives.pop(("numpy", False), None)

    def numpy_unsupported(self) -> list[str]:
        """Settings the objective (``phoskintime.networkmodel.fit.objective_np``) does not define; empty when it covers the problem.
        Only pooling fixed_tau outside mode 'penalty' (never defined) is left."""
        why = []
        if self.n_hyper and self.prior is not None and self.prior.mode != "penalty":
            why.append("fitted prior hyperparameters (pooling fixed_tau) outside mode 'penalty'")
        return why

    @property
    def conditions(self) -> tuple:
        """The experimental conditions of the input set (issue #82); one implicit condition for an input set that
        declares none."""
        from phoskintime.networkmodel.data.conditions import conditions_of

        return tuple(getattr(self.net, "conditions", None) or conditions_of(None))

    def numpy_objective(self, *, prior_off: bool = False):
        """The objective on the SBML model, built once each.

        One condition -- every input set without a conditions table -- gives
        ``phoskintime.networkmodel.fit.objective_np.Objective``, unchanged. Several conditions give
        ``phoskintime.networkmodel.data.conditions.MultiConditionObjective``: the same objective per condition, on that
        condition's own time axis, drive, initial state and declared perturbations, summed, with the prior added
        once (issue #82; the kinetic parameters are shared, so θ is the same either way).

        Args:
            prior_off (bool): The data-only objective.

        Returns:
            The objective (``Objective`` or ``MultiConditionObjective``).
        """
        from phoskintime.networkmodel.fit.objective_np import Objective

        key = ("numpy", bool(prior_off))
        if key not in self._objectives:
            conditions = self.conditions
            if len(conditions) > 1:
                from phoskintime.networkmodel.data.conditions import MultiConditionObjective

                self._objectives[key] = MultiConditionObjective(self, conditions, prior_off=prior_off)
            else:
                self._objectives[key] = Objective(self, prior_off=prior_off)
        return self._objectives[key]

    def value(self, theta, *, prior_off: bool = False) -> float:
        """The objective at raw ``theta`` on the run's SBML model (``phoskintime.networkmodel.fit.objective_np``).

        Args:
            theta (array-like): Raw θ.
            prior_off (bool): The data-only objective.

        Returns:
            float: The value.
        """
        return self.numpy_objective(prior_off=prior_off).value(theta)

    def terms(self, theta) -> dict:
        """Objective total, data term and prior term at raw ``theta`` (the prior-on objective's breakdown).

        Args:
            theta (array-like): Raw θ.

        Returns:
            dict: objective, data_term, prior_term and breakdown (floats); with several conditions also
            ``per_condition`` ({condition: its breakdown}), and the breakdown holds the terms summed over the
            conditions only (issue #82).
        """
        r = self.numpy_objective().terms(theta)
        per = r.pop("per_condition", None)
        # several conditions: the breakdown also carries each condition's own (a dict), kept in per_condition
        r["breakdown"] = {k: float(v) for k, v in r["breakdown"].items() if not isinstance(v, dict)}
        out = {k: (float(v) if k != "breakdown" else v) for k, v in r.items()}
        if per is not None:
            out["per_condition"] = {str(c): {k: float(v) for k, v in br.items()} for c, br in per.items()}
        return out

    # ---- likelihood pieces (LK-2, PEtab) ------------------------------------------------------------------------
    def layer_noise(self):
        """{modality: fit.noise.LayerNoise} under observation model "likelihood" (the layers' own noise models, else
        the run's noise_distribution / noise_transformation); None under the other models."""
        from phoskintime.networkmodel.fit.noise import layer_noise

        if self.observation_model != "likelihood":
            return None
        return layer_noise(getattr(self.idx, "observables", None), self.settings.get("options") or {})

    def likelihood_rows(self) -> dict:
        """The rows of the likelihood per modality (``backend.likelihood_rows``)."""
        from phoskintime.networkmodel.model.backend import likelihood_rows

        return likelihood_rows(self.loss_data, self.data_mode, {k: self.lambdas[k] for k in ("protein", "rna",
                                                                                              "phospho")},
                               noise=self.layer_noise())

    def finalize(self, prior) -> "Problem":
        """Fix the prior and with it the θ layout: fitted prior hyperparameters (pooling fixed_tau, exp(mu)) and then
        the estimated σ_m of the observation model (``phoskintime.networkmodel.fit.noise``: log_fc_gaussian with noise_sigma
        "estimated"; start δ_m, bounds δ_m e^(∓5 sd), names ``sigma[<modality>]``) are appended to θ in the
        parameterisation's raw coordinate, with their bounds and names.

        Args:
            prior: The ``phoskintime.networkmodel.fit.priors.Prior`` (None: no prior).

        Returns:
            Problem: ``self``.
        """
        from phoskintime.networkmodel.model import parameterisation as P
        from phoskintime.networkmodel.fit.noise import NoiseModel

        if self.finalized:
            raise ModelSpecError("Problem.finalize ran twice")
        self.prior = prior
        self.finalized = True
        n_hyper = int(getattr(prior, "n_hyper", 0) or 0)
        if n_hyper:
            hl, hu = prior.hyper_bounds()
            at = slice(len(self.lower), None)  # the θ positions of the tail (the mode's coordinate)
            self.theta_start = np.concatenate([np.asarray(self.theta_start, float),
                                               P.to_raw_np(prior.hyper_init(), index=at)])
            self.lower = np.concatenate([np.asarray(self.lower, float), P.to_raw_np(hl, index=at)])
            self.upper = np.concatenate([np.asarray(self.upper, float), P.to_raw_np(hu, index=at)])
            self.fixed_mask = np.concatenate([np.asarray(self.fixed_mask, bool), np.zeros(n_hyper, bool)])
            self.parameter_names = list(self.parameter_names) + [h["parameter"] for h in prior.hyper_rows]
        opts = self.settings.get("options") or {}
        from phoskintime.networkmodel.fit.noise import is_likelihood

        self.noise = NoiseModel.from_options(opts, self.likelihood_rows() if is_likelihood(self.observation_model)
                                             else (), offset=len(self.lower),
                                             observables=getattr(self.idx, "observables", None))
        if self.noise.n:
            lo, hi = self.noise.bounds_physical()
            at = slice(len(self.lower), None)
            self.theta_start = np.concatenate([np.asarray(self.theta_start, float),
                                               P.to_raw_np(np.asarray(self.noise.start_physical()), index=at)])
            self.lower = np.concatenate([np.asarray(self.lower, float), P.to_raw_np(np.asarray(lo), index=at)])
            self.upper = np.concatenate([np.asarray(self.upper, float), P.to_raw_np(np.asarray(hi), index=at)])
            self.fixed_mask = np.concatenate([np.asarray(self.fixed_mask, bool), np.zeros(self.noise.n, bool)])
            self.parameter_names = list(self.parameter_names) + self.noise.names
        return self


def _bound_overrides(net, settings, slices, theta0, xl, xu, group_bounds, t_prot, t_rna, t_pho, log):
    """Apply the mechanism file's ``[[bounds]]`` and the run's ``bounds_table`` (model.bound_select) to the raw
    bounds: (theta0, xl, xu, record or None, rows). A start value outside a narrowed box is moved to its nearer edge;
    a fixed parameter starts at its value (``build_problem`` masks it)."""
    from phoskintime.networkmodel.model import bound_rules as br
    from phoskintime.networkmodel.model import bound_select as bs
    from phoskintime.networkmodel.model.parameter_table import table_of
    from phoskintime.networkmodel.model.params import _to_phys, _to_raw

    sys_obj, idx = net.sys, net.idx
    entries = list(getattr(getattr(sys_obj, "mechanism", None), "bound_entries", ()) or ())
    path = str((settings.get("options") or {}).get("bounds_table") or "")
    table = None
    if path:
        rows, table = bs.read_table(path)
        entries += list(rows)
    st = getattr(sys_obj, "smoothing_targets", None)
    W = net.W_global if st is None else (abs(st["W0"]) + abs(st["W1"]))
    params = bs.describe(table_of(sys_obj), slices, idx, W)
    q = br.quantities(idx, tf_mat=net.tf_mat, kin_in=net.kin_in, df_prot=net.df_prot, df_rna=net.df_rna,
                      time_points={"protein": t_prot, "rna": t_rna, "phospho": t_pho})
    res = bs.resolve(entries, params, group_bounds=group_bounds, quantities=q, table=table)
    theta0, xl, xu = (np.array(a, dtype=float, copy=True) for a in (theta0, xl, xu))
    moved = []
    for r in res.rows:
        j = r["index"]
        if r["fixed"] is not None:
            theta0[j] = _to_raw(np.array([r["fixed"]]), [j])[0]
        elif r["level"] != "rule":
            xl[j], xu[j] = _to_raw(np.array([r["lower"], r["upper"]]), [j, j])
            if not xl[j] <= theta0[j] <= xu[j]:
                start = float(_to_phys(np.array([theta0[j]]), [j])[0])
                theta0[j] = min(max(theta0[j], xl[j]), xu[j])
                moved.append(f"{r['parameter']} ({start:g} -> {float(_to_phys(np.array([theta0[j]]), [j])[0]):g})")
    if log is not None:
        for e in res.entries:
            log.info(f"[Bounds] {e['entry']} ({e['level']}): {len(e['parameters'])} parameter(s); {e['reason']}")
        if moved:
            log.info(f"[Bounds] start values moved into their narrowed bounds: {', '.join(moved)}")
    if not entries:
        return theta0, xl, xu, None, res.rows
    record = {"entries": res.entries, "table": table,
              "parameters": [{k: v for k, v in r.items() if k != "index"} for r in res.rows if r["level"] != "rule"],
              "start_moved": moved}
    return theta0, xl, xu, record, res.rows


def refuse_unreferenced_state_rows_per_condition(net, *, floor: float, mechanism: str) -> None:
    """The V55 check of a multi-condition problem (KNOWN_ISSUES V59): every condition's State rows against that
    condition's own data initial state, on the condition's own time axis (as ``data.conditions.MultiConditionObjective``
    solves it).

    The pooled check would read every condition's rows against the shared System's initial state (the first
    condition's), so a condition whose own initial state gives a measured pattern no mass would pass.

    Args:
        net (SimpleNamespace): ``build_run_system``'s result (``conditions``, the observation tables, ``sys``).
        floor (float): The run's fc_floor.
        mechanism (str): The mechanism file, named in the fix.

    Raises:
        StateReferenceError: The first condition with such a row; the message starts with the condition's id.
    """
    from phoskintime.networkmodel.data.baselines import baseline_index
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from phoskintime.networkmodel.data.conditions import axis, split
    from phoskintime.networkmodel.fit.objective_np import refuse_unreferenced_state_rows
    from phoskintime.networkmodel.model.observables import StateReferenceError

    base = getattr(net.sys, "baseline_times", None) or {}
    for cond in net.conditions:
        frames = [split(df, cond.id) for df in (net.df_prot, net.df_rna, net.df_pho)]
        if "state" not in frames[2].columns or not frames[2]["state"].fillna("").astype(str).str.strip().ne("").any():
            continue
        grid = axis(frames, extra=[t for v in base.values() for t in np.atleast_1d(v)])
        ld = prepare_fast_loss_data(net.idx, *frames, grid)
        if ld.get("pattern_pho") is None:
            continue
        sys_c = net.sys.private()  # the condition's own initial state (data.conditions.condition_system)
        sys_c._ic_data, sys_c.custom_y0 = None, None
        if getattr(net.sys, "_ic_data", None) is not None:
            sys_c.attach_initial_condition_data(df_prot=frames[0], df_rna=frames[1], df_pho=frames[2])
            sys_c.set_initial_conditions()
        try:
            refuse_unreferenced_state_rows(ld, net.idx, sys_c.data_y0(),
                                           base_index=int(baseline_index(grid, "phospho", net.sys.baseline_times)),
                                           time=float(grid[0]), floor=floor, mechanism=mechanism)
        except StateReferenceError as err:
            raise StateReferenceError(f"Experimental condition {cond.id!r} (its own rows and its own initial state; "
                                      f"KNOWN_ISSUES V59): {err}") from None


def build_problem(net, settings: dict, *, lambdas: dict, optimizer: str, max_iter: int, tol: float = 1e-6,
                  seed: int = 0, log=None) -> Problem:
    """Build the problem of a run from its network (``build_run_system``) and settings: loss data and baselines, the
    design bounds, the zero-influence mask, the start θ and the parameter names. The same code runs for the fit (live
    settings) and every rebuild (recorded settings). ``Problem.finalize(prior)`` completes it.

    Args:
        net (SimpleNamespace): ``PosteriorObjective.build_run_system``'s result.
        settings (dict): The run's settings (``live_settings`` or the recorded effective settings).
        lambdas (dict): The weights "protein", "rna", "phospho", "prior".
        optimizer (str): Label of the fit (recorded in model_spec; the fit is sbmlsim's least squares).
        max_iter (int): Recorded in model_spec (0: sbmlsim's own iteration limit applies).
        tol (float): Optimizer tolerance.
        seed (int): Base seed.
        log (logging.Logger | None): Logger for the data-mode detection.

    Returns:
        Problem: The problem without prior (call ``finalize``).
    """
    from phoskintime.networkmodel.model.backend import detect_data_mode
    from phoskintime.networkmodel.data.baselines import baseline_index
    from phoskintime.networkmodel.data.cache import prepare_fast_loss_data
    from phoskintime.networkmodel.model.params import init_raw_params
    from phoskintime.networkmodel.model.parameter_table import table_of
    from phoskintime.networkmodel.utils import apply_zero_influence_mask, mechanism_bounds, zero_influence_parameters

    idx, sys_obj = net.idx, net.sys
    tp = settings["time_points"]
    t_prot, t_rna, t_pho = (np.asarray(tp[k], dtype=float) for k in ("protein", "rna", "phospho"))
    solver_times = np.unique(np.concatenate([t_prot, t_rna, t_pho]))
    loss_data = prepare_fast_loss_data(idx, net.df_prot, net.df_rna, net.df_pho, solver_times)
    require_data(loss_data)
    loss_data["prot_base_idx"] = baseline_index(solver_times, "protein", sys_obj.baseline_times)
    loss_data["rna_base_idx"] = baseline_index(solver_times, "rna", sys_obj.baseline_times)
    loss_data["pho_base_idx"] = baseline_index(solver_times, "phospho", sys_obj.baseline_times)
    if loss_data.get("pattern_pho") is not None and str(getattr(sys_obj, "ic_policy", "data")) != "steady_state_all":
        # KNOWN_ISSUES V55 (owner decision): a State row whose reference has no mass under the data initial state is
        # refused, with the fix; under steady_state_all the start is the rest point of θ, not the data initial state
        from phoskintime.networkmodel.data.baselines import fc_floor_of
        from phoskintime.networkmodel.fit.objective_np import refuse_unreferenced_state_rows

        mech_path = str(getattr(getattr(sys_obj, "mechanism", None), "path", "") or "the mechanism file")
        if len(tuple(getattr(net, "conditions", ()) or ())) > 1:
            # KNOWN_ISSUES V59: with several conditions every condition on its own rows and its own initial state
            refuse_unreferenced_state_rows_per_condition(net, floor=fc_floor_of(loss_data),
                                                         mechanism=mech_path)
        else:
            refuse_unreferenced_state_rows(loss_data, idx, sys_obj.data_y0(),
                                           base_index=int(loss_data["pho_base_idx"]), time=float(solver_times[0]),
                                           floor=fc_floor_of(loss_data), mechanism=mech_path)
    scaling = str(settings.get("observable_scaling", "fold_change"))
    if scaling != "fold_change":  # runs made with T1.3 before its removal
        raise ValueError(f"this run used observable_scaling = {scaling!r}, which was removed in v0.7.0 (owner decision "
                         "2026-12-02); it cannot be rebuilt by this version.")

    custom_bounds, bound_record = mechanism_bounds(sys_obj.mechanism, idx, net.df_prot, net.df_rna, net.tf_mat,
                                                   net.kin_in, time_points={"protein": t_prot, "rna": t_rna,
                                                                            "phospho": t_pho}, log=log)
    theta0, slices, xl, xu = init_raw_params(net.defaults, custom_bounds=custom_bounds, table=table_of(sys_obj))
    # N24 (P3 decision 4): parameters without data influence are fixed at their start value.
    st = getattr(sys_obj, "smoothing_targets", None)  # fitted λ: an edge counts if it has weight at λ = 0 or λ = 1
    zi = zero_influence_parameters(idx, net.W_global if st is None else (abs(st["W0"]) + abs(st["W1"])),
                                   net.tf_mat if st is None else (abs(st["TF0"]) + abs(st["TF1"])),
                                   edge_kinases=set(net.df_kin["kinase"]))
    if net.tf_info["driven"]:
        zi["data_driven"] = sorted(net.tf_info["driven"])
    # [[bounds]] of the mechanism file and the bounds_table (model.bound_select): per-parameter bounds and fixes
    theta0, xl, xu, overrides, bound_rows = _bound_overrides(net, settings, slices, theta0, xl, xu, custom_bounds,
                                                             t_prot, t_rna, t_pho, log)
    if overrides is not None:
        bound_record = {**bound_record, "overrides": overrides}
    design_lower, design_upper = np.array(xl, dtype=float, copy=True), np.array(xu, dtype=float, copy=True)
    xl, xu, mask, zi_names = apply_zero_influence_mask(zi, idx, slices, theta0, xl, xu)
    fixed_by_bounds = [r["parameter"] for r in bound_rows if r["fixed"] is not None]
    for r in bound_rows:
        if r["fixed"] is not None:
            j = r["index"]
            mask[j] = True
            xl[j] = xu[j] = theta0[j]
    zi["fixed_by_bounds"] = fixed_by_bounds
    # a group the mechanism file's formulas do not read (model.mechanism.unused_groups) has no effect: fixed too
    from phoskintime.networkmodel.model.mechanism import unused_groups

    unused = [g for g in (unused_groups(sys_obj.mechanism) if getattr(sys_obj, "mechanism", None) is not None else [])
              if g in slices]
    for g in unused:
        sl = slices[g]
        mask[sl] = True
        xl[sl] = np.asarray(theta0, dtype=float)[sl]
        xu[sl] = np.asarray(theta0, dtype=float)[sl]
        zi_names = list(zi_names) + [n for n in parameter_names({g: sl}, idx, table_of(sys_obj))]
        if log is not None:
            log.info(f"[Fit] {g} is read by no formula of the mechanism file: fixed at its start value")
    zi["unused_by_mechanism"] = unused
    # a group computed at t0 (initial = "..." in [[parameters]]; T3's A): the SBML initial assignment's, not estimated
    derived = [g for g in (getattr(getattr(sys_obj, "mechanism", None), "derived", None) or {}) if g in slices]
    for g in derived:
        sl = slices[g]
        mask[sl] = True
        xl[sl] = np.asarray(theta0, dtype=float)[sl]
        xu[sl] = np.asarray(theta0, dtype=float)[sl]
        zi_names = list(zi_names) + [n for n in parameter_names({g: sl}, idx, table_of(sys_obj))]
        if log is not None:
            log.info(f"[Fit] {g} is computed at t0 by the mechanism file (initial = ...): not estimated")
    zi["derived_by_mechanism"] = derived
    # a file's own group with estimate = false (model.mechanism declared): held at its value (T1's KinOpt β)
    declared = getattr(getattr(sys_obj, "mechanism", None), "declared", None) or {}
    held = [g for g, d in declared.items() if not d.get("estimate", True)]  # model constants, not in θ
    for g in held:
        if log is not None:
            log.info(f"[Fit] {g}: estimate = false in the mechanism file; a model constant, not estimated"
                     + ({"kinopt_beta": " (KinOpt's β)", "tfopt_beta": " (TFOpt's β)"}.get(
                         str(declared[g].get("source")), "")))
    zi["held_by_mechanism"] = held
    zi["names"] = list(zi_names)
    # owner decision 2026-12-22: the shipped start values are constants while the bounds follow the time grid, so a
    # start can lie outside its box; it is moved to the nearer edge, as _bound_overrides moves one into a narrowed box.
    # The multistart (LHS) never starts from theta_start; least_squares from it and a PEtab nominal value need it inside.
    # A fixed parameter (xl == xu == its start) keeps its value.
    from phoskintime.networkmodel.model.params import _to_phys

    theta0 = np.array(theta0, dtype=float, copy=True)
    names_all = parameter_names(slices, idx, table_of(sys_obj))
    clamped = []
    for j in np.flatnonzero(~np.asarray(mask, dtype=bool) & ((theta0 < xl) | (theta0 > xu))):
        old = float(_to_phys(np.array([theta0[j]]), [j])[0])
        theta0[j] = min(max(theta0[j], xl[j]), xu[j])
        clamped.append({"parameter": str(names_all[j]), "old": old,
                        "new": float(_to_phys(np.array([theta0[j]]), [j])[0])})
    if clamped:
        bound_record = {**bound_record, "start_clamped": clamped}
        if log is not None:
            log.warning("[Bounds] %d start value(s) outside their bounds moved to the nearer edge: %s", len(clamped),
                        ", ".join(f"{c['parameter']} ({c['old']:g} -> {c['new']:g})" for c in clamped[:20])
                        + (" ..." if len(clamped) > 20 else ""))
    if "alpha" in slices or "beta" in slices:
        raise ValueError("alpha/beta are fixed network weights and must not be optimized")
    mode = detect_data_mode(loss_data=loss_data, logger_obj=log)
    opts = settings.get("options") or {}
    from phoskintime.networkmodel.model import parameterisation as _P  # θ's coordinates (init_raw_params)

    return Problem(net=net, settings=settings, loss_data=loss_data, solver_times=solver_times, data_mode=mode,
                   layout=slices, custom_bounds=custom_bounds, design_lower=design_lower, design_upper=design_upper,
                   lower=np.asarray(xl, dtype=float), upper=np.asarray(xu, dtype=float),
                   fixed_mask=np.asarray(mask, dtype=bool), theta_start=np.asarray(theta0, dtype=float),
                   parameter_names=parameter_names(slices, idx, table_of(sys_obj)), zero_influence=zi,
                   lambdas={k: float(lambdas[k]) for k in ("protein", "rna", "phospho", "prior")},
                   optimizer=str(optimizer), max_iter=int(max_iter), tol=float(tol), seed=int(seed),
                   parameterisation=str(settings.get("parameterisation", "softplus")),
                   observation_model=str(opts.get("observation_model", getattr(sys_obj, "observation_model",
                                                                                 "linear_fc_mse"))),
                   bound_record=bound_record, bound_rows=bound_rows,
                   coordinates=_P.get_coordinates())


# ----------------------------------------------------------------------------------------------------------------------
# the fit's prior (PRIOR-A/B), resolved once and written to priors_resolved.csv
# ----------------------------------------------------------------------------------------------------------------------
def fit_prior(problem: Problem, args, *, output_dir, log) -> Any:
    """Resolve the fit's prior from the priors file (PRIOR-A) against the design bounds, write priors_resolved.csv and
    the metadata "priors" record, and finalise the problem with it.

    The pseudo-observation strength (PRIOR-B, ``strength = "pseudo_observation"``) uses the noise-variance rule of the
    priors file (design_delta or a table).

    Args:
        problem (Problem): The problem from ``build_problem`` (not finalised).
        args (argparse.Namespace): The runner's arguments (prior_file, resolved_config_path, ck_prior_centre).
        output_dir (str | Path): The run folder.
        log (logging.Logger): Logger.

    Returns:
        Prior: The resolved prior (also ``problem.prior``).
    """
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.fit.priors import load_spec, pseudo_observation_weight, resolve
    from phoskintime.networkmodel.fit.priors import resolve_noise_var, resolve_prior_path, with_ck_centre

    loss_data, mode, lambdas = problem.loss_data, problem.data_mode, problem.lambdas
    prior_path = resolve_prior_path(getattr(args, "prior_file", ""), getattr(args, "resolved_config_path", None))
    sp_np = lambda x: P.to_physical_np(x, "logaddexp")  # noqa: E731  raw -> physical (T1.1-aware)
    from phoskintime.networkmodel.fit.priors import with_declared

    spec = with_ck_centre(load_spec(prior_path), str(getattr(args, "ck_prior_centre", "kinopt_beta")))
    from phoskintime.networkmodel.fit.priors import parse_parameter_name

    spec = with_declared(spec, getattr(getattr(problem, "sys", None), "mechanism", None),  # the file's own groups
                         present={parse_parameter_name(str(n))[0] for n in problem.parameter_names})
    from phoskintime.networkmodel.fit.priors import with_edges

    spec = with_edges(spec, getattr(getattr(problem, "sys", None), "mechanism", None))  # λ option 4's groups
    from phoskintime.networkmodel.fit.priors import with_latent

    spec = with_latent(spec, getattr(getattr(problem, "sys", None), "mechanism", None))  # V71: latent TF knots
    # PRIOR-B: one pseudo-observation weighs what one data point weighs (kappa_1 = mean_m noise_var_m / N_m).
    n_obs = {"protein": int(np.sum(loss_data.get("w_prot", []))) if mode.fit_protein else 0,
             "mrna": int(np.sum(loss_data.get("w_rna", []))) if mode.fit_mrna else 0,
             "phospho": int(np.sum(loss_data.get("w_pho", []))) if mode.fit_phospho else 0}
    lam = {"protein": float(lambdas["protein"]), "mrna": float(lambdas["rna"]), "phospho": float(lambdas["phospho"])}
    pow_, calib = None, {}
    if (spec.get("global") or {}).get("strength") == "pseudo_observation":
        # DECISIONS_S2 item 2: noise_var rule (design_delta default | table); kappa_1 includes lambda_m.
        nv = resolve_noise_var(spec)
        nv_values = nv["values"]
        pow_ = pseudo_observation_weight(nv_values, n_obs, lam)
        calib = {"noise_var_rule": nv["rule"], "noise_var": nv_values, "delta": nv["delta"],
                 "n_obs": n_obs, "lambdas": lam, "kappa_1": pow_}
    graphs = scopes = None
    if spec.get("laplacian"):  # λ option 3: the built-in graphs come from the model's network (fit.graph_prior)
        from phoskintime.networkmodel.fit.graph_prior import network_graphs
        from phoskintime.networkmodel.model.parameter_table import table_of

        graphs = network_graphs(problem.sys)
        scopes = {g.id: g.per for g in table_of(problem.sys).groups}
    prior = resolve(spec, problem.parameter_names, sp_np(problem.design_lower), sp_np(problem.design_upper),
                    fixed=problem.fixed_mask, kinopt_beta=_source_beta(problem.net, "site_kinases"),
                    regularization_lambda=float(lambdas["prior"]), pseudo_observation_weight=pow_,
                    spec_path=prior_path, calibration=calib, graphs=graphs, scopes=scopes)
    prior = prior.with_dirichlet(dirichlet_terms(problem))  # λ option 4 (fit.dirichlet)
    _spec = getattr(getattr(problem, "sys", None), "tf_latent_spec", None)
    if _spec:  # V71: the latent TFs' RW2 smoothness terms (model.latent_tf)
        from phoskintime.networkmodel.model.latent_tf import rw2_blocks

        prior = prior.with_rw2(rw2_blocks(_spec, [str(n) for n in problem.parameter_names]))
        for t in prior.rw2:
            log.warning("[Prior] latent TF %s%s: RW2 smoothness prior on its %d ln knot values (strength %g); the "
                        "TF is unobserved (latent), identifiable only through its targets", t["tf"],
                        "" if t["condition"] is None else f" ({t['condition']})", len(t["members"]), t["strength"])
    for t in prior.dirichlet:
        log.warning("[Prior] Dirichlet term on the weights of %s (%d rows; κ = %s fitted): λ option 4",
                    t["edge_set"], len(t["rows"]), t["kappa"])
    for t in prior.laplacian:
        log.warning("[Prior] graph-Laplacian term on %s (graph %s, lam %g, %d edges): a modelling assumption that "
                    "neighbours are alike (%s)", t["group"], t["graph"], t["lam"], len(t["edges"]), t["source"])
    problem.finalize(prior)
    problem.prior_file = prior_path
    problem.prior_record = {"n_obs": n_obs, "pseudo_observation_weight": pow_,
                            "ck_prior_centre": str(getattr(args, "ck_prior_centre", "kinopt_beta"))}
    write_resolved_prior(problem, output_dir)
    log.info("[Prior] %s: mode %s, strength %g, aggregation %s, %d parameters + %d hyperparameters "
             "(priors_resolved.csv); design-middle c_k centres: %s", prior_path, prior.mode, prior.strength,
             prior.aggregation, prior.n, prior.n_hyper, ", ".join(prior.fallback_entities()) or "none")
    return prior


def dirichlet_terms(problem) -> list:
    """The Dirichlet terms of λ option 4 (``fit.dirichlet.blocks``) of the problem's System: [] without one."""
    sys_obj = getattr(problem, "sys", None)
    prepared = getattr(sys_obj, "dirichlet", None) or {}
    if not prepared:
        return []
    from phoskintime.networkmodel.fit.dirichlet import blocks
    from phoskintime.networkmodel.model import edges as E
    from phoskintime.networkmodel.model.parameter_table import table_of

    table, mech = table_of(sys_obj), sys_obj.mechanism
    names = {}
    for eid in prepared:
        s = E.get(mech, eid)
        names[eid] = (table.names_of(table.group(s.weight_group), sys_obj.idx), s.kappa_group)
    return blocks(prepared, names)


def _source_beta(net, edge_set: str) -> dict:
    """The source-level β of a built-in edge set from the run's weight adapter (data.weight_adapter); a network of an
    older caller without one: its kin_beta_map."""
    weights = getattr(net, "weights", None)
    if weights is not None and edge_set in weights:
        return weights.source_beta(edge_set)
    return dict(getattr(net, "kin_beta_map", None) or {})


def write_resolved_prior(problem: Problem, output_dir, *, with_centre: bool = True) -> str:
    """Write ``priors_resolved.csv`` and the metadata "priors" record of the problem's current prior.

    Args:
        problem (Problem): The finalised problem.
        output_dir (str | Path): The run folder.
        with_centre (bool): Record ``ck_prior_centre`` (the first write).

    Returns:
        str: The sha256 of priors_resolved.csv.
    """
    from phoskintime.common.results import update_metadata

    sha = problem.prior.to_csv(os.path.join(output_dir, "priors_resolved.csv"))
    rec = dict(getattr(problem, "prior_record", {}) or {})
    if not with_centre:
        rec.pop("ck_prior_centre", None)
    update_metadata(output_dir, {"priors": {**problem.prior.metadata(sha), **rec}})
    return sha


# ----------------------------------------------------------------------------------------------------------------------
# the model specification
# ----------------------------------------------------------------------------------------------------------------------
def write_model_spec(problem: Problem, run_dir, *, inputs: dict, switches: dict, settings: dict,
                     preprocessed_kinase_net=None, prior_file=None, cores: int = 1,
                     objective_at_start: float | None = None) -> Path:
    """Write ``<run>/model_spec/`` before the fit (see the module docstring). Written once.

    Args:
        problem (Problem): The finalised problem of the fit.
        run_dir (str | Path): The run folder.
        inputs (dict): Input key -> path (``INPUT_KEYS``; empty values are left out).
        switches (dict): normalize_fc_steady, use_initial_condition_from_data.
        settings (dict): The run's recorded effective settings (metadata.json; what a rebuild uses).
        preprocessed_kinase_net (str | Path | None): The pruned kinase network the fit used.
        prior_file (str | Path | None): The priors file.
        cores (int): The run's cores (informational).
        objective_at_start (float | None): The objective at θ_start; a rebuild before the fit (multistart workers)
            checks it.

    Returns:
        Path: The model_spec folder.

    Raises:
        ModelSpecError: If the folder holds another run's specification.
    """
    run_dir = Path(run_dir)
    d = spec_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    rec_inputs = {k: _file_record(v, run_dir) for k, v in inputs.items() if k in INPUT_KEYS and v}
    pr = Path(run_dir) / "priors_resolved.csv"
    eff = {k: v for k, v in settings.items() if k != "output_dir"}  # the run folder is wherever spec.json is
    spec = {
        "format": SPEC_FORMAT,
        "inputs": rec_inputs,
        "preprocessed_kinase_net": _file_record(preprocessed_kinase_net, run_dir) if preprocessed_kinase_net else None,
        "switches": {k: bool(v) for k, v in switches.items()},
        "settings": eff,
        "parameterisation": problem.parameterisation,
        "model_code": eff.get("model_code"),
        "observation_model": problem.observation_model,
        "noise": noise_record(problem),
        # the bound rules of the mechanism file, their values and the check against v0.7.1 (mechanism v2, step 3)
        "bounds": problem.bound_record,
        "optimizer": problem.optimizer,
        "optimizer_criteria": eff.get("optimizer_criteria"),
        "lambdas": dict(problem.lambdas),
        "tol": problem.tol,
        "max_iter": problem.max_iter,
        "seed": problem.seed,
        "cores": int(cores),
        "prior": {"file": _file_record(prior_file, run_dir) if prior_file else None,
                  "resolved": _file_record(pr, run_dir) if pr.is_file() else None,
                  "n_hyper": problem.n_hyper},
        "parameter_names": list(problem.parameter_names),
        "parameter_table": PARAMETER_TABLE_FILE,
        "n_model": problem.n_model,
        "data_mode": str(getattr(problem.data_mode, "data_mode", "")),
        "arrays": dict(ARRAY_FILES),
        "objective_at_theta_start": None if objective_at_start is None else float(objective_at_start),
        "rebuild_tolerance": "relative 1e-8 of max(1, |f|) (phoskintime.networkmodel.utils.REBUILD_TOLERANCE_REL)",
    }
    if _coordinates_record() is not None:  # per-parameter coordinates (model.parameterisation.Coordinates); only
        spec["coordinates"] = _coordinates_record()  # when a group has one, so a resumed older run writes its bytes
    write_once(d / ARRAY_FILES["lower"], _npy_bytes(np.asarray(problem.lower, dtype=np.float64)))
    write_once(d / ARRAY_FILES["upper"], _npy_bytes(np.asarray(problem.upper, dtype=np.float64)))
    write_once(d / ARRAY_FILES["fixed_mask"], _npy_bytes(np.asarray(problem.fixed_mask, dtype=bool)))
    write_once(d / ARRAY_FILES["theta_start"], _npy_bytes(np.asarray(problem.theta_start, dtype=np.float64)))
    write_once(d / PARAMETER_TABLE_FILE, parameter_rows(problem).to_csv(sep="\t", index=False).encode("utf-8"))
    write_once(d / SPEC_FILE, _json_bytes(spec))
    return d


class NoDataError(ValueError):
    """The estimation problem has no observations: the fit and what follows it (profiles, posterior, empirical Bayes,
    identifiability labels, goodness of fit) need data (owner decision 4). A model without data is built and simulated
    with ``phoskintime.networkmodel.model.unfitted``."""


#: what needs data, named in the error
NEEDS_DATA = ("the fit", "profiles", "the posterior", "empirical Bayes", "identifiability labels", "goodness of fit")


def require_data(loss_data: dict) -> None:
    """Refuse a problem without observations (``NoDataError``), naming what is missing."""
    n = {m: int(loss_data.get(k, 0) or 0) for m, k in (("protein", "n_p"), ("rna", "n_r"), ("phospho", "n_ph"))}
    if sum(n.values()) == 0:
        raise NoDataError(f"no observations in the model (protein, RNA and phospho rows: {n}); "
                          f"{', '.join(NEEDS_DATA)} need data. Without data, build and simulate the model with "
                          "phoskintime.networkmodel.model.unfitted (phoskintime build).")


def value_provenance(problem: Problem) -> list[dict]:
    """Where each model parameter's value comes from (owner decision Q7; ``model.provenance``): one row per parameter
    (``model.provenance.COLUMNS``), θ's model parameters in θ order, then the mechanism file's held groups
    (estimate = false; not in θ) in table order.

    Estimated: ``fitted``. Not estimated: a ``[[bounds]]`` fix or the bounds table is ``estimate`` with its reason; a
    group computed at t0 is ``derived`` with its rule; a parameter held at its start value (no influence on the data,
    read by no formula) is ``placeholder`` with why. A held group of the mechanism file: KinOpt's β ``from_tool``
    (the workbook's sha256), else its ``value_source``.
    """
    from phoskintime.networkmodel.model import provenance as V
    from phoskintime.networkmodel.model.parameter_table import table_of

    sys_obj = getattr(problem.net, "sys", None)
    mech = getattr(sys_obj, "mechanism", None)
    table = table_of(sys_obj, aux=problem.layout)
    zi = problem.zero_influence or {}
    reasons = {r["parameter"]: r.get("reason") for r in (problem.bound_rows or []) if r.get("fixed") is not None}
    derived = dict(getattr(mech, "derived", None) or {})
    unused = set(zi.get("unused_by_mechanism") or ())
    fixed = np.asarray(problem.fixed_mask, dtype=bool)
    rows = []
    for k, name in enumerate(problem.parameter_names[:int(problem.n_model)]):
        group = table.entity(name)["group"]
        if not fixed[k]:
            e = {"provenance": "fitted"}
        elif name in reasons:
            e = {"provenance": "estimate", "reason": reasons[name], "note": "fixed by [[bounds]] or the bounds table"}
        elif group in derived:
            e = {"provenance": "derived", "rule": f"initial = {derived[group]}"}
        else:
            why = "read by no formula of the mechanism file" if group in unused else "no influence on the data"
            e = {"provenance": "placeholder", "note": f"held at its start value: {why}"}
        rows.append(V.row(name, group, e))
    declared = dict(getattr(mech, "declared", None) or {})
    tools = dict(getattr(sys_obj, "value_tools", None) or {})
    removed = dict(getattr(sys_obj, "removed_groups", None) or {})
    for gid in (getattr(sys_obj, "held_groups", None) or {}):
        d = declared.get(gid) or {}
        if gid in removed:  # V73 (2): no structural effect in this network, a constant at its start value
            rows.append(V.row(gid, gid, {"provenance": "placeholder",
                                         "note": f"no structural effect ({removed[gid]}): a constant at its start "
                                                 "value, not estimated"}))
            continue
        if d.get("source"):
            if d["source"] not in tools:
                raise ModelSpecError(f"{gid}: value = {d['source']!r} without the tool's workbook recorded")
            e = V.entry({"label": "from_tool", **tools[d["source"]]}, gid, given=False)
        else:
            e = d.get("value_source") or V.entry(None, gid)
        g = table.group(gid)
        rows.extend(V.row(n, gid, e) for n in table.names_of(g, sys_obj.idx))
    return rows


def parameter_rows(problem: Problem):
    """The parameter table of the problem, one row per model parameter in θ order (``model.parameter_table``).

    Columns: ``parameter`` (the name of ``parameter_names``), ``group``, ``per`` (protein, kinase, site, global),
    ``protein``, ``psite``, ``kinase``, ``sbml_id``, ``unit``, ``tags`` (``;``-joined), ``lower`` / ``upper`` (the
    physical box), ``start`` (physical θ_start), ``estimate`` (0 for a parameter fixed by the zero-influence mask),
    ``provenance`` (``value_provenance``).

    Returns:
        pandas.DataFrame: The table (the noise sd tail of θ is not a model parameter and is left out).
    """
    import pandas as pd

    from phoskintime.networkmodel.model import parameterisation as coordinate
    from phoskintime.networkmodel.model.parameter_table import table_of

    sys_obj = getattr(problem.net, "sys", None)
    idx = sys_obj.idx
    table = table_of(sys_obj, aux=problem.layout)
    ids = table.sbml_ids(idx)
    n = int(problem.n_model)
    lo = coordinate.to_physical_np(np.asarray(problem.lower[:n], dtype=np.float64))
    hi = coordinate.to_physical_np(np.asarray(problem.upper[:n], dtype=np.float64))
    start = coordinate.to_physical_np(np.asarray(problem.theta_start[:n], dtype=np.float64))
    fixed = np.asarray(problem.fixed_mask[:n], dtype=bool)
    label = {r["parameter"]: r["provenance"] for r in value_provenance(problem)}
    rows = []
    for k, name in enumerate(problem.parameter_names[:n]):
        e = table.entity(name)
        g = table.group(e["group"])
        rows.append({"parameter": name, "group": g.id, "per": g.per, "protein": e["protein"], "psite": e["psite"],
                     "kinase": e["kinase"], "sbml_id": ids[name], "unit": g.unit, "tags": ";".join(g.tags),
                     "lower": float(lo[k]), "upper": float(hi[k]), "start": float(start[k]),
                     "estimate": int(not fixed[k]), "provenance": label[name]})
    return pd.DataFrame(rows)


def noise_record(problem: Problem) -> dict:
    """The noise treatment of the problem's observation model (``phoskintime.networkmodel.fit.noise``), as recorded in spec.json.

    Args:
        problem (Problem): The finalised problem.

    Returns:
        dict: observation_model, treatment and, for estimated σ_m, their names, θ indices, prior and bounds.
    """
    return problem.noise.record()


def write_fit(problem: Problem, run_dir, theta_hat, *, solutions=None) -> dict:
    """Write θ̂, ``fit.json`` (objective, data term and prior term at θ̂) and the kept multistart solutions, once.

    Args:
        problem (Problem): The fitted problem (its prior-on objective evaluates the terms).
        run_dir (str | Path): The run folder.
        theta_hat (array-like): The fitted raw θ.
        solutions (array-like | None): The best kept multistart solutions (profile reference starts).

    Returns:
        dict: The content of fit.json.
    """
    d = spec_dir(run_dir)
    theta_hat = np.asarray(theta_hat, dtype=np.float64)
    rec = problem.terms(theta_hat)
    rec["note"] = ("objective = data_term + prior_term at theta_hat (prior-on objective); a rebuild must reproduce "
                   "objective (prior on) or data_term (prior off) within 1e-8 relative of max(1, |f|)")
    write_once(d / THETA_HAT_FILE, _npy_bytes(theta_hat))
    if solutions is not None and len(solutions):
        write_once(d / SOLUTIONS_FILE, _npy_bytes(np.asarray(solutions, dtype=np.float64)))
    write_once(d / FIT_FILE, _json_bytes(rec))
    problem.theta_hat = theta_hat
    problem.fit = json.loads(_json_bytes(rec))
    return problem.fit


# ----------------------------------------------------------------------------------------------------------------------
# rebuild
# ----------------------------------------------------------------------------------------------------------------------
def check_rebuild(value: float, recorded: float, *, what: str) -> None:
    """P2: the rebuilt objective must equal the fit's within ``utils.REBUILD_TOLERANCE_REL`` (1e-8) of max(1, |f|).

    Args:
        value (float): The rebuilt value.
        recorded (float): The fit's recorded value.
        what (str): What was compared (for the message).

    Raises:
        ModelSpecError: On a mismatch or a non-finite value.
    """
    from phoskintime.networkmodel.utils import REBUILD_TOLERANCE_REL, REBUILD_TOLERANCE_TEXT

    value, recorded = float(value), float(recorded)
    if not (np.isfinite(value) and np.isfinite(recorded)
            and abs(value - recorded) <= REBUILD_TOLERANCE_REL * max(1.0, abs(recorded))):
        raise ModelSpecError(f"Rebuild check failed: {what} is {value!r} after the rebuild but {recorded!r} in the "
                             f"fit (tolerance {REBUILD_TOLERANCE_TEXT}); the rebuilt problem is not the fitted one.")


def _coordinates_record():
    from phoskintime.networkmodel.model import parameterisation as P

    c = P.get_coordinates()
    return None if c is None else c.record()


def _arrays_by_name(arrays: dict, recorded, rebuilt) -> dict:
    """The recorded θ arrays (bounds, mask, starts, θ̂, multistart solutions) in the rebuilt order, by parameter name
    (named parameters: ``model.theta_v07.remap``), when the rebuilt model has the same parameters in another order.

    Raises:
        ModelSpecError: The rebuilt model has other parameters than the recorded ones (named in the message).
    """
    from phoskintime.networkmodel.model.theta_v07 import remap

    recorded, rebuilt = [str(n) for n in recorded], [str(n) for n in rebuilt]
    if set(recorded) != set(rebuilt):
        gone, new = sorted(set(recorded) - set(rebuilt)), sorted(set(rebuilt) - set(recorded))
        raise ModelSpecError("Rebuilt parameter names differ from the model specification's: "
                             f"{len(gone)} recorded parameter(s) the rebuilt model lacks {gone[:8]}, {len(new)} new "
                             f"{new[:8]}. The run's model is not today's: rebuild it from its own mechanism file.")
    out = dict(arrays)
    for key, value in arrays.items():
        a = None if value is None else np.asarray(value)
        if a is not None and a.ndim in (1, 2) and a.shape[-1] == len(recorded):
            mapped = remap(a.astype(float), recorded, rebuilt).theta
            out[key] = mapped.astype(a.dtype) if a.dtype == bool else mapped
    return out


def load_problem(run_dir, *, prior_off: bool = False, check: bool = True, cores: int = 1, log=None) -> Problem:
    """Rebuild the problem of a run from ``<run>/model_spec/`` (see the module docstring).

    Steps: read spec.json, verify the sha256 of every recorded file, rebuild the network with the recorded settings
    (``build_run_system``), ``build_problem``, ``finalize`` with the run's priors_resolved.csv, compare the parameter
    names and the raw bounds with the recorded ones (exactly), then (``check``) evaluate the objective at θ̂ and compare
    it with fit.json: the prior-on total, or the data term with ``prior_off`` (P2). Before the fit (no fit.json) a
    recorded ``objective_at_theta_start`` is checked at θ_start instead (prior on).

    Args:
        run_dir (str | Path): The run folder.
        prior_off (bool): The check uses the data-only objective (profiles).
        check (bool): Run the P2 check.
        cores (int): Cores for the network build.
        log (logging.Logger | None): Logger.

    Returns:
        Problem: The finalised problem with theta_hat and fit set when the fit has finished.

    Raises:
        ModelSpecError: Old run (posterior_payload only), changed inputs, another layout, or a failed rebuild check.
        FileNotFoundError: No model specification.
    """
    from phoskintime.networkmodel.fit.posterior_objective import build_run_system
    from phoskintime.networkmodel.fit.priors import Prior

    run_dir = Path(run_dir).resolve()
    spec = read_spec(run_dir)
    inputs = verify_files(spec, run_dir)
    settings = dict(spec["settings"])
    args = SimpleNamespace(**{k: str(inputs[k]) if k in inputs else "" for k in INPUT_KEYS},
                           output_dir=str(run_dir), cores=int(cores),
                           normalize_fc_steady=bool(spec["switches"].get("normalize_fc_steady", False)),
                           use_initial_condition_from_data=bool(spec["switches"].get("use_initial_condition_from_data",
                                                                                     False)))
    cfg = {}
    if spec.get("preprocessed_kinase_net"):
        cfg["preprocessed_kinase_net"] = str(resolve_in_run(spec["preprocessed_kinase_net"]["path"], run_dir))
    net = build_run_system(args, cfg, settings, log=log, finished_run=True)
    problem = build_problem(net, settings, lambdas=spec["lambdas"], optimizer=spec["optimizer"],
                            max_iter=spec["max_iter"], tol=spec["tol"], seed=spec["seed"], log=log)
    resolved = (spec.get("prior") or {}).get("resolved")
    prior = Prior.from_csv(resolve_in_run(resolved["path"], run_dir)) if resolved else None
    problem.finalize(prior)
    arrays = read_arrays(run_dir)
    if list(problem.parameter_names) != list(spec["parameter_names"]):
        arrays = _arrays_by_name(arrays, spec["parameter_names"], problem.parameter_names)
    if prior is not None:
        names = [r["parameter"] for r in prior.rows] + [h["parameter"] for h in prior.hyper_rows]
        if names != list(problem.parameter_names)[:len(problem.parameter_names) - problem.noise.n]:
            raise ModelSpecError("priors_resolved.csv parameters do not match the rebuilt parameter layout.")
    for key in ("lower", "upper"):
        if not np.array_equal(np.asarray(getattr(problem, key)), arrays[key]):
            raise ModelSpecError(f"Rebuilt raw {key} bounds differ from the model specification's ({key}.npy).")
    problem.fixed_mask = np.asarray(arrays["fixed_mask"], dtype=bool)
    problem.theta_start = np.asarray(arrays["theta_start"], dtype=np.float64)
    problem.theta_hat = arrays.get("theta_hat")
    problem.fit = read_fit(run_dir)
    problem.run_dir = run_dir
    problem.spec = spec
    problem.multistart_solutions = arrays.get("multistart_solutions")
    if check:
        if problem.fit is not None and problem.theta_hat is not None:
            key = "data_term" if prior_off else "objective"
            check_rebuild(problem.value(problem.theta_hat, prior_off=prior_off), problem.fit[key],
                          what=f"the {'data-only objective' if prior_off else 'objective'} at theta_hat")
        elif spec.get("objective_at_theta_start") is not None:
            check_rebuild(problem.value(problem.theta_start), spec["objective_at_theta_start"],
                          what="the objective at theta_start")
    return problem

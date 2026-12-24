"""Network index, kinase input and the mutable System that holds a networkmodel's topology, parameters and state.

Entry points: `Index` (proteins, sites, kinases and state-vector offsets), `KinaseInput` (kinase drive knots) and
`System`. The state layout follows the mechanism file's ``[forms]`` (`phoskintime.networkmodel.model.forms`). Depends on `phoskintime.networkmodel.model.build_matrix`,
`phoskintime.networkmodel.run.config` and `phoskintime.networkmodel.model.initial_conditions`.
"""


import numpy as np
import pandas as pd

from phoskintime.networkmodel.model.build_matrix import site_key
from phoskintime.networkmodel.run import config as _run_config
from phoskintime.networkmodel.model.initial_conditions import build_y0_from_data, rest_layers
from phoskintime.config.logconf import setup_logger

logger = setup_logger()

COMBINATORIAL_MAX_STATES_PER_PROTEIN = 1 << 16
COMBINATORIAL_MAX_TOTAL_STATE_DIM = 5_000_000


class Index:
    """Map proteins, sites, kinases, and state-vector offsets.

    Proteins are the sorted union of the kinase-network proteins and the TF edges' TFs and targets; each protein's sites
    are sorted by residue number (`phoskintime.networkmodel.model.build_matrix.site_key`). Per protein the state block is mRNA followed by
    total protein and one state per site (MODEL 0/1/4), or by 2^n_sites combinatorial states (MODEL 2).

    Attributes:
        proteins (list): Sorted protein names.
        p2i (dict): Protein -> index.
        kinases (list): Sorted kinase names.
        k2i (dict): Kinase -> index.
        p2k (dict): Kinase -> index (same as ``k2i``).
        proxy_map (dict): Always empty (orphan TFs are handled before the Index is built, N31).
        N (int): Number of proteins.
        sites (list[list[str]]): Sites per protein.
        n_sites (np.ndarray): Number of sites per protein.
        n_states (np.ndarray): Protein states per protein (MODEL 2 only).
        offset_y (np.ndarray): Start of each protein's block in the state vector.
        offset_s (np.ndarray): Start of each protein's sites in the global site order.
        offset_c (int): The first state after the protein blocks: the extra block of the species templates
            (``model.templates``); ``state_dim`` when the model has none.
        extras (tuple): The states of the extra block (``model.templates.Extra``), in state order from ``offset_c``.
        state_dim (int): Length of the state vector (the protein blocks and the extra block).
        total_sites (int): Number of sites.
        kinase_indices_in_P (list): Protein indices of kinases that are also proteins.
    """

    def __init__(self,
                 interactions: pd.DataFrame,
                 tf_interactions: pd.DataFrame = None,
                 kin_beta_map: dict = None,
                 tf_beta_map: dict = None,
                 forms=None,
                 entities=None):
        """Build the index from the kinase-site and TF edges.

        Args:
            interactions (pd.DataFrame): Kinase-site edges (``protein``, ``psite``, ``kinase``).
            forms (model.forms.Forms | None): The forms of the model's mechanism file (``[forms] sets``); None: the
                run's configured mechanism's (``model.forms.run_forms``).
            tf_interactions (pd.DataFrame | None): TF edges (``tf``, ``target``).
            kin_beta_map (dict | None): Accepted for callers; unused.
            tf_beta_map (dict | None): Accepted for callers; unused.
            entities (dict | None): ``{"proteins": [...], "sites": [(protein, psite), ...]}`` added to the edges'
                (run option ``entities_from = "data"``); None: the edges' entities only.

        Raises:
            MemoryError: MODEL 2 with more than ``COMBINATORIAL_MAX_STATES_PER_PROTEIN`` states for a protein, or a
                total state dimension above ``COMBINATORIAL_MAX_TOTAL_STATE_DIM``.
        """
        # --- 1. Basic Protein/Target Discovery ---
        prots = set(interactions["protein"].unique())

        if tf_interactions is not None:
            if "tf" in tf_interactions.columns:
                prots.update(tf_interactions["tf"].unique())
            if "target" in tf_interactions.columns:
                prots.update(tf_interactions["target"].unique())

        extra_sites = {}
        if entities:  # entities_from = "data": the observations' proteins and sites beside the edges'
            prots.update(map(str, entities.get("proteins", ())))
            for p, s in entities.get("sites", ()):
                prots.add(str(p))
                extra_sites.setdefault(str(p), set()).add(str(s))

        # Alphabetical sort ensures consistent indexing across runs
        self.proteins = sorted(list(prots))

        # Initial mapping: Name -> Unique Integer Index
        self.p2i = {p: i for i, p in enumerate(self.proteins)}

        # List of all unique kinases in the signaling layer
        self.kinases = sorted(interactions["kinase"].unique().tolist())
        #: the TFs of the TF edges (proteins of the model): a mechanism file's groups with where = "tf"
        self.tfs = sorted(map(str, tf_interactions["tf"].unique())) \
            if tf_interactions is not None and "tf" in tf_interactions.columns else []
        self.k2i = {k: i for i, k in enumerate(self.kinases)}

        # --- 2. Orphan TFs ---
        # How orphan TFs become regulators is decided before the Index is built (phoskintime.networkmodel.data.tf_orphans, N31); the
        # Index never redirects a name. proxy_map stays empty for older readers.
        self.proxy_map = {}

        # --- 3. Build Site and State Offsets ---
        self.N = len(self.proteins)
        self.sites = []

        for p in self.proteins:
            # Build sites list for each protein (orphans will naturally have empty lists here)
            sub = interactions.loc[interactions["protein"] == p, "psite"]
            s_list = sub.dropna().unique().tolist() if not sub.empty else []
            s_list += sorted(extra_sites.get(p, set()) - set(s_list))
            self.sites.append(sorted(s_list, key=site_key) if s_list else [])

        # State and site counters
        self.n_sites = np.array([len(s) for s in self.sites], dtype=np.int32)
        from phoskintime.networkmodel.model.forms import run_forms

        #: which sets of modified sites a protein can be in: the mechanism file's [forms] (model.forms)
        self.forms = forms if forms is not None else run_forms()
        from phoskintime.networkmodel.model.observables import Observables

        #: what the data layers measure (model.observables; the mechanism file's [[observables]], set by the build)
        self.observables = Observables.default()

        #: per protein its form table (model.form_table), for a generated table (the shipped sets: ``table(i)``)
        self.tables = None
        if self.forms.is_generated:
            self.tables = [self.forms.table(p, s) for p, s in zip(self.proteins, self.sites)]
            self.n_states = np.asarray([t.n_forms for t in self.tables], dtype=np.int64)
        elif self.forms.by_mask:
            n_states_list = []
            for protein, ns_raw in zip(self.proteins, self.n_sites):
                ns = int(ns_raw)
                nstates = 1 << ns
                if nstates > COMBINATORIAL_MAX_STATES_PER_PROTEIN:
                    raise MemoryError(
                        f"Unsafe combinatorial MODEL=2 state space for protein {protein!r}: "
                        f"n_sites={ns} requires n_states=2^n_sites={nstates:,}. "
                        "MODEL=2 scales exponentially as 2^n_sites; reduce the number of sites, "
                        "use sequential/distributive models, or lower the workload."
                    )
                n_states_list.append(nstates)
            self.n_states = np.asarray(n_states_list, dtype=np.int64)

        # Offsets map standard indices to the flattened y-vector
        self.offset_y = np.zeros(self.N, dtype=np.int32)
        self.offset_s = np.zeros(self.N, dtype=np.int32)

        curr_y = 0
        curr_s = 0
        for i in range(self.N):
            self.offset_y[i] = curr_y
            self.offset_s[i] = curr_s

            # 1 (mRNA) + the protein's forms: 2^n (subsets), 1 + n (P and one form per site) or its table's
            curr_y += self._block_size(i)
            curr_s += self.n_sites[i]

        #: the first state after the protein blocks: the extra block of the species templates (model.templates)
        self.offset_c = int(curr_y)
        self.total_sites = int(curr_s)
        #: the states of the extra block (model.templates.Extra), in state order from offset_c; () without templates
        templates = getattr(self.forms, "templates", None)
        self.extras = tuple(templates.extras(self, interactions)) if templates is not None else ()
        self.state_dim = curr_y + len(self.extras)
        if self.forms.is_generated and self.state_dim > int(self.forms.spec.max_states):
            from phoskintime.networkmodel.model.form_table import FormTableError

            big = int(np.argmax(self.n_states)) if self.N else 0
            raise FormTableError(
                f"the model has {self.state_dim:,} states, more than max_states = {self.forms.spec.max_states:,} "
                f"([forms]); the largest protein is {self.proteins[big]} with {int(self.n_states[big]):,} forms "
                "(choose a smaller order for its site groups, or raise max_states)")
        if self.forms.by_mask:
            if self.state_dim > COMBINATORIAL_MAX_TOTAL_STATE_DIM:
                raise MemoryError(
                    f"Unsafe combinatorial MODEL=2 total state dimension: {self.state_dim:,} state variables. "
                    "MODEL=2 scales as 2^n_sites per protein; reduce sites, use sequential/distributive "
                    "models, or lower workload."
                )
            transition_count = int(sum((int(ns) * (1 << (int(ns) - 1))) if int(ns) > 0 else 0 for ns in self.n_sites))
            dense_transition_mb = transition_count * 3 * np.dtype(np.int32).itemsize / (1024 ** 2)
            traj_mb = self.state_dim * len(_run_config.current().TIME_POINTS_PROTEIN) * np.dtype(np.float64).itemsize / (1024 ** 2)
            logger.warning(
                "[Model] Combinatorial MODEL=2 diagnostics: proteins=%d n_sites=%s n_states=%s "
                "total_state_dim=%d estimated_trajectory=%.2f MiB dense_transition_arrays=%.2f MiB. "
                "MODEL=2 scales exponentially as 2^n_sites.",
                self.N, self.n_sites.tolist(), self.n_states.tolist(), self.state_dim, traj_mb, dense_transition_mb
            )
        self.kinase_indices_in_P = [self.p2i[k] for k in self.kinases if k in self.p2i]
        self.p2k = {k: i for i, k in enumerate(self.kinases)}

        logger.info(f"[Model] {self.N} proteins, "
                    f"{len(self.kinases)} kinases, {self.state_dim} state variables.")

    def block(self, i: int) -> slice:
        """Return the state-vector block for a protein index.

        Args:
            i (int): Protein index.

        Returns:
            slice: mRNA and all protein states of protein ``i``.
        """
        start = self.offset_y[i]
        return slice(start, start + self._block_size(i))

    def _block_size(self, i: int) -> int:
        if self.tables is not None:
            return 1 + self.tables[i].n_forms
        return self.forms.block_size(int(self.n_sites[i]))

    def table(self, i: int):
        """The form table of protein ``i`` (model.form_table.FormTable): its forms in state order and the moves."""
        if getattr(self, "tables", None) is not None:
            return self.tables[i]
        return self.forms.table(self.proteins[i], self.sites[i])

    @property
    def fold(self):
        """How the extra states add to the forms an observable reads (model.templates.Fold); None without extras."""
        if not getattr(self, "extras", ()):
            return None
        if getattr(self, "_fold", None) is None:
            from phoskintime.networkmodel.model.templates import fold_of

            self._fold = fold_of(self)
        return self._fold

    def extra_initial(self) -> np.ndarray:
        """The initial amounts of the extra states (model.templates: copies and complexes 0, a free kinase its
        template's ``enzyme_initial``)."""
        from phoskintime.networkmodel.model.templates import initial_of

        return initial_of(self)


class KinaseDataError(ValueError):
    """A kinase of the network has neither protein data nor a declared input (KinaseInput)."""


def _series_on(times, values, grid) -> np.ndarray:
    """A measured series on ``grid``: its values where the times match, PCHIP between its own times, held outside."""
    t, v = np.asarray(times, float), np.asarray(values, float)
    order = np.argsort(t)
    t, v = t[order], v[order]
    if t.size == 1:
        return np.full(len(grid), v[0])
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(t, v, extrapolate=False)(np.clip(np.asarray(grid, float), t[0], t[-1]))


def _kinopt_activity(kinases, df_fc, sites, grid, inp, kinase_beta, site_beta, proteins, log) -> dict:
    """The knots of the kinases a ``kinopt_activity`` input covers (model.inputs): kinase -> {"values", "weights"}."""
    if not site_beta:
        raise KinaseDataError("[[inputs]] kinase_drive of kind 'kinopt_activity' needs KinOpt's β (the run's KinOpt "
                              "workbook, Beta Values)")
    kinase_beta, site_beta = dict(kinase_beta or {}), dict(site_beta or {})
    covered = [str(k) for k in kinases
               if (str(k) in inp.kinases if inp.kinases is not None else str(k) not in proteins)]
    out, fallback = {}, []
    for k in covered:
        own = {s: float(b) for (kk, s), b in site_beta.items() if kk == k}
        prot = df_fc[df_fc["protein"] == k] if not df_fc.empty else df_fc
        if not own:  # no site β: the kinase reads its protein data like kind 'data' (below)
            fallback.append(k)
            continue
        num, den, used = np.zeros(len(grid)), 0.0, {"protein": None, "sites": {}}
        b0 = kinase_beta.get(k)
        if b0 is not None and not prot.empty:
            num += float(b0) * _series_on(prot["time"], prot["fc"], grid)
            den += float(b0)
            used["protein"] = float(b0)
        rows = sites[sites["protein"] == k] if sites is not None and not sites.empty else None
        for s, b in sorted(own.items()):
            sub = rows[rows["psite"].astype(str).str.strip() == s] if rows is not None else None
            if sub is None or sub.empty:
                continue
            num += b * _series_on(sub["time"], sub["fc"], grid)
            den += b
            used["sites"][s] = b
        if not used["sites"] and used["protein"] is None:
            raise KinaseDataError(f"kinopt_activity: kinase {k} has KinOpt β but no protein or own-site data "
                                  "(a missing value is an error, never 1)")
        if abs(den) < 1e-12:
            raise KinaseDataError(f"kinopt_activity: the β of kinase {k}'s measured series sum to {den:g}; the "
                                  "weighted mean is undefined")
        vals = num / den
        low = int((vals < 1e-6).sum())
        if low and log is not None:
            log.warning(f"[Input] kinopt_activity {k}: {low} of {vals.size} knots below 1e-6 (signed β); clamped "
                        "at 1e-6 like the data drive")
        out[k] = {"values": np.maximum(vals, 1e-6), "weights": used}
    if log is not None:
        if out:
            log.info(f"[Input] kinopt_activity: β-weighted drive for {sorted(out)}")
        if fallback:
            log.warning(f"[Input] kinopt_activity: no site β in the KinOpt workbook for {sorted(fallback)}; they "
                        "read their protein data")
    return out


def _smoothed(kinases, df_fc, grid, inp, log) -> dict:
    """The knots of the kinases a ``smoothing_spline`` input covers (model.inputs): kinase -> {"values", "record"}."""
    from phoskintime.networkmodel.model.inputs import GCV_FEW_POINTS, smoothing_spline

    covered = [str(k) for k in kinases if inp.kinases is None or str(k) in inp.kinases]
    out, few = {}, []
    for k in covered:
        sub = df_fc[df_fc["protein"] == k] if not df_fc.empty else df_fc
        if sub.empty:
            if inp.kinases is not None:
                raise KinaseDataError(f"smoothing_spline: kinase {k} has no protein data to smooth")
            continue
        sub = sub.groupby("time", as_index=False)["fc"].mean().sort_values("time")
        t, y = sub["time"].to_numpy(float), sub["fc"].to_numpy(float)
        if t.size < 5:
            raise KinaseDataError(f"smoothing_spline: kinase {k} has {t.size} time points; a smoothing spline needs "
                                  "at least 5 (use kind 'data', or leave it out of kinases)")
        spline, lam, edf = smoothing_spline(t, y, inp.lam)
        vals = np.asarray(spline(np.clip(np.asarray(grid, float), t[0], t[-1])), dtype=float)
        low = int((vals < 1e-6).sum())
        if low and log is not None:
            log.warning(f"[Input] smoothing_spline {k}: {low} of {vals.size} knots below 1e-6; clamped at 1e-6 like "
                        "the data drive")
        if t.size < GCV_FEW_POINTS and inp.lam is None:
            few.append(k)
        out[k] = {"values": np.maximum(vals, 1e-6),
                  "record": {"lam": lam, "lam_by": "gcv" if inp.lam is None else "fixed", "edf": edf,
                             "n_points": int(t.size)}}
    if log is not None and out:
        log.info("[Input] smoothing_spline: " + ", ".join(
            f"{k} λ = {v['record']['lam']:.4g} ({v['record']['lam_by']}, edf {v['record']['edf']:.2f}, "
            f"{v['record']['n_points']} points)" for k, v in sorted(out.items())))
        if few:
            log.warning(f"[Input] smoothing_spline: GCV is unreliable with few time points (< {GCV_FEW_POINTS}) for "
                        f"{sorted(few)}; consider a fixed lam")
    return out


class KinaseInput:
    """Kinase drive knots (fold change per kinase and time) and their evaluation.

    Attributes:
        grid (np.ndarray): Knot times.
        Kmat (np.ndarray): Values, shape (n_kinases, len(grid)).
    """

    def __init__(self, kinases, df_fc, grid=None, inputs=None, *, sites=None, kinase_beta=None, site_beta=None,
                 proteins=(), log=None, site_driven=()):
        """Build the kinase drive knots.

        One row per kinase, the kinase's protein fold change at each time of ``grid`` (the protein time grid of the run;
        default the configured one), 1.0 at a time where a kinase with data has no value, values clamped at 1e-6. A
        kinase that the mechanism file's input drives (``inputs``: model.inputs.Input, ``covers``) gets the input's
        values at the grid instead (its SBML drive is the input's formula: exchange.sbml.make_plan).

        Args:
            kinases (list): Kinase names, in row order.
            df_fc (pd.DataFrame): Protein data (``protein``, ``time``, ``fc``).
            grid (array-like | None): Knot times (default ``TIME_POINTS_PROTEIN``).
            inputs (model.inputs.Input | None): The ``[[inputs]] kinase_drive`` of the mechanism file.
            sites (pd.DataFrame | None): Phospho data (``protein``, ``psite``, ``time``, ``fc``) before the site
                filters, for a ``kinopt_activity`` input.
            kinase_beta (dict | None): KinOpt's kinase-level β (kinase -> β), for ``kinopt_activity``.
            site_beta (dict | None): KinOpt's own-site β ((kinase, psite) -> β), for ``kinopt_activity``.
            proteins (iterable): The model's proteins (``kinopt_activity`` without ``kinases`` covers the others).
            log (logging.Logger | None): Logger.
            site_driven (iterable): Kinases with phosphosite data only (``kinase_has_data = "protein_or_sites"``,
                data.tf_orphans.kinases_without_data): driven by KinOpt's β-weighted mean of their own sites, the
                rule of the ``kinopt_activity`` input, whatever the mechanism's input.

        Raises:
            KinaseDataError: A kinase has neither protein data nor a declared input (owner decision V52: an error,
                not a drive of 1).
        """
        self.grid = _run_config.current().TIME_POINTS_PROTEIN if grid is None else np.asarray(grid, dtype=float)
        self.Kmat = np.ones((len(kinases), len(self.grid)), float)
        from phoskintime.networkmodel.model.inputs import FROM_DATA

        declared = inputs if inputs is not None and inputs.kind not in FROM_DATA else None
        self.prescribed = [str(k) for k in kinases if declared is not None and declared.covers(str(k))]
        #: kinopt_activity: kinase -> {"protein": β0 or None, "sites": {psite: β}} of the kinases it weights
        self.kinopt_activity: dict = {}
        weighted = {}
        if inputs is not None and inputs.kind == "kinopt_activity":
            weighted = _kinopt_activity(kinases, df_fc, sites, self.grid, inputs, kinase_beta, site_beta,
                                        set(map(str, proteins)), log)
            self.kinopt_activity = {k: v["weights"] for k, v in weighted.items()}
        driven = [str(k) for k in site_driven if str(k) not in weighted and str(k) not in self.prescribed]
        if driven:  # owner decision 2026-12-22: a kinase with phosphosite data only, driven by its sites
            from types import SimpleNamespace

            by_sites = _kinopt_activity(driven, df_fc, sites, self.grid, SimpleNamespace(kinases=set(driven)),
                                        kinase_beta, site_beta, set(map(str, proteins)), log)
            weighted.update(by_sites)
            self.kinopt_activity.update({k: v["weights"] for k, v in by_sites.items()})
        #: smoothing_spline: kinase -> {"lam", "lam_by", "edf", "n_points"} of the kinases it smooths
        self.smoothing: dict = {}
        if inputs is not None and inputs.kind == "smoothing_spline":
            weighted = _smoothed(kinases, df_fc, self.grid, inputs, log)
            self.smoothing = {k: v["record"] for k, v in weighted.items()}
        flat = [str(k) for k in kinases if str(k) not in self.prescribed and str(k) not in weighted
                and (df_fc.empty or not (df_fc["protein"] == k).any())]
        if flat:
            raise KinaseDataError(
                f"no protein data and no declared input for the kinases {flat}: their drive is undefined (a "
                "missing value is an error, never 1). Add their protein data, or declare them in the mechanism "
                "file's [[inputs]] kinase_drive (kinases = [...], or a row of a table input).")
        if declared is not None:
            from phoskintime.networkmodel.model.inputs import levels

            for i, k in enumerate(kinases):
                if str(k) in self.prescribed:
                    self.Kmat[i] = levels(declared, str(k), self.grid)
        # a grid time before every sample is the stimulus time (#112): the control's fold change 1, as for the raw
        # data drives below, not the first sample held backwards
        times = [np.asarray(f["time"], float) for f in (df_fc, sites) if f is not None and not f.empty]
        before = self.grid < min(float(t.min()) for t in times) if times else np.zeros(len(self.grid), bool)
        for i, k in enumerate(kinases):
            if str(k) in weighted:
                self.Kmat[i] = weighted[str(k)]["values"]
                self.Kmat[i, before] = 1.0
        if not df_fc.empty:
            for i, k in enumerate(kinases):
                if str(k) in self.prescribed or str(k) in weighted:
                    continue
                sub = df_fc[df_fc["protein"] == k]
                if not sub.empty:
                    mp_fc = dict(zip(sub["time"], sub["fc"]))
                    for j, t in enumerate(self.grid):
                        if t in mp_fc:
                            # Clamp to small epsilon to prevent zeros
                            self.Kmat[i, j] = max(mp_fc[t], 1e-6)

    def eval(self, t):
        """Evaluate the kinase inputs at a requested time.

        Uses the same PCHIP drive as the fit RHS (N17): a `phoskintime.networkmodel.model.kinase_drive.KinaseDrive` with the configured
        drive extrapolation.

        Args:
            t (float): Time.

        Returns:
            np.ndarray: One value per kinase.
        """
        # Same PCHIP drive as the fit RHS (N17); held constant outside the knot range.
        from phoskintime.networkmodel.model.kinase_drive import KinaseDrive

        return KinaseDrive(self.grid, self.Kmat).evaluate(float(t))


class System:
    """Store topology, parameters, and state for networkmodel ODE evaluation.

    Holds the network matrices (``W_global``, ``tf_mat`` and their CSR buffers), the kinase input, the physical
    parameters (``c_k``, ``A_i``, ``B_i``, ``C_i``, ``D_i``, ``Dp_i``, ``E_i``, ``tf_scale``) and the initial-state
    policy (``ic_policy``, "data" or "steady_state_all"; ``steady_state_tol``).
    """

    def __init__(self, idx, W_global, tf_mat, kin_input, defaults, tf_deg):
        """Store the network and copy the parameters as contiguous float64 arrays.

        Index offsets are cast to int32 in place.

        Args:
            idx (Index): The network index.
            W_global (scipy.sparse matrix): Kinase-to-site weights (sites × kinases).
            tf_mat (scipy.sparse matrix): TF regulatory matrix (targets × TFs).
            kin_input (KinaseInput): Kinase drive.
            defaults (dict): Physical parameter values per group.
            tf_deg (array-like): TF in-degree normaliser per target.
        """
        self._ic_data = None
        #: the settings this System was built with (issue #115): its solves read them (`run.config.of`), whichever
        #: config is current later. None when no config file exists (the current one is read then, as before).
        try:
            self.run_config = _run_config.current()
        except FileNotFoundError:
            self.run_config = None
        self.idx = idx
        self.W_global = W_global
        self.tf_mat = tf_mat
        self.kin = kin_input
        self.custom_y0 = None
        # ------------------------------------------------------------
        # Parameters (force dtype/contiguity ONCE)
        # Numba is faster with C-contiguous float64 arrays
        # ------------------------------------------------------------
        from phoskintime.networkmodel.model.params import AUX_SCALAR_GROUPS, PRESET_GROUPS

        #: the parameter groups of the model, as attributes: a scalar start value (a global group: tf_scale) is held
        #: as a float, anything else as a C-contiguous float64 array (Numba is faster with those). Only the groups
        #: the model has exist (named parameters: no placeholder groups).
        self.parameter_groups = tuple(k for k in defaults if k not in AUX_SCALAR_GROUPS)
        self.scalar_groups = frozenset(k for k in self.parameter_groups if np.ndim(defaults[k]) == 0)
        for k in self.parameter_groups:
            if k in self.scalar_groups:
                setattr(self, k, float(defaults[k]))
            else:
                setattr(self, k, np.ascontiguousarray(np.atleast_1d(defaults[k]), dtype=np.float64))
        #: the mechanism file's own parameter groups (model.mechanism declared): the groups not named like v0.7.x's
        self.declared_groups = tuple(k for k in self.parameter_groups if k not in PRESET_GROUPS)

        # ------------------------------------------------------------
        # Offsets / sizes (force int32 ONCE)
        # ------------------------------------------------------------
        self.idx.offset_y = np.ascontiguousarray(self.idx.offset_y, dtype=np.int32)
        self.idx.offset_s = np.ascontiguousarray(self.idx.offset_s, dtype=np.int32)
        self.idx.n_sites = np.ascontiguousarray(self.idx.n_sites, dtype=np.int32)

        if self.idx.forms.by_mask or self.idx.forms.is_generated:
            self.idx.n_states = np.ascontiguousarray(self.idx.n_states, dtype=np.int32)

        # ------------------------------------------------------------
        # CSR buffers for njit RHS (W matrix: Kinase -> Site)
        # ------------------------------------------------------------
        # 
        W = self.W_global.tocsr()
        self.W_indptr = W.indptr.astype(np.int32, copy=False)
        self.W_indices = W.indices.astype(np.int32, copy=False)
        self.W_data = W.data.astype(np.float64, copy=False)
        self.n_W_rows = W.shape[0]

        # ------------------------------------------------------------
        # CSR buffers for TF matrix (Regulator -> Gene)
        # ------------------------------------------------------------
        TF = self.tf_mat.tocsr()
        self.TF_indptr = TF.indptr.astype(np.int32, copy=False)
        self.TF_indices = TF.indices.astype(np.int32, copy=False)
        self.TF_data = TF.data.astype(np.float64, copy=False)
        self.n_TF_rows = TF.shape[0]  # == idx.N

        # ------------------------------------------------------------
        # TF degree (force dtype once)
        # ------------------------------------------------------------
        self.tf_deg = np.ascontiguousarray(tf_deg, dtype=np.float64)

        # ------------------------------------------------------------
        # Kinase input arrays (read-only, contiguous)
        # ------------------------------------------------------------
        self.kin_grid = np.ascontiguousarray(self.kin.grid, dtype=np.float64)
        self.kin_Kmat = np.ascontiguousarray(self.kin.Kmat, dtype=np.float64)

    def hold(self):
        """Hold this System exclusively, for an ``update`` and the simulation that reads it.

        ``update`` writes the parameters **in place** (``self.A_i[:] = A_i`` and the rest) and rebuilds
        ``W_global``, ``tf_mat`` and ``tf_deg`` on the object, so a System is one mutable parameter vector shared
        by everything holding a reference to it. Two threads that each update and then integrate do not merely
        interleave: both updates land first and both integrations then read the parameters of whichever wrote
        last, so each returns a trajectory of the other's parameters. Nothing raises and both answers look fine.
        Guarding ``update`` alone would not catch it -- the unit that has to be exclusive is the update together
        with the simulation that reads it.

        Use it around both::

            with problem.sys.hold():
                problem.sys.update(**unpack_params(theta, slices))
                y = simulate(problem.sys, grid, y0=problem.sys.data_y0())

        Concurrent holders wait; they do not fail. That makes a threaded caller correct and merely serial, which
        is the right default for a numerical path -- a wrong number is worse than a slow one. For parallelism
        that is not serial, give each worker a System of its own with ``private()`` and do not share this one.

        Returns:
            A context manager holding the System's lock.
        """
        import threading

        lock = getattr(self, "_hold_lock", None)
        if lock is None:
            # created on first use, so an unpickled or older System needs no migration
            lock = self._hold_lock = threading.RLock()
        return lock

    def private(self):
        """A System of this one's own, for a worker that must not share the parameters.

        The topology is shared (the CSR matrices are not written by ``update`` unless the fit smooths the
        weights), and everything ``update`` writes is copied, so two private Systems can be updated and
        integrated at the same time without ``hold()`` and without racing.

        Returns:
            System: the copy.
        """
        import copy

        twin = copy.copy(self)
        # every array ``update`` writes in place: all parameter groups (a file's own ones too) and tf_deg
        for name in (*getattr(twin, "parameter_groups", ()), *getattr(twin, "held_groups", {}), "tf_deg"):
            value = getattr(twin, name, None)
            if value is not None and hasattr(value, "copy"):
                setattr(twin, name, value.copy())
        twin._hold_lock = None          # a copy holds nothing; its first hold() makes its own lock
        # and its own SBML model: `model_of` caches an SbmlModel on the System and `set_parameters` pushes the
        # current parameters into that one RoadRunner, so a shared copy would put two workers' parameters into
        # the same instance -- the race this method exists to avoid, one level down. Dropped, so the worker's
        # first simulation builds its own and reuses it from then on.
        twin._sbml_model = None
        return twin

    def update(self, lambda_kin=None, lambda_tf=None, **values):
        """Update the fitted system parameters in place.

        Every group of ``values`` must be a parameter group of the System (``parameter_groups``); groups not given
        keep their values. A scalar group is set to a float, an array group is written in place (``self.A_i[:] = ...``).

        With λ option 4 (``dirichlet``, fit.dirichlet) and ``v_site_kinases`` given, ``W_global`` is rebuilt at the
        fitted shares (the row totals and signs of the given network kept); with ``v_regulators`` given, ``tf_mat``
        is (``tf_deg`` is unchanged: the rows keep their Σ|w|).

        When the System has ``smoothing_targets`` (weight_smoothing_estimate, LK-1) and a λ is given, ``W_global`` (and
        ``tf_mat`` with its ``tf_deg``) are rebuilt as W0 + λ (W1 − W0) and the cached export RHS is cleared.

        Args:
            lambda_kin (float | None): Fitted kinase-weight smoothing λ.
            lambda_tf (float | None): Fitted TF-weight smoothing λ.
            **values: group -> physical values (``model.params.unpack_params``).

        Raises:
            TypeError: A group the System does not have.
        """
        groups = getattr(self, "parameter_groups", None)
        if groups is None:  # a System pickled before named parameters (v0.7.x's eight and its own groups)
            groups = (*("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_scale"), *getattr(self, "declared_groups", ()))
        scalars = getattr(self, "scalar_groups", frozenset({"tf_scale"}))
        unknown = sorted(set(values) - set(groups))
        if unknown:
            raise TypeError(f"System.update: unknown parameter group(s) {unknown}; the System has {list(groups)}")
        for k, v in values.items():
            if k in scalars:
                setattr(self, k, float(v))
            else:
                getattr(self, k)[:] = np.atleast_1d(v) if np.ndim(v) == 0 else v
        dirichlet = getattr(self, "dirichlet", None)
        if dirichlet and "v_site_kinases" in values:
            # λ option 4 (fit.dirichlet): W at the fitted shares, for every consumer that reads the matrix (exports);
            # the SBML model computes the same weights from v in its assignment rules (exchange.sbml)
            from phoskintime.networkmodel.fit.dirichlet import weights_of

            W = self.W_global.tocsr(copy=True)
            gone = (getattr(self, "removed_edges", None) or {}).get("site_kinases", ())  # a condition's remove_edge
            for (r, c), w in weights_of(dirichlet["site_kinases"], self.v_site_kinases).items():
                if (r, c) not in gone:
                    W[r, c] = w
            self.W_global = W
        if dirichlet and "v_regulators" in values:
            # λ option 4 on the TF network: the TF matrix at the fitted shares, each edge with its given sign. A row
            # keeps its total Σ|w|, so tf_deg (the row's Σ|w|) is unchanged
            from phoskintime.networkmodel.fit.dirichlet import weights_of

            TF = self.tf_mat.tocsr(copy=True)
            gone = (getattr(self, "removed_edges", None) or {}).get("regulators", ())  # a condition's remove_edge
            for (r, c), w in weights_of(dirichlet["regulators"], self.v_regulators).items():
                if (r, c) not in gone:
                    TF[r, c] = w
            self.tf_mat = TF
        targets = getattr(self, "smoothing_targets", None)
        if targets is not None and (lambda_kin is not None or lambda_tf is not None):
            # weight_smoothing_estimate (LK-1): the network at the fitted λ, for every consumer that reads the
            # System's matrices (exports); the SBML model blends W0/TF0 symbolically with λ as a parameter
            # (exchange.sbml.smoothing_expressions).
            if lambda_kin is not None:
                self.W_global = (targets["W0"] + float(lambda_kin) * (targets["W1"] - targets["W0"])).tocsr()
                self.fitted_lambda_kin = float(lambda_kin)
            if lambda_tf is not None:
                self.tf_mat = (targets["TF0"] + float(lambda_tf) * (targets["TF1"] - targets["TF0"])).tocsr()
                deg = np.asarray(np.abs(self.tf_mat).sum(axis=1)).ravel().astype(np.float64)
                deg[deg < 1e-12] = 1.0
                self.tf_deg = deg
                self.fitted_lambda_tf = float(lambda_tf)

    def attach_initial_condition_data(self, df_prot, df_rna, df_pho):
        """Attach the data frames the initial state is built from.

        Args:
            df_prot (pd.DataFrame | None): Protein data.
            df_rna (pd.DataFrame | None): RNA data.
            df_pho (pd.DataFrame | None): Phospho data.

        Raises:
            RuntimeError: Data are already attached.
        """
        if self._ic_data is not None:
            raise RuntimeError("Initial-condition data already attached to System")
        self._ic_data = dict(
            df_prot=df_prot,
            df_rna=df_rna,
            df_pho=df_pho
        )
        logger.info("[Model] Initial condition data attached successfully.")

    def set_initial_conditions(self):
        """Set ``custom_y0`` from the attached data (`phoskintime.networkmodel.model.initial_conditions.build_y0_from_data`).

        Raises:
            RuntimeError: No initial-condition data are attached.
        """
        if self._ic_data is None:
            raise RuntimeError(
                "Initial-condition data not attached. Call sys.attach_initial_condition_data(df_prot, df_rna, df_pho) before optimize."
            )

        self.custom_y0 = build_y0_from_data(
            self.idx,
            self._ic_data["df_prot"],
            self._ic_data["df_rna"],
            self._ic_data["df_pho"],
            max_pho_frac=float(getattr(self, "max_pho_frac", 0.3)),  # the run's option (default 0.3)
        )
        # the states without a measurement at the first time (initial_condition_policy "per_layer", N18)
        self.ic_rest = None if self.idx is None else rest_layers(
            self.idx, self._ic_data["df_prot"], self._ic_data["df_rna"], self._ic_data["df_pho"],
            t_init=float(self.kin.grid[0]))
        if getattr(self, "ic_policy", "data") == "per_layer":  # no later measurement is copied to the first time
            for i in range(self.idx.N):
                st = int(self.idx.offset_y[i])
                if st in set(self.ic_rest["free"]):
                    self.custom_y0[st] = 1.0  # a placeholder: the initial assignment (steady state) replaces it

    def rhs(self, t, y):
        """Retired (KNOWN_ISSUES N10): the legacy numba right-hand side differed from the fitted model
        (TF input squashed twice; MODEL 4 returned zeros). Use phoskintime.networkmodel.sim.trajectory.rhs_value(sys, t, y),
        or phoskintime.networkmodel.model.backend.make_networkmodel_rhs for the fit RHS. The numba kernels it used
        were removed with mechanism format 2 (the SBML model of the mechanism file is the only right-hand side).

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("System.rhs is retired (KNOWN_ISSUES N10); use phoskintime.networkmodel.sim.trajectory.rhs_value.")

    ic_policy = "data"  # [networkmodel] initial_condition_policy: "per_layer" | "data" | "steady_state_all" (T1.2)
    steady_state_tol = 1e-8
    ic_rest = None  # rest_layers of the attached data (set_initial_conditions)

    def rest_states(self) -> dict | None:
        """The per-layer rule's steady-state states (``initial_conditions.rest_layers``) when the policy is
        "per_layer" and some state has no measurement at the first time, else None."""
        if getattr(self, "ic_policy", "data") != "per_layer":
            return None
        rest = getattr(self, "ic_rest", None)
        if rest is None and getattr(self, "custom_y0", None) is None:  # no data: every layer starts at rest
            from phoskintime.networkmodel.model.initial_conditions import rest_layers

            rest = rest_layers(self.idx, None, None, None)
        return rest if rest and (rest["free"] or rest["scaled"]) else None

    def y0(self) -> np.ndarray:
        """Return the initial state under the run's policy.

        That is the data-built state, ("steady_state_all") the rest point of the current parameters under the
        pre-stimulus drive, or ("per_layer") the data-built state with every layer that has no measurement at the
        first time at its steady state under the current parameters (``rest_states``; KNOWN_ISSUES N18).

        Returns:
            np.ndarray: The initial state.
        """
        if getattr(self, "ic_policy", "data") == "steady_state_all":
            return self.steady_state_y0()
        if System.rest_states(self) is not None:  # "per_layer": the SBML model's initial assignments at θ (N18)
            from phoskintime.networkmodel.sim.simulate_sbml import model_of

            return model_of(self).initial_state(self, t0=float(self.kin.grid[0]), y0=System.data_y0(self))
        return System.data_y0(self)

    def steady_state_y0(self) -> np.ndarray:
        """Return the rest point under the drive's first-knot value for the CURRENT parameters (T1.2).

        Computed on the System's SBML model (``phoskintime.networkmodel.sim.simulate_sbml.steady_state``) from the
        data-built state, with the model held at the first knot: by default a simulation to rest (max |dy/dt| <=
        ``steady_state_tol``) within the limits ``steady_state_max_time`` and ``steady_state_wall_time``, optionally
        polished by Newton (``steady_state_method``; ``phoskintime.networkmodel.sim.steady``), accepted with
        PhosKinTime's residual, positivity and stability rule.

        Returns:
            np.ndarray: The steady state.

        Raises:
            phoskintime.networkmodel.sim.steady.SteadyStateError: No accepted steady state for these parameters (a
                RuntimeError); the message names the model, the method, the limit, the model time reached and the
                last max |dy/dt|, and how to raise the limit.
        """
        from phoskintime.common.initial_conditions import STEADY_STATE_TOL
        from phoskintime.networkmodel.sim.simulate_sbml import model_of
        from phoskintime.networkmodel.sim.steady import SteadyStateError

        tol = STEADY_STATE_TOL if getattr(self, "steady_state_tol", None) is None else float(self.steady_state_tol)
        model = model_of(self)
        rest = model.steady_state(self, t0=float(self.kin.grid[0]), guess=self.data_y0(), tol=tol)
        if rest is None:
            rec = model.last_steady_state
            raise SteadyStateError("No accepted steady state (residual, positivity or stability) for these parameters; "
                                   f"initial_condition_policy = 'steady_state_all'. {rec.get('error', '')}".rstrip(),
                                   rec)
        return rest

    def data_y0(self) -> np.ndarray:
        """Return a copy of the data-built initial state vector.

        Without ``custom_y0`` a default is used: mRNA and the first protein state 1.0, every other protein state 0.01.

        Returns:
            np.ndarray: The initial state.
        """
        if getattr(self, "custom_y0", None) is not None:
            return np.array(self.custom_y0, dtype=np.float64, copy=True)

        # Default fallback (rarely used if data attached)
        y = np.zeros(self.idx.state_dim, float)
        for i in range(self.idx.N):
            st = self.idx.offset_y[i]
            y[st] = 1.0
            if self.idx.forms.by_mask or self.idx.forms.is_generated:
                y[st + 1 + 0] = 1.0
                ns = int(self.idx.n_states[i])
                if ns > 1:
                    y[st + 1 + 1: st + 1 + ns] = 0.01
            else:
                y[st + 1] = 1.0
                ns = self.idx.n_sites[i]
                if ns > 0:
                    y[st + 2: st + 2 + ns] = 0.01
        if getattr(self.idx, "extras", ()):  # the species templates' states (model.templates)
            y[int(self.idx.offset_c):] = self.idx.extra_initial()
        return y

"""Network index, kinase input and the mutable System that holds a networkmodel's topology, parameters and state.

Entry points: `Index` (proteins, sites, kinases and state-vector offsets), `KinaseInput` (kinase drive knots) and
`System`. The state layout follows the mechanism file's ``[forms]`` (`phoskintime.networkmodel.model.forms`). Depends on `phoskintime.networkmodel.model.build_matrix`,
`phoskintime.networkmodel.run.config`, `phoskintime.networkmodel.model.models` and `phoskintime.networkmodel.model.initial_conditions`.
"""

import logging

import numpy as np
import pandas as pd

from phoskintime.networkmodel.model.build_matrix import site_key
from phoskintime.networkmodel.run.config import TIME_POINTS_PROTEIN, RESULTS_DIR
from phoskintime.networkmodel.model.models import build_random_transitions
from phoskintime.networkmodel.model.initial_conditions import build_y0_from_data
from phoskintime.config.logconf import setup_logger

logger = setup_logger(log_dir=RESULTS_DIR)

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
        state_dim (int): Length of the state vector.
        total_sites (int): Number of sites.
        kinase_indices_in_P (list): Protein indices of kinases that are also proteins.
    """

    def __init__(self,
                 interactions: pd.DataFrame,
                 tf_interactions: pd.DataFrame = None,
                 kin_beta_map: dict = None,
                 tf_beta_map: dict = None,
                 forms=None):
        """Build the index from the kinase-site and TF edges.

        Args:
            interactions (pd.DataFrame): Kinase-site edges (``protein``, ``psite``, ``kinase``).
            forms (model.forms.Forms | None): The forms of the model's mechanism file (``[forms] sets``); None: the
                run's configured mechanism's (``model.forms.run_forms``).
            tf_interactions (pd.DataFrame | None): TF edges (``tf``, ``target``).
            kin_beta_map (dict | None): Accepted for callers; unused.
            tf_beta_map (dict | None): Accepted for callers; unused.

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

        # Alphabetical sort ensures consistent indexing across runs
        self.proteins = sorted(list(prots))

        # Initial mapping: Name -> Unique Integer Index
        self.p2i = {p: i for i, p in enumerate(self.proteins)}

        # List of all unique kinases in the signaling layer
        self.kinases = sorted(interactions["kinase"].unique().tolist())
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
            if not sub.empty:
                s_list = sub.dropna().unique().tolist()
                self.sites.append(sorted(s_list, key=site_key))
            else:
                self.sites.append([])

        # State and site counters
        self.n_sites = np.array([len(s) for s in self.sites], dtype=np.int32)
        from phoskintime.networkmodel.model.forms import run_forms

        #: which sets of modified sites a protein can be in: the mechanism file's [forms] (model.forms)
        self.forms = forms if forms is not None else run_forms()

        if self.forms.by_mask:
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

            # 1 (mRNA) + the protein's forms: 2^n (subsets) or 1 + n (P and one form per site)
            curr_y += self.forms.block_size(int(self.n_sites[i]))
            curr_s += self.n_sites[i]

        self.state_dim = curr_y
        self.total_sites = int(curr_s)
        if self.forms.by_mask:
            if self.state_dim > COMBINATORIAL_MAX_TOTAL_STATE_DIM:
                raise MemoryError(
                    f"Unsafe combinatorial MODEL=2 total state dimension: {self.state_dim:,} state variables. "
                    "MODEL=2 scales as 2^n_sites per protein; reduce sites, use sequential/distributive "
                    "models, or lower workload."
                )
            transition_count = int(sum((int(ns) * (1 << (int(ns) - 1))) if int(ns) > 0 else 0 for ns in self.n_sites))
            dense_transition_mb = transition_count * 3 * np.dtype(np.int32).itemsize / (1024 ** 2)
            traj_mb = self.state_dim * len(TIME_POINTS_PROTEIN) * np.dtype(np.float64).itemsize / (1024 ** 2)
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
        return slice(start, start + self.forms.block_size(int(self.n_sites[i])))


class KinaseInput:
    """Kinase drive knots (fold change per kinase and time) and their evaluation.

    Attributes:
        grid (np.ndarray): Knot times.
        Kmat (np.ndarray): Values, shape (n_kinases, len(grid)).
    """

    def __init__(self, kinases, df_fc, grid=None):
        """Build the kinase drive knots.

        One row per kinase, the kinase's protein fold change at each time of ``grid`` (the protein time grid of the run;
        default the configured one), 1.0 where the kinase has no value (logged by the caller), values clamped at 1e-6.

        Args:
            kinases (list): Kinase names, in row order.
            df_fc (pd.DataFrame): Protein data (``protein``, ``time``, ``fc``).
            grid (array-like | None): Knot times (default ``TIME_POINTS_PROTEIN``).
        """
        self.grid = TIME_POINTS_PROTEIN if grid is None else np.asarray(grid, dtype=float)
        self.Kmat = np.ones((len(kinases), len(self.grid)), float)
        if not df_fc.empty:
            for i, k in enumerate(kinases):
                sub = df_fc[df_fc["protein"] == k]
                if not sub.empty:
                    mp_fc = dict(zip(sub["time"], sub["fc"]))
                    for j, t in enumerate(self.grid):
                        if t in mp_fc:
                            # Clamp to small epsilon to prevent zeros
                            self.Kmat[i, j] = max(mp_fc[t], 1e-6)
        flat = [str(k) for k in kinases if df_fc.empty or not (df_fc["protein"] == k).any()]
        if flat:
            logging.getLogger(__name__).warning("[Drive] no protein data for the kinases %s: their drive is 1 at "
                                                "every time.", flat)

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

        Index offsets are cast to int32 in place; for MODEL 2 the work buffers and the transition arrays
        (`phoskintime.networkmodel.model.models.build_random_transitions`) are set up.

        Args:
            idx (Index): The network index.
            W_global (scipy.sparse matrix): Kinase-to-site weights (sites × kinases).
            tf_mat (scipy.sparse matrix): TF regulatory matrix (targets × TFs).
            kin_input (KinaseInput): Kinase drive.
            defaults (dict): Physical parameter values per group.
            tf_deg (array-like): TF in-degree normaliser per target.
        """
        self._ic_data = None
        self.idx = idx
        self.W_global = W_global
        self.tf_mat = tf_mat
        self.kin = kin_input
        self.S_cache = None
        self.custom_y0 = None
        # ------------------------------------------------------------
        # Parameters (force dtype/contiguity ONCE)
        # Numba is faster with C-contiguous float64 arrays
        # ------------------------------------------------------------
        self.c_k = np.ascontiguousarray(defaults["c_k"], dtype=np.float64)
        self.A_i = np.ascontiguousarray(defaults["A_i"], dtype=np.float64)
        self.B_i = np.ascontiguousarray(defaults["B_i"], dtype=np.float64)
        self.C_i = np.ascontiguousarray(defaults["C_i"], dtype=np.float64)
        self.D_i = np.ascontiguousarray(defaults["D_i"], dtype=np.float64)
        self.Dp_i = np.ascontiguousarray(defaults["Dp_i"], dtype=np.float64)
        self.E_i = np.ascontiguousarray(defaults["E_i"], dtype=np.float64)
        self.tf_scale = float(defaults["tf_scale"])

        # ------------------------------------------------------------
        # Offsets / sizes (force int32 ONCE)
        # ------------------------------------------------------------
        self.idx.offset_y = np.ascontiguousarray(self.idx.offset_y, dtype=np.int32)
        self.idx.offset_s = np.ascontiguousarray(self.idx.offset_s, dtype=np.int32)
        self.idx.n_sites = np.ascontiguousarray(self.idx.n_sites, dtype=np.int32)

        if self.idx.forms.by_mask:
            self.idx.n_states = np.ascontiguousarray(self.idx.n_states, dtype=np.int32)
        else:
            # used only in non-combinatorial models
            self.p_indices = np.ascontiguousarray(self.idx.offset_y + 1, dtype=np.int32)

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

        # ------------------------------------------------------------
        # MODEL == 2 specific setup
        # ------------------------------------------------------------
        if self.idx.forms.by_mask:
            # reusable work buffers (NO allocs in RHS). S_cache is a one-column
            # compatibility buffer populated from the current kinase signal, not
            # a dense site-by-time cache.
            self.P_vec_work = np.zeros(self.n_TF_rows, dtype=np.float64)
            self.TF_in_work = np.zeros(self.n_TF_rows, dtype=np.float64)
            self.S_cache = np.zeros(self.n_W_rows, dtype=np.float64)

            # Dense transitions are retained only for small compatibility tests;
            # RHS evaluation streams transitions from n_sites/n_states metadata.
            (
                self.trans_from,
                self.trans_to,
                self.trans_site,
                self.trans_off,
                self.trans_n,
                self.trans_dense_available,
            ) = build_random_transitions(idx)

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
        for name in ("c_k", "A_i", "B_i", "C_i", "D_i", "Dp_i", "E_i", "tf_deg"):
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

    def update(self, c_k, A_i, B_i, C_i, D_i, Dp_i, E_i, tf_scale, lambda_kin=None, lambda_tf=None):
        """Update the fitted system parameters in place.

        When the System has ``smoothing_targets`` (weight_smoothing_estimate, LK-1) and a λ is given, ``W_global`` (and
        ``tf_mat`` with its ``tf_deg``) are rebuilt as W0 + λ (W1 − W0) and the cached export RHS is cleared.

        Args:
            c_k (array-like): Kinase activity scales.
            A_i (array-like): Per-protein ``A_i``.
            B_i (array-like): Per-protein ``B_i``.
            C_i (array-like): Per-protein ``C_i``.
            D_i (array-like): Per-protein ``D_i``.
            Dp_i (array-like): Per-site ``Dp_i``.
            E_i (array-like): Per-protein ``E_i``.
            tf_scale (float): TF scale.
            lambda_kin (float | None): Fitted kinase-weight smoothing λ.
            lambda_tf (float | None): Fitted TF-weight smoothing λ.
        """
        self.c_k[:] = c_k
        self.A_i[:] = A_i
        self.B_i[:] = B_i
        self.C_i[:] = C_i
        self.D_i[:] = D_i
        self.Dp_i[:] = Dp_i
        self.E_i[:] = E_i
        self.tf_scale = float(tf_scale)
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

    def rhs(self, t, y):
        """Retired (KNOWN_ISSUES N10): the legacy numba right-hand side differed from the fitted model
        (TF input squashed twice; MODEL 4 returned zeros). Use phoskintime.networkmodel.sim.trajectory.rhs_value(sys, t, y),
        or phoskintime.networkmodel.model.backend.make_networkmodel_rhs for the fit RHS. The numba kernels in
        phoskintime.networkmodel.model.models remain as test oracles only.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("System.rhs is retired (KNOWN_ISSUES N10); use phoskintime.networkmodel.sim.trajectory.rhs_value.")

    ic_policy = "data"  # [networkmodel] initial_condition_policy: "data" | "steady_state_all" (T1.2)
    steady_state_tol = 1e-8

    def y0(self) -> np.ndarray:
        """Return the initial state under the run's policy.

        That is the data-built state, or ("steady_state_all") the rest point of the current parameters under the
        pre-stimulus drive.

        Returns:
            np.ndarray: The initial state.
        """
        if getattr(self, "ic_policy", "data") == "steady_state_all":
            return self.steady_state_y0()
        return System.data_y0(self)

    def steady_state_y0(self) -> np.ndarray:
        """Return the rest point under the drive's first-knot value for the CURRENT parameters (T1.2).

        Computed on the System's SBML model (``phoskintime.networkmodel.sim.simulate_sbml.steady_state``: roadrunner's Newton solver
        with time held at the first knot, accepted with PhosKinTime's residual, positivity and stability rule) from the
        data-built state.

        Returns:
            np.ndarray: The steady state.

        Raises:
            RuntimeError: No accepted steady state for these parameters.
        """
        from phoskintime.common.initial_conditions import STEADY_STATE_TOL
        from phoskintime.networkmodel.sim.simulate_sbml import steady_state

        tol = STEADY_STATE_TOL if getattr(self, "steady_state_tol", None) is None else float(self.steady_state_tol)
        rest = steady_state(self, t0=float(self.kin.grid[0]), guess=self.data_y0(), tol=tol)
        if rest is None:
            raise RuntimeError("No accepted steady state (residual, positivity or stability) for these parameters; "
                               "initial_condition_policy = 'steady_state_all'.")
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
            if self.idx.forms.by_mask:
                y[st + 1 + 0] = 1.0
                ns = int(self.idx.n_states[i])
                if ns > 1:
                    y[st + 1 + 1: st + 1 + ns] = 0.01
            else:
                y[st + 1] = 1.0
                ns = self.idx.n_sites[i]
                if ns > 0:
                    y[st + 2: st + 2 + ns] = 0.01
        return y

    def odeint_args(self, S_cache=None):
        """Return the legacy ODE argument tuple for the numba helper kernels (`phoskintime.networkmodel.model.models`).

        The tuple holds the parameters, kinase grid, the CSR buffers, index offsets, ``tf_deg`` and a driver map
        (protein index -> kinase index, -1 if not a kinase); MODEL 2 adds ``S_cache``, the transition arrays and work
        buffers in place of the kinase matrix and W.

        Args:
            S_cache (np.ndarray | None): Site rate cache; required for MODEL 2.

        Returns:
            tuple: The argument tuple for the model's RHS kernel.

        Raises:
            ValueError: MODEL 2 without ``S_cache``.
        """
        # Create Driver Map for Numba
        # Maps Protein Index -> Kinase Index in Kt.
        # -1 means "Not driven" (use simulation).
        driver_map = np.full(self.idx.N, -1, dtype=np.int32)

        # 1. Map actual Kinases
        for k_name in self.idx.kinases:
            if k_name in self.idx.p2i:
                p_idx = self.idx.p2i[k_name]
                k_idx = self.idx.k2i[k_name]
                driver_map[p_idx] = k_idx

        if self.idx.forms.by_mask:
            if S_cache is None:
                raise ValueError("MODEL==2 requires S_cache (total_sites x n_timebins).")

            return (
                self.c_k,
                self.A_i,
                self.B_i,
                self.C_i,
                self.D_i,
                self.Dp_i,
                self.E_i,
                float(self.tf_scale),

                self.kin_grid,
                S_cache,

                self.TF_indptr, self.TF_indices, self.TF_data, int(self.n_TF_rows),

                self.idx.offset_y,
                self.idx.offset_s,
                self.idx.n_sites,
                self.idx.n_states,

                self.trans_from,
                self.trans_to,
                self.trans_site,
                self.trans_off,
                self.trans_n,

                self.tf_deg,
                driver_map,
                self.P_vec_work,
                self.TF_in_work
            )

        # For Distributive and Sequential model
        return (
            self.c_k,
            self.A_i,
            self.B_i,
            self.C_i,
            self.D_i,
            self.Dp_i,
            self.E_i,
            float(self.tf_scale),
            self.kin_grid,
            self.kin_Kmat,
            self.W_indptr, self.W_indices, self.W_data, int(self.n_W_rows),
            self.TF_indptr, self.TF_indices, self.TF_data, int(self.n_TF_rows),
            self.idx.offset_y,
            self.idx.offset_s,
            self.idx.n_sites,
            self.tf_deg,
            driver_map
        )

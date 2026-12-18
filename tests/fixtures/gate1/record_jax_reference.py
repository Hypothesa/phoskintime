"""Record the JAX reference of Gate 1 on the toy systems (tests/test_export_petab.Sys), once, before JAX is removed
(PHASE_FINAL_ADD6 D). Writes jax_reference.npz next to this file: per family (0, 1, 2, 4) 200 random cases of the
right-hand side (parameters, state, time -> dy/dt) and the trajectories at rtol 1e-13 / atol 1e-15 (Kvaerno5, the PCHIP
knots as jump times) on a dense grid with every knot. Run with the JAX environment of commit 74a0b07 or earlier:
``pixi run -e dev python tests/fixtures/gate1/record_jax_reference.py``. The recorded file is the reference;
tests/standards/test_sbml_gate1.py compares roadrunner and sbmlsim with it.
"""
from pathlib import Path

import numpy as np

from tests.test_export_petab import Sys

FAMILIES = (0, 1, 2, 4)
N_CASES = 200


def main():
    import diffrax
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from phoskintime.networkmodel.model.backend import make_networkmodel_rhs

    out = {}
    for family in FAMILIES:
        s = Sys(family)
        rhs = jax.jit(make_networkmodel_rhs(s, model_id=family))
        rng = np.random.default_rng(7)
        keys = sorted(s.p)
        P, Y, T, D = [], [], [], []
        for _ in range(N_CASES):
            p = {k: np.asarray(s.p[k], float) * np.exp(rng.uniform(-1.5, 1.5, np.shape(s.p[k]))) for k in keys}
            y = rng.uniform(0.05, 3.0, s.idx.state_dim)
            t = float(rng.uniform(-1.0, 14.0))
            d = np.asarray(rhs(jnp.asarray(t), jnp.asarray(y), {k: jnp.asarray(v) for k, v in p.items()}))
            P.append(np.concatenate([np.ravel(p[k]) for k in keys]))
            Y.append(y)
            T.append(t)
            D.append(d)
        knots = np.asarray(s.kin.grid, float)
        ts = np.unique(np.concatenate([np.linspace(0.0, 14.0, 141), knots]))
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(make_networkmodel_rhs(s, model_id=family)), diffrax.Kvaerno5(), t0=0.0, t1=float(ts[-1]),
            dt0=1e-3, y0=jnp.asarray(s.y0(), dtype=jnp.float64), args={k: jnp.asarray(v) for k, v in s.p.items()},
            saveat=diffrax.SaveAt(ts=jnp.asarray(ts)), max_steps=10 ** 7,
            stepsize_controller=diffrax.PIDController(rtol=1e-13, atol=1e-15, jump_ts=jnp.asarray(knots)))
        out[f"f{family}_param_keys"] = np.asarray(keys)
        out[f"f{family}_param_sizes"] = np.asarray([np.size(s.p[k]) for k in keys])
        out[f"f{family}_params"] = np.asarray(P)
        out[f"f{family}_states"] = np.asarray(Y)
        out[f"f{family}_times"] = np.asarray(T)
        out[f"f{family}_rhs"] = np.asarray(D)
        out[f"f{family}_traj_times"] = ts
        out[f"f{family}_traj"] = np.asarray(sol.ys)
    np.savez_compressed(Path(__file__).with_name("jax_reference.npz"), **out)


if __name__ == "__main__":
    main()

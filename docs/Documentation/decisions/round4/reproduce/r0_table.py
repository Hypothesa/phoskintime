"""Per-gene R(0) of the N18 runs: the start each run used and the mRNA steady state at the same fitted θ.
pixi run python docs/Documentation/decisions/round4/reproduce/r0_table.py <runs folder> B4,B5,B6 header > n18_r0_per_gene.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd


def main():
    import phoskintime.networkmodel.run.config  # noqa: F401
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.model.params import unpack_params

    root = Path(sys.argv[1]); rows = []
    for b in sys.argv[2].split(","):
        for v in ("data", "rest", "fitr0"):
            run = root / f"{b}_{v}"
            P.set_mode_from_run(run)
            prob = load_problem(run)
            th = np.asarray(prob.theta_hat[: prob.n_model], dtype=float)
            prob.sys.update(**unpack_params(th, prob.slices))
            s = prob.sys
            y0 = np.asarray(s.y0(), float)
            yss = np.asarray(s.steady_state_y0(), float)
            for i, g in enumerate(s.idx.proteins):
                k = int(s.idx.offset_y[i])  # the mRNA, first state of the protein's block
                rows.append({"run": b, "variant": v, "gene": g, "R0_used": y0[k], "R_steady_at_theta_hat": yss[k],
                             "ratio_R0_over_steady": y0[k] / yss[k] if yss[k] else np.nan, "unit": "dimensionless (model amount)"})
    pd.DataFrame(rows).to_csv(sys.stdout, index=False, header=sys.argv[3:] == ["header"], float_format="%.6g")


if __name__ == "__main__":
    main()

"""``phoskintime simulate``: experiments on a fitted model from the command line (see ``phoskintime.networkmodel.sim``).

::

    phoskintime simulate run --model <run|bundle|omex|xml> --preset d5 --out d5.pke.zip
    phoskintime simulate run --model <run> --preset inhibit --target ABL2 --fraction 0.9 --draws <run> --out x.pke.zip
    phoskintime simulate run --model <bundle> --spec experiments.json --out results/
    phoskintime simulate show d5.pke.zip
    phoskintime simulate web --model <run> --out browser/ [--check]
    phoskintime simulate conformance
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PRESETS = ("timecourse", "d5", "knockout", "inhibit", "knockdown", "dose_response", "pulse")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="phoskintime simulate", description="Experiments on a fitted model.")
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run experiments and write an experiment bundle")
    run.add_argument("--model", required=True, help="run folder, run bundle, COMBINE archive or SBML file")
    what = run.add_mutually_exclusive_group(required=True)
    what.add_argument("--preset", choices=PRESETS)
    what.add_argument("--spec", type=Path, help="experiment spec JSON (one experiment or a list)")
    run.add_argument("--target", help="kinase or gene of the preset")
    run.add_argument("--fraction", type=float, default=0.5, help="inhibition or knockdown fraction")
    run.add_argument("--t-off", type=float, help="pulse (required): minutes after which the stimulus is withdrawn")
    run.add_argument("--tau", type=float, help="pulse (required): relaxation time constant (min)")
    run.add_argument("--times", help="comma-separated output times in minutes (default: the run's observed times)")
    run.add_argument("--draws", type=Path, help="run folder whose posterior draws give bands")
    run.add_argument("--source", choices=("laplace", "mcmc"), default="laplace")
    run.add_argument("--protein", help="mcmc: the protein job (default: the network job)")
    run.add_argument("--n-draws", type=int, default=200)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, required=True, help="experiment bundle: a folder or <name>.pke.zip")
    run.add_argument("--write-spec", type=Path, help="also write the experiments as a spec file")
    show = sub.add_parser("show", help="check an experiment bundle and summarise it")
    show.add_argument("bundle", type=Path)
    web = sub.add_parser("web", help="compile the model for the browser engine (WebAssembly)")
    web.add_argument("--model", required=True)
    web.add_argument("--out", type=Path, required=True)
    web.add_argument("--check", action="store_true", help="go/no-go: size, speed and agreement (needs Node.js)")
    conf = sub.add_parser("conformance", help="every runtime must reproduce the golden trajectories")
    conf.add_argument("--runtimes", default="roadrunner,sbmlsim,browser")
    return ap


def main(argv=None) -> int:
    """Run the command; exit code 1 when a check fails, 2 on a bad request."""
    args = _parser().parse_args(argv)
    from phoskintime.networkmodel import sim
    from phoskintime.networkmodel.sim.bundle import read_bundle, write_bundle
    from phoskintime.networkmodel.sim.model import ModelError

    try:
        if args.command == "run":
            model = sim.load(args.model)
            if args.spec:
                experiments = sim.read_spec(args.spec)
            else:
                kw = {"target": args.target, "fraction": args.fraction, "t_off": args.t_off, "tau": args.tau}
                if args.times:
                    kw["times"] = [float(t) for t in args.times.split(",")]
                experiments = sim.preset(args.preset, model, **kw)
            draws = None
            if args.draws:
                draws = sim.load_draws(args.draws, args.source, n=args.n_draws, seed=args.seed, protein=args.protein)
            result = sim.simulate(model, experiments, draws=draws)
            out = write_bundle(result, args.out)
            if args.write_spec:
                sim.write_spec(list(experiments), args.write_spec)
            print(f"{len(result.trajectories['scenario'].unique())} scenarios"
                  + (f", bands over {result.draws['n']} {result.draws['source']} draws" if result.draws else "")
                  + f": {out}")
        elif args.command == "show":
            b = read_bundle(args.bundle)
            man = b["manifest"]
            print(json.dumps({k: man[k] for k in ("format", "created_utc", "lineage", "engine", "draws", "scenarios")},
                             indent=2))
        elif args.command == "web":
            from phoskintime.networkmodel.sim.web import compile_web, go_no_go

            out = compile_web(args.model, args.out)
            print(f"browser engine written to {out}")
            if args.check:
                report = go_no_go(args.model)
                (out / "go_no_go.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(report, indent=2))
                return 0 if report["go"] else 1
        else:
            from phoskintime.networkmodel.sim.conformance import run as conformance

            r = conformance(runtimes=tuple(args.runtimes.split(",")))
            print(r.to_string(index=False))
            return 1 if (r["ok"] == False).any() else 0  # noqa: E712 - None marks a skipped runtime
    except (ModelError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

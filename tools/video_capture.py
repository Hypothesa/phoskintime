"""Run the commands of the video's script and command-line segments for real and save their output as the page
specification of tools/video_terminal.cjs. Maintainer tool; see tools/record_app_video.cjs for the whole recipe.

    python3 tools/video_capture.py <work folder> [--profiles <app run folder>/analysis/profiles/milestone_profiles.md]

The commands run from the repository root (``pixi run --frozen``, shown as ``pixi run``) on the synthetic example
(invented curves) in <work folder>/demo. In what is shown, that folder is ~/phoskintime-demo, the repository
~/phoskintime and the app's workspace ~/phoskintime-app; long stretches of log lines are replaced by a note that says
how many are not shown. Nothing else of the output is changed.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSI = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")
SCRIPT = "docs/assets/video/example_library.py"


def environment(columns):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PIXI_") and k not in ("PYTHONPATH", "CONDA_PREFIX")}
    env.update(LANG="C.UTF-8", LC_ALL="C.UTF-8", LANGUAGE="en", COLUMNS=str(columns))
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("--profiles", type=Path, help="milestone_profiles.md written by the app's profiles analysis")
    args = ap.parse_args()
    work = args.work.resolve()
    demo = work / "demo"
    shutil.rmtree(demo, ignore_errors=True)
    demo.mkdir(parents=True)
    hidden = [(str(demo), "~/phoskintime-demo"), (str(work / "phoskintime-app"), "~/phoskintime-app"),
              (str(ROOT), "~/phoskintime"), (str(Path.home()), "~")]

    def shown(text):
        for real, name in hidden:  # also where a long path is wrapped over several lines
            text = re.sub(r"\n?".join(map(re.escape, real)), name, text)
        return text

    def elide(text, keep_head, keep_tail):
        lines = [re.sub(r" {3,}(?=(\x1B\[[0-9;]*m)*⏱)", "  ", ln.split("\r")[-1].rstrip())
                 for ln in text.rstrip("\n").split("\n")]
        out, run = [], []

        def flush():
            if len(run) > keep_head + keep_tail + 1:
                out.extend(run[:keep_head])
                out.append(f"\x1b[90m[... {len(run) - keep_head - keep_tail} log lines not shown ...]\x1b[0m")
                out.extend(run[len(run) - keep_tail:])
            else:
                out.extend(run)
            run.clear()

        for ln in lines:
            plain = ANSI.sub("", ln)
            if re.match(r"\d{4}-\d\d-\d\d ", plain) or "⏱" in plain:
                run.append(ln)
            else:
                flush()
                out.append(ln)
        flush()
        return "\n".join(out)

    def command(argv, caption, *, head=2, tail=2, columns=400, hold=4.0, clear=True, last=None):
        real = [str(a) for a in argv]
        cmd = ["pixi", "run", "--frozen", *real[2:]] if real[:2] == ["pixi", "run"] else real
        print("running:", " ".join(real), flush=True)
        start = time.time()
        p = subprocess.run(cmd, cwd=ROOT, env=environment(columns), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors="replace")
        seconds = time.time() - start
        if p.returncode:
            print(p.stdout[-4000:])
            sys.exit(f"command failed with exit code {p.returncode}")
        (demo / f"output_{len(list(demo.glob('output_*')))}.txt").write_text(p.stdout)
        text = p.stdout
        if last:  # only the end of a long output
            lines = text.rstrip("\n").split("\n")
            if len(lines) > last:
                text = "\n".join([lines[0], f"\x1b[90m[... {len(lines) - last - 1} lines not shown ...]\x1b[0m",
                                  *lines[-last:]])
        return {"cmd": shown(" ".join(real)), "output": shown(elide(text, head, tail)), "seconds": round(seconds, 1),
                "caption": caption, "hold": hold, "clear": clear}

    lib, cli = demo / "library", demo / "cli"
    conf, results = cli / "config.toml", cli / "results"
    pkt = ["pixi", "run", "phoskintime"]
    script = [command(["pixi", "run", "python", SCRIPT, lib],
                      "The script runs: validate, one fit (sbmlsim), its tables, then the experiments",
                      head=2, tail=1, hold=11.0)]
    commands = [
        command([*pkt, "--help"], "Use 3 · The command line: the same code on the same files", columns=108, hold=5),
        command([*pkt, "example", cli, "--n-starts", "2"], "A synthetic example project (invented curves)", hold=2.5),
        command([*pkt, "validate", "--conf", conf], "What a run would read, checked without fitting", hold=3.5,
                clear=False),
        command([*pkt, "run", "--conf", conf], "One network-model run: the fit in sbmlsim, then the run bundle",
                head=4, tail=4, hold=5, last=22),
        command([*pkt, "bundle", "verify", results / "results.pkt.zip"], "The run bundle, checked against the contract",
                hold=3, last=14),
        command([*pkt, "simulate", "run", "--model", results, "--preset", "knockdown", "--target", "T1",
                 "--out", cli / "knockdown_T1.pke.zip"],
                "In-silico experiments in sbmlsim: halve the transcription of the gene T1", hold=3),
        command([*pkt, "simulate", "run", "--model", results, "--preset", "d5", "--out", cli / "d5.pke.zip"],
                "Preset d5: every kinase inhibited to 50 % and every gene's transcription halved", hold=3, clear=False),
        command([*pkt, "simulate", "run", "--model", results, "--preset", "pulse", "--target", "K1", "--t-off", "30",
                 "--out", cli / "pulse_K1.pke.zip", "--write-spec", cli / "pulse_K1.json"],
                "Withdraw the stimulus of K1 after 30 min, and keep the experiment as a spec file", hold=3),
        command(["cat", cli / "pulse_K1.json"], "The experiment specification (JSON): edit it and pass it as --spec",
                hold=4.5),
        command([*pkt, "simulate", "show", cli / "d5.pke.zip"],
                "The experiment bundle records its lineage: model and spec hashes, engine, tolerances", hold=6),
        command([*pkt, "analyze", "summary", "--runs", f"cli={results}", "--out", cli / "summary"],
                "Post-run analyses (phoskintime analyze): one summary row per run", hold=5),
    ]
    if args.profiles:
        commands.append(command(["cat", args.profiles.resolve()],
                                "Profile likelihoods of the app's run (analysis profiles): identifiability counts",
                                hold=7))

    pages = [
        {"segment": "intro", "type": "card", "seconds": 7, "title": "PhosKinTime in three ways",
         "lines": ["1 · the app in the browser   2 · a Python script   3 · the command line",
                   "In-silico experiments and the fit run in sbmlsim.",
                   "Synthetic example only: the curves are invented, so no fit or prediction here means anything."]},
        {"segment": "python", "type": "card", "seconds": 3.5, "title": "Use 2 · A Python script",
         "lines": ["phoskintime.networkmodel.run.api and phoskintime.networkmodel.sim"]},
        {"segment": "python", "type": "code", "title": SCRIPT, "seconds": 22,
         "text": (ROOT / SCRIPT).read_text(),
         "caption": "Write the example, validate, fit, read the tables, load the SBML model and run experiments"},
        {"segment": "python", "type": "terminal", "title": "Python script", "commands": script},
        {"segment": "python", "type": "image", "seconds": 11,
         "src": str(lib / "experiments.png"), "title": "~/phoskintime-demo/library/experiments.png",
         "caption": "The figure the script wrote: phosphorylated B (Y_4) under interventions and K1 dose response"},
        {"segment": "cli", "type": "card", "seconds": 3.5, "title": "Use 3 · The command line",
         "lines": ["pixi run phoskintime ..."]},
        {"segment": "cli", "type": "terminal", "title": "Command line", "commands": commands},
        {"segment": "outro", "type": "card", "seconds": 7, "title": "One config.toml, one run folder",
         "lines": ["App, library and command line run the same code on the same files.",
                   "Documentation: App, Library, Command line, In-silico experiments.",
                   "Synthetic example: invented curves, not data."]},
    ]
    spec = json.dumps({"pages": pages}, indent=1)
    visible = re.sub(r'"src": "[^"]*"', "", spec)
    for bad in (str(Path.home()), "/tmp/", Path.home().name):
        if bad in visible:
            at = visible.index(bad)
            sys.exit(f"a private path would be shown: ...{visible[max(0, at - 200):at + 80]}...")
    (work / "pages.json").write_text(spec)
    print("wrote", work / "pages.json")


if __name__ == "__main__":
    main()

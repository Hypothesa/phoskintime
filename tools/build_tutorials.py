#!/usr/bin/env python3
"""Execute the tutorial notebooks and render them as documentation pages (run by ``pixi run -e docs docs-build``).

Every ``notebooks/NN_*.ipynb`` is executed and written to ``docs/tutorials/NN_*.md`` with its outputs and figures,
next to the executed notebook for download, plus ``docs/tutorials/index.md``. A tutorial page hides the left navigation
and the right table of contents (``FRONT_MATTER``); the overview keeps the normal layout. A notebook that raises stops
the build.
``docs/tutorials/`` is generated: it is not tracked.

Notebooks run in parallel (``--jobs``, one kernel per worker process), and an executed notebook is cached in
``.tutorials_cache/`` (git-ignored) under a key of the notebook, the library code and this builder: a later build
re-executes only what changed (``--no-cache`` executes everything).

Unlike KinOpt's and TFOpt's builders, the notebooks run in the repository itself (working folder ``notebooks/``),
not in a temporary copy: a network-model run records the git commit of its code, and the run bundle needs it. The
notebooks write only into temporary folders of their own (the synthetic example project), never into the repository.

Usage:
    pixi run -e docs python tools/build_tutorials.py [--jobs N] [--no-cache] [--timeout SECONDS] [--only NN]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
OUT = ROOT / "docs" / "tutorials"
SOURCE_URL = "https://github.com/bibymaths/phoskintime/blob/develop/notebooks"
#: front matter of a tutorial page: no left navigation and no right table of contents (the overview, index.md, keeps
#: the normal layout); docs/js/tutorial-links.js opens every link to a tutorial page in a new browser tab
FRONT_MATTER = "---\nhide:\n  - navigation\n  - toc\n---\n\n"


def notebooks() -> list:
    """The tutorial notebooks, in order (``notebooks/NN_*.ipynb``)."""
    return sorted(p for p in NOTEBOOKS.glob("[0-9][0-9]_*.ipynb"))


def _title(nb) -> str:
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            m = re.search(r"^#\s+(.+)$", cell.source, re.M)
            if m:
                return m.group(1).strip()
    return "Tutorial"


CACHE = ROOT / ".tutorials_cache"


def cache_key(path: Path) -> str:
    """Key of an executed notebook: sha256 over the notebook file, the library code (``code_fingerprint``: every
    Python file of the phoskintime package) and this builder.

    Any change to one of them re-executes the notebook.
    """
    import hashlib

    from phoskintime.common.results import code_fingerprint

    h = hashlib.sha256()
    for part in (path.read_bytes(), code_fingerprint().encode(), Path(__file__).read_bytes()):
        h.update(hashlib.sha256(part).digest())
    return h.hexdigest()[:20]


def _execute(path_str: str, out_str: str, timeout: int) -> tuple[str, float]:
    """Execute one notebook from a fresh kernel and write it (with outputs) to ``out_str``; runs in a worker process."""
    import time

    import nbformat
    from nbclient import NotebookClient

    t0 = time.time()
    nb = nbformat.read(path_str, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
    tmp = Path(out_str + ".partial")
    nbformat.write(nb, tmp)
    tmp.replace(out_str)
    return path_str, time.time() - t0


def main(argv=None) -> int:
    import nbformat
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from nbconvert import MarkdownExporter

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    p.add_argument("--only", default="", help="comma-separated notebook numbers to build (default: all)")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                   help="notebooks executed in parallel (default: up to 4)")
    p.add_argument("--no-cache", action="store_true", help="execute every notebook (ignore .tutorials_cache/)")
    args = p.parse_args(argv)

    os.environ["JAX_PLATFORMS"] = "cpu"  # the kernels inherit it: no GPU probing message in the pages
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"  # plt.show() stores the figure in the page
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    # Library modules log to the default config's output_dir at import (KNOWN_ISSUES X11): give the kernels a
    # temporary example config, so those logs land in a temporary folder and never in the repository.
    sandbox = Path(tempfile.mkdtemp(prefix="phoskintime-tutorials-"))
    sys.path.insert(0, str(ROOT))
    from phoskintime.networkmodel.run.example import write_example_project
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(write_example_project(sandbox / "default-config"))
    only = {n.strip().zfill(2) for n in args.only.split(",") if n.strip()}
    selected = [nb for nb in notebooks() if not only or nb.name[:2] in only]
    if not only and OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)

    # 1) Execute the notebooks whose cached run is missing or stale, in parallel (one kernel per worker process).
    executed = {path: CACHE / f"{path.stem}-{cache_key(path)}.ipynb" for path in selected}
    todo = [path for path, cached in executed.items() if args.no_cache or not cached.is_file()]
    for path in selected:
        if path not in todo:
            print(f"cached    {path.name}", flush=True)
    if todo:
        import multiprocessing as mp

        workers = max(1, min(args.jobs, len(todo)))
        from phoskintime.common.workers import exit_with_parent

        # A worker ends when this builder dies (killed, timed out), so no orphan keeps the docs environment open.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=exit_with_parent) as pool:
            futures = {pool.submit(_execute, str(path), str(executed[path]), args.timeout): path for path in todo}
            for path in todo:
                print(f"executing {path.name}", flush=True)
            for fut in as_completed(futures):
                name, seconds = fut.result()  # a failing notebook raises here and stops the build
                print(f"done      {Path(name).name} ({seconds:.0f} s)", flush=True)
    for path in selected:  # drop stale cache entries of these notebooks
        for old in CACHE.glob(f"{path.stem}-*.ipynb"):
            if old != executed[path]:
                old.unlink()

    # 2) Render every selected notebook from its executed copy.
    exporter = MarkdownExporter()
    for path in selected:
        nb = nbformat.read(executed[path], as_version=4)
        text = _mask(nbformat.writes(nb))
        (OUT / path.name).write_text(text, encoding="utf-8")  # the executed notebook, for download
        _fence_text_outputs(nb)
        body, resources = exporter.from_notebook_node(nb, resources={"output_files_dir": f"{path.stem}_files"})
        for fname, data in resources.get("outputs", {}).items():
            (OUT / fname).parent.mkdir(parents=True, exist_ok=True)
            (OUT / fname).write_bytes(data)
        link = (f"[Download the notebook]({path.name}) (executed for this page) · "
                f"[source]({SOURCE_URL}/{path.name})\n\n")
        (OUT / f"{path.stem}.md").write_text(FRONT_MATTER + _insert_after_title(_mask(body), link),
                                             encoding="utf-8")
    index = ["# Tutorials", "",
             "Jupyter notebooks on the synthetic example project of `phoskintime example` (invented curves, not "
             "data), executed when this site is built. They follow the structure of the KinOpt and TFOpt tutorial "
             "series and say where each step takes its inputs from those tools. Each page links its notebook; in a "
             "clone, open them with the Python kernel of the `dev` environment (`pixi run -e dev jupyter lab "
             "notebooks/`), or build them all with `pixi run -e docs docs-tutorials`.", ""]
    from tutorial_tables import render  # the two tables, from notebooks/tutorials.toml

    titles = {path.stem: _title(nbformat.read(path, as_version=4)) for path in notebooks()}
    index += render(titles, {path.stem for path in notebooks() if (OUT / f"{path.stem}.md").is_file()})
    (OUT / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    shutil.rmtree(sandbox, ignore_errors=True)
    print(f"{len(selected)} tutorial(s) built in {OUT} ({len(todo)} executed, {len(selected) - len(todo)} cached)")
    return 0


def _mask(text: str) -> str:
    """Local paths in outputs: the repository as ``<repository>``, the home folder as ``~``; ANSI colour codes of the
    console log format removed."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    text = text.replace(str(ROOT), "<repository>")
    home = str(Path.home())
    return text.replace(home, "~") if home and home != "/" else text


def _fence_text_outputs(nb) -> None:
    """Render plain-text outputs (streams, and results with only text/plain) as fenced ``text`` blocks.

    nbconvert writes them as indented blocks, where a line starting with ``[`` can be read as a link reference.
    Outputs with HTML or images (tables, figures) are left as they are.
    """
    import nbformat
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        new = []
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                text = out.text
            elif out.output_type in ("execute_result", "display_data") and set(out.data) == {"text/plain"}:
                text = out.data["text/plain"]
            else:
                new.append(out)
                continue
            if not text.strip():  # a stray newline would render as an empty block
                continue
            fence = "````" if "```" in text else "```"
            new.append(nbformat.v4.new_output("display_data",
                                              data={"text/markdown": f"{fence}text\n{text.rstrip()}\n{fence}"}))
        cell.outputs = new


def _insert_after_title(body: str, text: str) -> str:
    m = re.search(r"^#\s+.+\n", body, re.M)
    return body[:m.end()] + "\n" + text + body[m.end():] if m else text + body


if __name__ == "__main__":
    sys.exit(main())

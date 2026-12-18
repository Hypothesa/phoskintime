"""The formulas of a run's model in LaTeX, for the Explorer's definitions, made by SBML2LaTeX.

SBML2LaTeX (Dräger et al. 2009, https://doi.org/10.1093/bioinformatics/btp170; https://github.com/draeger-lab/SBML2LaTeX)
writes a LaTeX report of an SBML model: every assignment rule, every kinetic law and, with
``--print-full-ode-system``, every species' rate of change as the sum of its reactions' rates. It is GPL-3.0 and
written in Java, so it is an external program here, like KinOpt and TFOpt: it is not part of PhosKinTime and not
distributed with it. ``tools/install_sbml2latex.sh`` (``pixi run install-sbml2latex``) builds it into the user's
cache; ``PHOSKINTIME_SBML2LATEX`` may point to another build of its jar. Without it, the Explorer shows the formulas as
plain text.

When the Explorer opens a run, its model is converted once, in the background (at low priority, at most two cores),
and the equations are read from the report into one JSON file per model (by the model's sha256) in
``$XDG_CACHE_HOME/phoskintime/sbml2latex/`` (default ``~/.cache``); the run folder is not written to. The page
typesets them with KaTeX (bundled in ``static/katex``): only what KaTeX cannot read is removed from them (hyperlinks,
grey boxes, labels, hyphenation hints), and the identifiers of plottable variables are marked to be clickable.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

JAR_NAME = "SBML2LaTeX-1.0-with-dependencies.jar"
ENV = "PHOSKINTIME_SBML2LATEX"
TIMEOUT_S = 1800


def cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "phoskintime" / "sbml2latex"


def jar() -> Path | None:
    """SBML2LaTeX's jar (``$PHOSKINTIME_SBML2LATEX``, else the one ``tools/install_sbml2latex.sh`` builds) and a
    Java runtime, or None."""
    path = Path(os.environ[ENV]).expanduser() if os.environ.get(ENV) else cache_dir() / JAR_NAME
    return path if path.is_file() and shutil.which("java") else None


# ------------------------------------------------------------------------------------------------- the report

def _unescape(tex_id: str) -> str:
    return tex_id.replace("\\-", "").replace("\\_", "_")


def _arg(text: str, start: int) -> tuple[str, int]:
    """The brace group starting at ``text[start] == "{"``: (its content, the index after it)."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("unbalanced braces")


def _unwrap(text: str, head: re.Pattern) -> str:
    """Replace every ``<head>{content}`` by ``content``."""
    out, pos = [], 0
    while (m := head.search(text, pos)) is not None:
        out.append(text[pos:m.start()])
        content, pos = _arg(text, m.end())
        out.append(content)
    out.append(text[pos:])
    return "".join(out)


_HYPERREF = re.compile(r"\\hyperref\[[^\]]*\]")
_COLORBOX = re.compile(r"\\colorbox\{[^}]*\}")


def _clean(body: str) -> str:
    """An equation of the report as KaTeX reads it."""
    body = re.sub(r"\\label\{[^}]*\}", "", body).replace("\\-", "")
    body = _unwrap(body, _HYPERREF)
    body = _unwrap(body, _COLORBOX)
    body = re.sub(r"\$(\\underbrace)", r"\1", body)  # the boxes' inline math: $\underbrace{..}_{v}$ -> \underbrace..
    body = re.sub(r"(\}_\{v_\{\d+\}\})\$", r"\1", body)
    return body.strip()


_SECTION = re.compile(r"\\subsection\{(Species|Reaction) \\texttt\{([^}]*)\}\}")
_RULE = re.compile(r"assignment rule for (?:parameter|species|compartment) \\texttt\{([^}]*)\}:\s*"
                   r"\\begin\{dmath\}(.*?)\\end\{dmath\}", re.S)
_DMATH = re.compile(r"\\begin\{dmath\}(.*?)\\end\{dmath\}", re.S)


def parse(tex: str) -> dict:
    """{identifier: equation} from an SBML2LaTeX report: assignment rules, kinetic laws (by reaction) and the rates
    of change of the species."""
    out = {_unescape(m.group(1)): _clean(m.group(2)) for m in _RULE.finditer(tex)}
    marks = list(_SECTION.finditer(tex))
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(tex)
        nxt = tex.find("\\section{", m.end(), end)
        part = tex[m.end():nxt if nxt != -1 else end]
        eqs = _DMATH.findall(part)
        if eqs:
            sid = _unescape(m.group(2))
            if m.group(1) == "Reaction" or sid not in out:  # a species set by a rule keeps its rule
                out[sid] = _clean(eqs[0])
    return out


_MATHTT = re.compile(r"\\mathtt\{([A-Za-z0-9\\_]+)\}")


def linked(equation: str, plottable) -> str:
    """The equation with each plottable variable as ``\\htmlData{sym=<id>}{...}`` (the page makes those clickable)."""
    def sub(m):
        vid = m.group(1).replace("\\_", "_")
        return f"\\htmlData{{sym={vid}}}{{{m.group(0)}}}" if vid in plottable else m.group(0)
    return _MATHTT.sub(sub, equation)


def convert(model_xml: Path, jar_path: Path) -> dict:
    """Run SBML2LaTeX on a model and read its equations."""
    model_xml = Path(model_xml).resolve()  # SBML2LaTeX runs in a temporary folder
    with tempfile.TemporaryDirectory(prefix="pkt-sbml2latex-") as tmp:
        tex = Path(tmp) / "model.tex"
        cmd = ["java", "-Djava.awt.headless=true", "-XX:ActiveProcessorCount=2", "-jar", str(jar_path),
               f"--sbml-input-file={model_xml}", f"--report-output-file={tex}", "--print-full-ode-system=true",
               "--check-consistency=false", "--miriam-annotation=false", "--show-predefined-units=false"]
        subprocess.run(cmd, cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_S,
                       check=True, preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None)
        if not tex.is_file():
            raise RuntimeError("SBML2LaTeX wrote no report")
        return parse(tex.read_text(encoding="utf-8", errors="replace"))


class Store:
    """The equations of the models the Explorer opened: converted in the background, one model at a time, kept in
    memory and in the cache folder by the model's sha256."""

    def __init__(self):
        self._lock = threading.Lock()
        self._eqs: dict = {}  # sha -> {id: equation}
        self._state: dict = {}  # sha -> running | ready | failed: <reason>
        self._busy = threading.Lock()

    def _file(self, sha: str) -> Path:
        return cache_dir() / f"{sha}.json"

    def start(self, model_xml: Path, sha: str) -> None:
        """Convert a model in the background unless it is done, running, or SBML2LaTeX is not installed."""
        with self._lock:
            if sha in self._state:
                return
            f = self._file(sha)
            if f.is_file():
                try:
                    self._eqs[sha] = json.loads(f.read_text())
                    self._state[sha] = "ready"
                    return
                except (OSError, ValueError):
                    pass
            jar_path = jar()
            if jar_path is None:
                return
            self._state[sha] = "running"
        threading.Thread(target=self._run, args=(Path(model_xml), sha, jar_path), daemon=True).start()

    def _run(self, model_xml: Path, sha: str, jar_path: Path) -> None:
        with self._busy:  # one conversion at a time
            try:
                eqs = convert(model_xml, jar_path)
                f = self._file(sha)
                f.parent.mkdir(parents=True, exist_ok=True)
                part = f.with_suffix(".part")
                part.write_text(json.dumps(eqs))
                part.replace(f)
                with self._lock:
                    self._eqs[sha] = eqs
                    self._state[sha] = "ready"
            except Exception as e:  # noqa: BLE001 (reported to the page)
                with self._lock:
                    self._state[sha] = f"failed: {type(e).__name__}: {e}"[:300]

    def get(self, sha: str, vid: str, plottable) -> dict:
        """{state, latex}: state ready (latex the equation, or None when the model has none for it), running,
        failed: <reason>, or unavailable (SBML2LaTeX not installed)."""
        with self._lock:
            state = self._state.get(sha)
            eqs = self._eqs.get(sha)
        if state is None:
            return {"state": "unavailable", "latex": None}
        if state != "ready":
            return {"state": state, "latex": None}
        eq = eqs.get(vid)
        return {"state": "ready", "latex": linked(eq, plottable) if eq else None}

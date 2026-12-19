"""A module run with ``python -m`` (``phoskintime export sbml`` runs ``exchange.sbml`` so) executes its
``if __name__ == "__main__":`` block where it stands: a function or class defined below it does not exist yet when
``main()`` runs, although an import of the module has it (so the unit tests do not see the NameError)."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "phoskintime"
MODULES = sorted(p for p in ROOT.rglob("*.py") if '__name__ == "__main__"' in p.read_text(encoding="utf-8"))


def _is_main_guard(node) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(ROOT.parent)))
def test_nothing_is_defined_after_the_main_block(path):
    body = ast.parse(path.read_text(encoding="utf-8")).body
    guards = [i for i, node in enumerate(body) if _is_main_guard(node)]
    if not guards:
        return
    later = [n.name for n in body[guards[-1] + 1:] if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    assert not later, f"{path.name}: {later} defined after the __main__ block; move the block to the end"

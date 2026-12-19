"""Mechanism-file variants the tests build from the shipped examples (written to a temporary folder)."""
from __future__ import annotations

from pathlib import Path

from phoskintime.networkmodel.model import mechanism as M

#: the [[parameters]] entry T3 carried up to phase 1 of the no-hardcoding run: tf_scale, read by no formula of T3
TF_SCALE_ENTRY = ('\n[[parameters]]\nid = "tf_scale"\nper = "global"\nsbml = "tf_scale"\nunit = "dimensionless"\n'
                  'tags = ["gain", "tf_gain", "nonnegative"]\nlabel = "TF gain"\n'
                  'bounds = { lower = "if_else(tf_density < 2, 0.5, 0.1)", upper = "if_else(tf_density < 2, 5.0, 2.5)" }\n')


def t3_with_unread_group(folder, name: str = "activator_repressor") -> Path:
    """The T3 example with the unread tf_scale before its Dp_i entry (a file with a group no formula reads)."""
    text = (M.MODELS_DIR / "examples" / f"{name}.toml").read_text(encoding="utf-8")
    anchor = '\n[[parameters]]\nid = "Dp_i"\n'
    assert text.count(anchor) == 1
    out = Path(folder) / f"{name}_unread.toml"
    out.write_text(text.replace(anchor, TF_SCALE_ENTRY + anchor), encoding="utf-8")
    return out

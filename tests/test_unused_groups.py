"""``model.mechanism.unused_groups``: the groups no formula reads, which the fit holds at their start values.

A group read only through ``{D_form}`` (D + the Dp of the modified sites), a ``[[crosstalk]]`` rate or a dotted
placeholder (``{tf.Kd}``) is read: holding it would leave a parameter of the model unfitted.
"""
from pathlib import Path

import pytest

from phoskintime.networkmodel.model import mechanism as M

ROOT = Path(__file__).resolve().parents[1]
#: the only file that leaves a group unread on purpose: its skeleton drops the mRNA decay, so B_i has no effect
EXPECTED = {"constant_mrna.toml": ["B_i"]}
FILES = sorted((ROOT / "models").glob("*.toml")) + sorted((ROOT / "models" / "examples").glob("*.toml"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_group_a_formula_reads_is_fitted(path):
    assert M.unused_groups(M.load(path)) == EXPECTED.get(path.name, [])


@pytest.mark.parametrize("name, group", [("methylation_chain.toml", "Dp_i"), ("primed_site.toml", "k_prime"),
                                         ("activator_repressor_n2.toml", "Kd")])
def test_groups_read_through_d_form_crosstalk_and_dotted_placeholders(name, group):
    assert group not in M.unused_groups(M.load(ROOT / "models" / "examples" / name))

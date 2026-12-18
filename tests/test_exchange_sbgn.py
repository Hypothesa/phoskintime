"""R3: SBGN-ML maps (Process Description and Activity Flow) of every model family, written with libsbgnpy and valid
under libsbgnpy's schema, specification and schematron checks."""
import pytest

pytest.importorskip("libsbgnpy")

import libsbgnpy as L  # noqa: E402

import phoskintime.networkmodel.exchange.sbml as ex  # noqa: E402
from phoskintime.networkmodel.exchange import sbgn  # noqa: E402
from tests.test_export_petab import Sys  # noqa: E402


def _plan(model):
    s = Sys(model)
    return ex.make_plan(s, s.p, model_code=model)


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_maps_are_written_and_valid(model, tmp_path):
    plan = _plan(model)
    res = sbgn.write_sbgn(plan, tmp_path, stem=f"m{model}")
    assert res["errors"] == []
    assert [p.split("/")[-1] for p in res["files"]] == [f"m{model}_pd.sbgn", f"m{model}_af.sbgn"]
    for path in res["files"]:
        assert L.validate_xsd(path) == []
        assert [i for i in L.validate_schematron(path) if i.severity == "error"] == []


@pytest.mark.parametrize("model", [0, 1, 2, 4])
def test_pd_counts_follow_the_plan(model, tmp_path):
    plan = _plan(model)
    sbgn.write_sbgn(plan, tmp_path)
    mp = L.read_sbgn_from_file(tmp_path / "model_pd.sbgn").map[0]
    by_class = {}
    for g in mp.glyph:
        by_class.setdefault(g.class_value, []).append(g)
    n_epn = sum(len(by_class.get(c, [])) for c in (L.GlyphClass.MACROMOLECULE, L.GlyphClass.NUCLEIC_ACID_FEATURE))
    assert n_epn == len(plan.species)
    assert len(by_class[L.GlyphClass.PROCESS]) == len(plan.reactions)
    no_in = sum(not r.reactants for r in plan.reactions)
    no_out = sum(not r.products for r in plan.reactions)
    assert len(by_class[L.GlyphClass.SOURCE_AND_SINK]) == no_in + no_out
    arcs = {}
    for a in mp.arc:
        arcs.setdefault(a.class_value, 0)
        arcs[a.class_value] += 1
    assert arcs[L.ArcClass.CONSUMPTION] == sum(max(1, len(r.reactants)) for r in plan.reactions)
    assert arcs[L.ArcClass.PRODUCTION] == sum(max(1, len(r.products)) for r in plan.reactions)
    n_mod = sum(len(r.modifiers) for r in plan.reactions)
    assert n_mod == sum(v for k, v in arcs.items() if k not in (L.ArcClass.CONSUMPTION, L.ArcClass.PRODUCTION))
    # the kinase drives catalyse the phosphorylations; the repressing TF edge (MAPK1 <- EGFR, weight -0.2) inhibits
    assert arcs[L.ArcClass.CATALYSIS] == sum(len(r.modifiers) for r in plan.reactions if "phosphorylation" in r.id
                                             and "dephosphorylation" not in r.id)
    assert arcs[L.ArcClass.INHIBITION] == 1 and arcs[L.ArcClass.STIMULATION] == 1


def test_state_variables_mark_the_modified_sites(tmp_path):
    for model, species, expected in ((0, "X_EGFR_Y_1172", {"Y_1172": "P"}),
                                     (1, "X_EGFR_Y_1172", {"T_693": "P", "Y_1172": "P"}),
                                     (2, "M_EGFR_2", {"T_693": "", "Y_1172": "P"})):
        plan = _plan(model)
        mp = sbgn.pd_map(plan)
        gid = f"glyph_{list(plan.species).index(species)}"
        g = next(g for g in mp.glyph if g.id == gid)
        assert {sv.state.variable: sv.state.value for sv in g.glyph
                if sv.class_value == L.GlyphClass.STATE_VARIABLE} == expected


def test_af_influences_carry_the_weight_signs(tmp_path):
    plan = _plan(0)
    mp = sbgn.af_map(plan)
    assert {g.class_value for g in mp.glyph} == {L.GlyphClass.BIOLOGICAL_ACTIVITY}
    assert len(mp.glyph) == len(plan.kinases) + len(plan.genes) + sum(map(len, plan.sites.values()))
    classes = [a.class_value for a in mp.arc]
    # 4 kinase -> site edges (W) and 2 TF edges, one of them repressing
    assert classes.count(L.ArcClass.POSITIVE_INFLUENCE) == 5
    assert classes.count(L.ArcClass.NEGATIVE_INFLUENCE) == 1


def test_validation_reports_a_broken_map(tmp_path):
    """The checks are live: a process without its ports breaks the PD schematron rules."""
    mp = sbgn.pd_map(_plan(0))
    for g in mp.glyph:
        if g.class_value == L.GlyphClass.PROCESS:
            g.port = []
    path = tmp_path / "broken.sbgn"
    L.write_sbgn_to_file(L.Sbgn(map=[mp]), path)
    assert sbgn.validate_map(path)["errors"]


def test_a_zero_weight_tf_edge_is_modulation_not_inhibition(tmp_path):
    """V46: a TF whose fitted weight is exactly 0 has no direction, so it is drawn as modulation.

    The class rule was ``stimulation if w > 0 else inhibition``, so an exact zero fell to inhibition -- 28 such
    transcription arcs on the TNBC M0 distributive model. A zero weight removes the edge; it does not repress.
    The fixture's own repressing edge (MAPK1 <- EGFR, weight -0.2) is what the other tests pin, so every TF input
    is zeroed here, not just one gene's.
    """
    plan = _plan(0)
    tf_inputs = [k for k in plan.assignments if k.startswith("TFinput_")]
    assert tf_inputs, sorted(plan.assignments)[:5]
    for key in tf_inputs:
        drivers = sbgn._terms(plan.assignments[key])
        assert drivers, (key, plan.assignments[key])
        plan.assignments[key] = " + ".join(f"(0) * {d}" for d in drivers)

    classes = [a.class_value for a in sbgn.pd_map(plan).arc]
    assert L.ArcClass.MODULATION in classes, "a zero-weight transcription modifier must be modulation"
    assert classes.count(L.ArcClass.INHIBITION) == 0, "no arc may be inhibition when every TF weight is zero"

    af_classes = [a.class_value for a in sbgn.af_map(plan).arc]
    assert L.ArcClass.UNKNOWN_INFLUENCE in af_classes
    assert af_classes.count(L.ArcClass.NEGATIVE_INFLUENCE) == 0

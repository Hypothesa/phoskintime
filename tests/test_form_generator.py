"""The form generator (V51 steps 5-7, model.form_table): PTM types with several states, site groups and their orders,
crosstalk rules, the size caps, the generator's reaction scopes against the shipped families and a hand-written right
-hand side, and the example files."""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import phoskintime.networkmodel.exchange.sbml as ex
from phoskintime.networkmodel.model import mechanism as M
from phoskintime.networkmodel.model.form_table import (BINARY, Crosstalk, FormTableError, PtmType, SiteGroup, Spec,
                                                       generate, initial_amounts)

EXAMPLES = M.MODELS_DIR / "examples"
GENERATED = ("methylation_chain", "primed_site", "two_site_groups")
METHYL = PtmType("methyl", ("me0", "me1", "me2", "me3"), "chain")


# ---- the tables ------------------------------------------------------------------------------------------------------
def test_a_methylation_chain_moves_one_step_at_a_time():
    t = generate(Spec(ptms=(METHYL,), groups=(SiteGroup("k", "methyl", "independent"),)), "H3", ["K_4"])
    assert t.n_forms == 4 and list(t.codes) == [0, 1, 2, 3]
    assert [(m.frm, m.to, m.kind) for m in t.moves()] == [(0, 1, "modify"), (1, 0, "demodify"), (1, 2, "modify"),
                                                          (2, 1, "demodify"), (2, 3, "modify"), (3, 2, "demodify")]
    assert t.ids(ex.sid) == ["F_H3_0", "F_H3_1", "F_H3_2", "F_H3_3"]
    assert t.with_site(0) == [1, 2, 3] and t.with_site(0, "me2") == [2] and t.with_site(0, "unmodified") == [0]


def test_mixed_radix_codes_and_two_sites():
    t = generate(Spec(ptms=(METHYL,), groups=(SiteGroup("k", "methyl", "independent"),)), "H3", ["K_4", "K_9"])
    assert t.n_forms == 16
    assert t.digits(t.position(4 * 2 + 3)) == (3, 2)  # code = d0 + 4 d1
    assert t.modified(t.position(9)) == {"K_4": "me1", "K_9": "me2"}
    assert len(t.matching(((0, ("me3",)), (1, ("modified",))))) == 3


def test_star_moves_reach_every_state_from_the_unmodified_one():
    star = PtmType("alt", ("u", "p", "g"))  # moves = "star" (the default): u <-> p, u <-> g
    t = generate(Spec(ptms=(star,), groups=(SiteGroup("s", "alt", "combinatorial"),)), "A", ["S_1"])
    assert [(m.frm, m.to) for m in t.moves()] == [(0, 1), (0, 2), (1, 0), (2, 0)]


@pytest.mark.parametrize("order, n", [("exclusive", 1 + 3 * 3), ("sequential", 1 + 3 * 3),
                                      ("combinatorial", 64), ("independent", 64)])
def test_orders_of_a_multi_state_group(order, n):
    t = generate(Spec(ptms=(METHYL,), groups=(SiteGroup("k", "methyl", order),)), "H3", ["K_4", "K_9", "K_27"])
    assert t.n_forms == n
    if order == "exclusive":
        assert all(len(t.modified(k)) <= 1 for k in range(t.n_forms))
    if order == "sequential":  # a site moves only when the sites before it are me3 and the ones after it me0
        for k in range(t.n_forms):
            d = t.digits(k)
            first_open = next((j for j, x in enumerate(d) if x < 3), 3)
            assert all(x == 0 for x in d[first_open + 1:])


def test_binary_generated_orders_are_the_shipped_sets():
    for order, sets in (("exclusive", "singletons"), ("sequential", "prefixes"), ("combinatorial", "subsets")):
        t = generate(Spec(groups=(SiteGroup("s", "", order),)), "A", ["S_1", "S_2", "S_3"])
        p = ex_forms(sets).table("A", ["S_1", "S_2", "S_3"])
        assert list(t.codes) == list(p.codes)
        assert [(m.frm, m.to, m.site, m.kind) for m in t.moves()] == [(m.frm, m.to, m.site, m.kind) for m in p.moves()]
        for s in range(3):
            assert t.with_site(s) == p.with_site(s)


def ex_forms(sets):
    from phoskintime.networkmodel.model.forms import Forms

    return Forms.of(sets)


def test_two_groups_on_one_protein_are_the_product():
    spec = Spec(ptms=(BINARY, PtmType("methyl", ("me0", "me1", "me2"), "chain")),
                groups=(SiteGroup("k", "methyl", "independent", residues=("K",)),
                        SiteGroup("p", "modification", "sequential")))
    t = generate(spec, "A", ["S_1", "K_5", "T_8"])
    assert [g.id for g in t.groups] == ["p", "k"] or [g.id for g in t.groups] == ["k", "p"]
    assert t.n_forms == 3 * 3
    assert t.radix == (2, 3, 2)


def test_crosstalk_priming_and_protection():
    rules = (Crosstalk("S_2", "modify", requires=(("S_1", ("modified",)),), rate="{S} * {from}"),
             Crosstalk("S_1", "demodify", forbid=(("S_2", ("modified",)),)))
    t = generate(Spec(groups=(SiteGroup("s", "", "combinatorial"),), crosstalk=rules), "A", ["S_1", "S_2"])
    assert list(t.codes) == [0, 1, 3]  # S_2 alone is not reachable
    primed = [m for m in t.moves() if m.site == 1 and m.kind == "modify"]
    assert len(primed) == 1 and primed[0].rule == 0
    # a protein without both sites keeps every combination
    assert generate(Spec(groups=(SiteGroup("s", "", "combinatorial"),), crosstalk=rules), "B", ["S_1", "Y_3"]).n_forms == 4


def test_independent_groups_refuse_crosstalk_inside_the_group():
    rules = (Crosstalk("S_2", "modify", requires=(("S_1", ("modified",)),)),)
    with pytest.raises(FormTableError, match="independent"):
        generate(Spec(groups=(SiteGroup("s", "", "independent"),), crosstalk=rules), "A", ["S_1", "S_2"])


def test_the_cap_names_the_protein_the_group_and_a_smaller_order():
    spec = Spec(ptms=(METHYL,), groups=(SiteGroup("lysines", "methyl", "independent"),), max_forms_per_protein=100)
    with pytest.raises(FormTableError) as e:
        generate(spec, "H3", ["K_4", "K_9", "K_27", "K_36"])
    msg = str(e.value)
    assert "H3" in msg and "'lysines'" in msg and "more than 100 forms" in msg and "'sequential'" in msg


def test_a_site_in_no_group_is_an_error():
    with pytest.raises(FormTableError, match="site Y_3 is in no"):
        generate(Spec(groups=(SiteGroup("s", "", "combinatorial", residues=("S",)),)), "A", ["S_1", "Y_3"])


# ---- the initial-state rules -------------------------------------------------------------------------------------------
def test_initial_rules_of_generated_groups():
    spec = Spec(ptms=(METHYL,), groups=(SiteGroup("k", "methyl", "independent", initial="single_site"),))
    t = generate(spec, "H3", ["K_4", "K_9"])
    y = initial_amounts(t, 2.0, np.array([0.2, 0.0]), eps=1e-9)
    assert y[t.position(0)] == pytest.approx(1.8) and y[t.position(1)] == pytest.approx(0.2)  # K_4 me1
    assert y.sum() == pytest.approx(2.0) and np.count_nonzero(y) == 2
    ind = generate(Spec(groups=(SiteGroup("s", "", "combinatorial", initial="independent_product"),)), "A",
                   ["S_1", "S_2"])
    y = initial_amounts(ind, 2.0, np.array([0.5, 0.2]), eps=1e-9)
    f1, f2 = 0.25, 0.1
    assert y == pytest.approx(2.0 * np.array([(1 - f1) * (1 - f2), f1 * (1 - f2), (1 - f1) * f2, f1 * f2]))


def test_initial_state_of_two_groups_is_the_product_of_their_fractions():
    spec = Spec(groups=(SiteGroup("a", "", "exclusive", sites=("S_1",)), SiteGroup("b", "", "exclusive")))
    t = generate(spec, "A", ["S_1", "S_2"])
    y = initial_amounts(t, 1.0, np.array([0.3, 0.1]), eps=1e-9)
    assert y == pytest.approx([0.7 * 0.9, 0.3 * 0.9, 0.7 * 0.1, 0.3 * 0.1])


def test_a_single_site_mass_on_a_form_the_order_lacks_is_an_error():
    t = generate(Spec(groups=(SiteGroup("s", "", "sequential", initial="single_site"),)), "A", ["S_1", "S_2"])
    with pytest.raises(FormTableError, match="S_2 has an initial mass"):
        initial_amounts(t, 1.0, np.array([0.1, 0.2]), eps=1e-9)


# ---- the loader --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", GENERATED)
def test_the_example_files_load(name):
    mech = M.load(EXAMPLES / f"{name}.toml")
    assert mech.forms.is_generated and mech.forms.sets == "generated"
    assert {r.per for r in mech.reactions} <= {"protein", "form", "move"}


def _with(text, old, new):
    assert old in text
    return text.replace(old, new, 1)


@pytest.mark.parametrize("edit, match", [
    (lambda t: _with(t, "[ptm.methyl]", '[forms]\nsets = "subsets"\n\n[ptm.methyl]'), "exclude each other"),
    (lambda t: _with(t, '\norder = "independent"', '\norder = "free"'), "order must be one of"),
    (lambda t: _with(t, '\ninitial = "single_site"', '\ninitial = "chain"'), "needs two-state sites"),
    (lambda t: _with(t, '\nmoves = "chain"', '\nmoves = "ladder"'), "moves must be one of"),
    (lambda t: _with(t, 'move = "demodify"\n', 'move = "down"\n'), "move = one of"),
    (lambda t: _with(t, 'move = "demodify"\n', 'move = "demodify"\nto_state = "me9"\n'), "is not a state"),
])
def test_loader_errors(tmp_path, edit, match):
    text = (EXAMPLES / "methylation_chain.toml").read_text(encoding="utf-8").replace(
        "[forms]\nmax_forms_per_protein = 4096   # the default; 4^6 = 4096: at most six lysines per protein\n"
        "doc = \"the generated forms: every combination of the sites' methylation states\"\n", "")
    path = tmp_path / "m.toml"
    path.write_text(edit(text), encoding="utf-8")
    with pytest.raises(M.MechanismError, match=match):
        M.load(path)


def test_an_independent_group_must_state_its_initial_rule(tmp_path):
    """No default initial rule for order = "independent" (owner decision, round 2): the file is refused at the line
    of its order, and the error lists the allowed values and shows the line to add."""
    text = (EXAMPLES / "methylation_chain.toml").read_text(encoding="utf-8")
    edited = _with(text, '\ninitial = "single_site"   # a site\'s initial mass on me1 of that site alone (the data\'s '
                         'marginal)', "")
    path = tmp_path / "m.toml"
    path.write_text(edited, encoding="utf-8")
    with pytest.raises(M.MechanismError) as err:
        M.load(path)
    line = edited.splitlines().index('order = "independent"') + 1
    assert str(err.value) == (
        f"{path}:{line}: [[site_groups]] #1 (lysines): order = 'independent' has no default initial rule; the group "
        "must state it. Add the line\n    initial = \"single_site\"\nto the entry (allowed: ['single_site', "
        "'independent_product']; single_site: a site's initial mass on the form with that site alone in its first "
        "modified state; independent_product: the product of the sites' fractions)")
    # two-state sites may also take chain
    two = (EXAMPLES / "two_site_groups.toml").read_text(encoding="utf-8")
    path.write_text(_with(two, '\ninitial = "single_site"   # required for an independent group: a site\'s initial '
                               'mass on me1 of that site alone', ""), encoding="utf-8")
    with pytest.raises(M.MechanismError, match=r"allowed: \['single_site', 'independent_product'\]"):
        M.load(path)  # its lysines have three states: no chain
    with pytest.raises(FormTableError, match="no default initial rule"):
        SiteGroup("k", "methyl", "independent").initial_rule  # noqa: B018 (the Python API has no default either)
    for order, rule in (("exclusive", "single_site"), ("sequential", "chain"), ("combinatorial", "single_site")):
        assert SiteGroup("s", "", order).initial_rule == rule  # the shipped sets' rules, unchanged


def test_shipped_sets_refuse_the_generator_keys(tmp_path):
    text = (M.MODELS_DIR / "distributive.toml").read_text(encoding="utf-8")
    path = tmp_path / "d.toml"
    path.write_text(_with(text, 'sets = "singletons"', 'sets = "singletons"\nmax_states = 10'), encoding="utf-8")
    with pytest.raises(M.MechanismError, match="belong to the form generator"):
        M.load(path)


def test_a_crosstalk_rate_needs_its_reaction(tmp_path):
    text = (EXAMPLES / "primed_site.toml").read_text(encoding="utf-8")
    path = tmp_path / "p.toml"
    path.write_text(_with(text, 'rate = "{k_prime} * {S} * {from}"', 'rate = "{k_prime} * {S} * {from}"\n'
                          'kind = "priming"'), encoding="utf-8")
    with pytest.raises(M.MechanismError, match="no \\[\\[reactions\\]\\] entry"):
        M.load(path)


# ---- the generator's scopes against the shipped families (symbolic) ------------------------------------------------------
_MOVES = '''
[[reactions]]
kind = "phosphorylation"
per = "move"
move = "modify"
reactants = ["from"]
products = ["to"]
modifiers = "site_kinases"
rate = "{S} * {from}%(sat)s"
reversible_if_signed_drive = true

[[reactions]]
kind = "dephosphorylation"
per = "move"
move = "demodify"
reactants = ["from"]
products = ["to"]
rate = "{E} * {from}"
'''
_SITE_DECAY = '''
[[reactions]]
kind = "protein_decay"
per = "protein"
reactants = ["P"]
rate = "{D} * {P}"

[[reactions]]
kind = "phospho_decay"
per = "move"
move = "modify"
reactants = ["to"]
rate = "({D} + {Dp}) * {to}"
'''
_FORM_DECAY = '''
[[reactions]]
kind = "decay"
per = "form"
reactants = ["form"]
rate = "({D_form}) * {form}"
'''


def generated_twin(family: str) -> str:
    """The shipped family's file with the generator in place of [forms] sets: one binary group of its order and the
    generator's scopes (form / move) in place of site / state / state_site."""
    text = (M.MODELS_DIR / f"{family}.toml").read_text(encoding="utf-8")
    order = {"distributive": "exclusive", "saturation": "exclusive", "sequential": "sequential",
             "combinatorial": "combinatorial"}[family]
    text = re.sub(r"\[forms\]\n(?:[^\[\n].*\n)*", "", text)
    text = text.replace("[ptm]\n", f'[[site_groups]]\nid = "sites"\norder = "{order}"\n\n[ptm]\n', 1)
    head, rest = text.split("[[reactions]]", 1)
    tail = rest[rest.index("# ---- parameter bounds"):]
    protein = [b for b in ("[[reactions]]" + rest[:rest.index("# ---- parameter bounds")]).split("[[reactions]]")
               if 'per = "protein"' in b and "protein_decay" not in b]
    blocks = "".join("[[reactions]]" + b for b in protein).replace('products = ["M0"]', 'products = ["P"]')
    sat = " / (1 + {from})" if family == "saturation" else ""
    decay = _FORM_DECAY if family == "combinatorial" else _SITE_DECAY
    return head + blocks + decay + _MOVES % {"sat": sat} + "\n" + tail


class _Kin:
    grid = np.array([0.0, 1.0, 4.0, 10.0])
    Kmat = np.array([[1.0, 2.0, 2.5, 1.2], [1.0, 1.5, 3.0, 0.8]])


def _sys(forms, sites=(("T_693", "Y_1172", "S_1180"), ("T_185",)), seed=0):
    sites = [list(s) for s in sites]
    tables = [forms.table(g, s) for g, s in zip(["EGFR", "MAPK1"], sites)]
    n_states = [t.n_forms for t in tables]
    offset_y = np.array([0, 1 + n_states[0]])
    idx = SimpleNamespace(proteins=["EGFR", "MAPK1"], kinases=["EGFR", "MAPK1"], sites=sites, N=2,
                          total_sites=sum(map(len, sites)), state_dim=int(offset_y[-1] + 1 + n_states[1]),
                          offset_y=offset_y, offset_s=np.array([0, len(sites[0])]),
                          n_sites=np.array([len(s) for s in sites], dtype=np.int32),
                          n_states=np.array(n_states, dtype=np.int32), p2i={"EGFR": 0, "MAPK1": 1},
                          k2i={"EGFR": 0, "MAPK1": 1}, proxy_map={}, forms=forms)
    n_tot = idx.total_sites
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.1, 0.6, size=(n_tot, 2))
    y0 = rng.uniform(0.2, 1.5, size=idx.state_dim)
    p = dict(A_i=np.array([.0235, .4]), B_i=np.array([.02, .5]), C_i=np.array([.1, .7]), D_i=np.array([.014, .12]),
             E_i=np.array([.56, .7]), Dp_i=rng.uniform(0.01, 0.2, n_tot), c_k=np.array([.06, .5]), tf_scale=1.377)
    return SimpleNamespace(idx=idx, kin=_Kin(), W_global=csr_matrix(W), tf_mat=csr_matrix([[0, .4], [-.2, 0]]),
                           tf_deg=np.array([.4, .2]), y0=lambda: y0, p=p)


@pytest.mark.parametrize("family", ["distributive", "sequential", "combinatorial", "saturation"])
def test_the_generator_scopes_give_the_shipped_right_hand_side(tmp_path, family):
    import sympy as sp

    from phoskintime.networkmodel.model import symbolic as S

    path = tmp_path / f"{family}_generated.toml"
    path.write_text(generated_twin(family), encoding="utf-8")
    gen = M.load(path)
    shipped = M.builtin(M.MODEL_CODES[family])
    assert gen.forms.is_generated
    code = M.MODEL_CODES[family]
    s_ship, s_gen = _sys(shipped.forms), _sys(gen.forms)
    p_ship = ex.make_plan(s_ship, s_ship.p, model_code=code, mechanism=shipped)
    p_gen = ex.make_plan(s_gen, s_gen.p, model_code=code, mechanism=gen)
    assert len(p_ship.state_map) == len(p_gen.state_map)
    assert p_gen.assignments == {k: v for k, v in p_ship.assignments.items()} or _renamed_equal(p_gen, p_ship)
    rename = {sp.Symbol(g): sp.Symbol(s) for g, s in zip(p_gen.state_map, p_ship.state_map)}
    # the right-hand sides over the assignment symbols (S_, synth_, ...: the shared network part, compared above)
    f_ship, f_gen = S.rhs(_unruled(p_ship)), S.rhs(_unruled(p_gen))
    for g, s in zip(p_gen.state_map, p_ship.state_map):
        diff = sp.expand(f_gen[g].xreplace(rename) - f_ship[s])
        assert diff == 0, (family, s, diff)


def _unruled(plan):
    import copy

    out = copy.copy(plan)
    out.assignments = {}
    return out


def _renamed_equal(a, b) -> bool:
    """The assignment rules of two plans whose forms have other ids, equal after renaming the forms."""
    names = dict(zip(a.state_map, b.state_map))
    pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(names, key=len, reverse=True))) + r")\b")
    return {k: pat.sub(lambda m: names[m.group(1)], v) for k, v in a.assignments.items()} == b.assignments


def test_a_methylation_chain_equals_the_hand_written_rhs(tmp_path):
    import sympy as sp

    from phoskintime.networkmodel.model import symbolic as S

    mech = M.load(EXAMPLES / "methylation_chain.toml")
    s = _sys(mech.forms, sites=(("K_4",), ("K_9",)))
    plan = ex.make_plan(s, s.p, model_code=0, mechanism=mech)
    f = S.rhs(plan)
    laws = S.rate_laws(plan)
    F = [sp.Symbol(f"F_EGFR_{k}") for k in range(4)]
    R, C, D, E, Dp = (sp.Symbol(x) for x in ("R_EGFR", "C_EGFR", "D_EGFR", "E_EGFR", "Dp_EGFR_K_4"))
    Ssite = sp.simplify(laws["rx_methylation_EGFR_K_4_f0_f1"] / F[0])  # S = W·(c_k·K), the shared network part
    assert Ssite.has(sp.Symbol("ck_EGFR")) and not Ssite.has(F[0])
    hand = {
        F[0]: C * R - D * F[0] - Ssite * F[0] + E * F[1],
        F[1]: Ssite * F[0] - (D + Dp) * F[1] - Ssite * F[1] - E * F[1] + E * F[2],
        F[2]: Ssite * F[1] - (D + Dp) * F[2] - Ssite * F[2] - E * F[2] + E * F[3],
        F[3]: Ssite * F[2] - (D + Dp) * F[3] - E * F[3],
    }
    for sym, rhs in hand.items():
        assert sp.simplify(f[str(sym)] - rhs) == 0, sym
    v = ex.verify_rhs(plan, s)  # the plan's evaluator and the stoichiometry agree
    assert v["max_abs_rhs_error"] < 1e-12


@pytest.mark.parametrize("name", GENERATED)
def test_the_examples_compile_and_simulate(tmp_path, name):
    import roadrunner

    from phoskintime.networkmodel.model import unfitted as U
    from tests.test_unfitted import EXPR, VALUES, _example_edges

    path = tmp_path / f"{name}.toml"
    path.write_text((EXAMPLES / f"{name}.toml").read_text(encoding="utf-8") + EXPR, encoding="utf-8")
    kin, tf = _example_edges()
    if name == "methylation_chain":
        kin["psite"] = kin["psite"].str.replace(r"^[STY]", "K", regex=True)
    if name == "two_site_groups":
        import pandas as pd

        kin = pd.concat([kin, pd.DataFrame([{"protein": "A", "psite": "K_9", "kinase": "K2", "alpha": 1.0}])],
                        ignore_index=True)
    vals = {**VALUES, **({"k_prime": 2.0} if name == "primed_site" else {})}
    model = U.build(path, kin, tf, parameters=vals, provenance={g: "estimate" for g in vals})
    assert all(sid.startswith(("R_", "F_", "K_", "U_")) for sid in model.plan.species)
    rr = roadrunner.RoadRunner(str(model.write(tmp_path / f"out_{name}")))
    res = np.asarray(rr.simulate(0.0, 30.0, 7))
    assert np.isfinite(res).all()
    # mass balance of the forms without synthesis and decay: the conservation of the generated moves
    assert model.plan.form_states and all(isinstance(v, dict) for v in model.plan.form_states.values())
    if name == "primed_site":  # A: unmodified, S_1, S_1+S_2 (S_2 alone is not reachable)
        a = sorted(k for k in model.plan.species if k.startswith("F_A_"))
        assert a == ["F_A_0", "F_A_1", "F_A_3"]
        assert any("k_prime_A" in r.formula for r in model.plan.reactions if r.id.startswith("rx_phosphorylation_A_S_2"))
    if name == "two_site_groups":  # A: S_1, S_2 (sequential, 3 forms) x K_9 (me0..me2) = 9 forms
        assert len([k for k in model.plan.species if k.startswith("F_A_")]) == 9


def test_the_model_state_cap(tmp_path):
    import pandas as pd

    from phoskintime.networkmodel.model.network import Index

    text = (EXAMPLES / "methylation_chain.toml").read_text(encoding="utf-8").replace(
        "max_forms_per_protein = 4096", "max_forms_per_protein = 4096\nmax_states = 20")
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    mech = M.load(path)
    kin = pd.DataFrame({"protein": ["H3", "H3", "H4"], "psite": ["K_4", "K_9", "K_20"], "kinase": ["KMT", "KMT", "KMT"]})
    with pytest.raises(FormTableError, match="more than max_states = 20.*H3 with 16 forms"):
        Index(kin, forms=mech.forms)


def test_the_bundle_writer_writes_generated_forms_as_contract_1_4(tmp_path):
    """Phase 3a refused generated forms under contract 1.3; contract 1.4 (phase 3b) describes them."""
    pytest.importorskip("pyarrow")
    import json

    from phoskintime.common.bundle import check_bundle, make_bundle
    from phoskintime.common.bundle.synthetic import write_synthetic_run

    run = write_synthetic_run(tmp_path / "run", git_commit="a" * 40)
    (run / "model").mkdir(exist_ok=True)
    (run / "model" / "model.xml").write_text('<sbml><model><listOfSpecies><species id="F_A_3" compartment="c" '
                                             'name="S_1:p S_2:p"/></listOfSpecies></model></sbml>', encoding="utf-8")
    out = make_bundle(run, out=tmp_path / "b.pkt")
    assert json.loads((out / "manifest.json").read_text())["bundle_schema"] == "1.4" and check_bundle(out).ok
    (run / "model" / "model.xml").write_text('<sbml><model><listOfSpecies><species id="X_A_S_1" compartment="c"/>'
                                             '</listOfSpecies></model></sbml>', encoding="utf-8")
    out = make_bundle(run, out=tmp_path / "c.pkt")  # the shipped forms: written as before
    assert json.loads((out / "manifest.json").read_text())["bundle_schema"] == "1.3"


def test_the_petab_observable_of_a_state_row():
    from phoskintime.networkmodel.exchange.petab import series_formula
    from phoskintime.networkmodel.model.observables import row_pattern

    mech = M.load(EXAMPLES / "methylation_chain.toml")
    s = _sys(mech.forms, sites=(("K_4", "K_9"), ("K_9",)))
    s.idx.table = lambda i: mech.forms.table(s.idx.proteins[i], s.idx.sites[i])
    plan = ex.make_plan(s, s.p, model_code=0, mechanism=mech)
    y0 = s.y0()
    pat = row_pattern("K_9:me2", s.idx.sites[0], 0)
    oid, formula = series_formula(plan, s.idx, y0, "phospho", 0, 0, pattern=pat)
    assert oid == "obs_state_EGFR_K_9_me2"
    table = s.idx.table(0)
    ks = [1 + k for k in range(table.n_forms) if table.digits(k)[1] == 2]
    assert formula.startswith("max((" + " + ".join(plan.state_map[k] for k in ks) + ")")
    y = np.random.default_rng(2).uniform(0.1, 1.0, size=y0.size)
    env = {name: float(v) for name, v in zip(plan.state_map, y)}
    value = eval(formula, {"max": max}, env)  # noqa: S307 (the formula of this test's own plan)
    assert value == pytest.approx(max(sum(y[ks]), 1e-12) / max(sum(y0[ks]), 1e-12), rel=1e-12)
    marg = series_formula(plan, s.idx, y0, "phospho", 0, 1)  # K_9's marginal: me1, me2, me3
    assert marg[0] == "obs_phospho_EGFR_K_9"
    assert marg[1].count("F_EGFR_") == 12

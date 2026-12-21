"""The sized synthetic network of the benchmark (tests/synthetic_network.py: write_network, write_network_config,
network_shape): it produces the shape it is asked for, and its defaults are phase 0's generator."""
from __future__ import annotations

import hashlib
import re
import tomllib

import pandas as pd
import pytest

from phoskintime.networkmodel.data.time_columns import format_time
from tests.golden import cpu
from tests.synthetic_network import (PROTEIN_TIMES, RNA_TIMES, network_shape, write_network,
                                     write_network_config)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_rounded(path) -> str:
    """SHA-256 of the file with each decimal number rounded to 12 significant digits (the same at every CPU level)."""
    return hashlib.sha256(re.sub(rb"-?\d+\.\d+(?:[eE][-+]?\d+)?", lambda m: b"%.12g" % float(m.group()),
                                 path.read_bytes())).hexdigest()


def _positional(path, n_id: int):
    """A copy of a wide file with its header written as before N37 (x1, x2, ...): the hashes below were taken on
    that layout, and only the header line changed (the values are the same bytes)."""
    lines = path.read_text(encoding="utf-8").split("\n")
    cells = lines[0].split(",")
    out = path.with_name(path.stem + "_positional.csv")
    out.write_text("\n".join([",".join(cells[:n_id] + [f"x{i + 1}" for i in range(len(cells) - n_id)]), *lines[1:]]),
                   encoding="utf-8")
    return out


def test_defaults_are_phase0_generator(tmp_path):
    # the files of tools/bench_network.py at 2125020 (25 proteins, seed 0): earlier benchmarks/*.json stay comparable
    paths = write_network(tmp_path, 25, 0)
    assert _sha(paths["kinase_net"]) == "1c263b170f3194a8718ab92a30200e37b4f523785882c13d887899bb62826be0"
    assert _sha(paths["tf_net"]) == "4dfa2ca4d600716aacb24d5475db079c98d8aae2c499f848485780d486ba3e0f"
    # the MS values go through numpy's exp and log, which differ in the last bit between CPU levels
    # (tests/golden/cpu.py): bit for bit at the level the hash was taken at, rounded to 12 digits at any other
    # N37: the time columns are named by their time; the hashes are of the same values under the former header
    assert paths["ms"].read_text().split("\n")[0] == "GeneID,Psite," + ",".join(map(format_time, PROTEIN_TIMES))
    ms, rna = _positional(paths["ms"], 2), _positional(paths["rna"], 1)
    if cpu.same_as_capture():
        assert _sha(ms) == "8f4099bbda1593b6a3a35382718596a27e38ae989bac183424dbebcb26d3a68a"
    assert _sha_rounded(ms) == "1a3f0e163b6317ddd00e07373a76bcb65baf7e313ba794ac58d29cdb8d596cda"
    assert _sha(rna) == "6b8a0bc15ab117cc3bf6bae8eb60ac135b0df7d412f533730b663571438636e9"
    shape = network_shape(paths)
    assert (shape["proteins"], shape["kinases"], shape["tfs"], shape["sites"]) == (25, 5, 2, 64)
    assert shape["points"]["model"] == 1471


def test_requested_shape(tmp_path):
    paths = write_network(tmp_path, 12, 3, sites_per_protein=(2, 3), n_kinases=3, kinase_only=2,
                          kinases_per_site=(1, 2), n_tfs=2, targets_per_tf=(3, 4))
    s = network_shape(paths)
    assert s["proteins"] == 12 and s["kinases"] == 5 and s["kinase_only"] == 2 and s["tfs"] == 2
    assert 24 <= s["sites"] <= 36
    assert s["graph_nodes"] == 14 and s["proteins_plus_sites"] == 12 + s["sites"]
    assert s["sites"] <= s["kinase_edges"] <= 2 * s["sites"]
    assert 6 <= s["tf_edges"] <= 8
    assert s["series"] == {"protein": 12, "phospho": s["sites"], "rna": 12, "kinase_drive": 2}
    assert s["points"]["model"] == 12 * len(PROTEIN_TIMES) + s["sites"] * len(PROTEIN_TIMES) + 12 * len(RNA_TIMES)
    assert s["points"]["kinase_drive"] == 2 * len(PROTEIN_TIMES)
    kin = pd.read_csv(paths["kinase_net"])
    assert kin["Kinase"].str.contains("K00").any()  # the kinase-only nodes are kinases of sites


def test_sites_none_and_bad_range(tmp_path):
    s = network_shape(write_network(tmp_path / "a", 5, 0, sites_per_protein=(0, 0)))
    assert s["sites"] == 0 and s["kinase_edges"] == 0
    with pytest.raises(ValueError, match="bad range"):
        write_network(tmp_path / "b", 5, 0, sites_per_protein=(3, 1))


def test_time_points_and_config(tmp_path):
    t_prot, t_rna = [0.0, 1.0, 5.0, 30.0, 120.0], [2.0, 10.0, 60.0]
    paths = write_network(tmp_path / "data", 4, 0, protein_times=t_prot, rna_times=t_rna)
    s = network_shape(paths)
    assert s["time_points"] == {"protein": 5, "rna": 3}
    conf = write_network_config(tmp_path, paths, "sequential", protein_times=t_prot, rna_times=t_rna)
    cfg = tomllib.loads(conf.read_text(encoding="utf-8"))
    nm = cfg["networkmodel"]
    assert nm["timepoints"] == {"protein": t_prot, "phospho_protein": t_prot, "rna": t_rna}
    assert nm["rna"] == str(paths["rna"]) and nm["ms"] == str(paths["ms"])
    assert nm["models"]["default_model"] == "sequential"
    assert nm["n_starts"] == 20 and nm["fit_engine"] == "sbmlsim"  # the shipped values stay


def test_shape_of_the_built_problem(tmp_path):
    """θ of the distributive family is A..E per protein, Dp per site, c_k per kinase and tf_scale, all free here;
    the objective's rows are the data points."""
    from phoskintime.networkmodel.run import api

    paths = write_network(tmp_path / "data", 6, 1, sites_per_protein=(1, 2))
    conf = write_network_config(tmp_path, paths, "distributive")
    prob = api.problem(str(conf), [], work_dir=tmp_path / "work")
    s = network_shape(paths, prob)
    assert s["theta"] == 5 * s["proteins"] + s["sites"] + s["kinases"] + 1
    assert s["theta_free"] == s["theta"]
    assert s["theta_groups"]["Dp_i"] == s["sites"] and s["theta_groups"]["c_k"] == s["kinases"]
    assert s["observables"]["total"] == s["points"]["model"]
    assert s["states"] > s["proteins"] + s["sites"]

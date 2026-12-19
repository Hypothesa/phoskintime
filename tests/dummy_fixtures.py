"""Reusable deterministic dummy data for notebook-readiness tests."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NETWORK_TIME_POINTS = np.asarray([0.0, 1.0, 2.0], dtype=float)


@dataclass
class DummyNetworkIndex:
    N: int = 2

    def __post_init__(self):
        self.p2i = {"P1": 0, "P2": 1}
        self.sites = [["S1"], ["S1"]]
        self.n_sites = np.asarray([1, 1], dtype=np.int32)
        self.n_states = np.asarray([2, 2], dtype=np.int32)
        from phoskintime.networkmodel.model.forms import run_forms

        self.forms = run_forms()  # the configured mechanism's forms (the layout the global MODEL gave before)

    def block(self, i: int) -> slice:
        start = i * 3
        return slice(start, start + 3)


def networkmodel_dummy_frames(include_rna: bool = True, include_phospho: bool = True):
    prot = pd.DataFrame(
        {
            "protein": ["P1", "P1", "P2", "P2"],
            "time": [0.0, 1.0, 0.0, 1.0],
            "fc": [1.0, 1.1, 1.0, 0.95],
            "w": [1.0, 1.0, 1.0, 1.0],
        }
    )
    rna = pd.DataFrame(
        {
            "protein": ["P1", "P2"],
            "time": [1.0, 1.0],
            "fc": [1.05, 0.98],
        }
    ) if include_rna else pd.DataFrame(columns=["protein", "time", "fc"])
    phospho = pd.DataFrame(
        {
            "protein": ["P1", "P2"],
            "psite": ["S1", "S1"],
            "time": [1.0, 1.0],
            "fc": [1.2, 0.9],
        }
    ) if include_phospho else pd.DataFrame(columns=["protein", "psite", "time", "fc"])
    return DummyNetworkIndex(), prot, rna, phospho, NETWORK_TIME_POINTS

"""Write the data-mode metadata and the scalar-objective table of a run.

Entry points: `write_mode_metadata` (``mode_metadata.json``) and `write_scalar_result_tables`
(``scalar_objective.csv``). Depends on `phoskintime.networkmodel.model.backend` (``DataMode``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from phoskintime.networkmodel.model.backend import DataMode


def write_mode_metadata(output_dir: str | Path, mode: DataMode, *, objective_value: float | None = None,
                        objective_backend: str = "sbmlsim least_squares (phoskintime.networkmodel.fit.fit_sbmlsim)") -> Path:
    """Write ``mode_metadata.json``: data mode, available layers, active and skipped loss terms, backends.

    Args:
        output_dir (str | Path): Folder to write into (created).
        mode (DataMode): The run's data mode.
        objective_value (float | None): Written as ``scalar_objective`` when given.
        objective_backend (str): Label of the optimizer actually used.

    Returns:
        Path: The written JSON file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_mode": mode.data_mode,
        "available_layers": list(mode.available_layers),
        "active_loss_terms": list(mode.active_loss_terms),
        "skipped_loss_terms": list(mode.skipped_loss_terms),
        "objective_backend": str(objective_backend),  # the fit engine and optimizer used (e.g. "sbmlsim least_squares")
        "solver_backend": "roadrunner / sbmlsim-core CVODE (the run's SBML model)",
    }
    if objective_value is not None:
        payload["scalar_objective"] = float(objective_value)
    path = out / "mode_metadata.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def write_scalar_result_tables(output_dir: str | Path, mode: DataMode, objective_values,
                               objective_backend: str = "sbmlsim least_squares (phoskintime.networkmodel.fit.fit_sbmlsim)") -> dict[str, Path]:
    """Write the scalar objective tables and the mode metadata.

    Writes ``scalar_objective.csv`` (objective, data mode, active layers) and `write_mode_metadata` with the first
    objective value.

    Args:
        output_dir (str | Path): Folder to write into (created).
        mode (DataMode): The run's data mode.
        objective_values (array-like): Objective value(s); flattened.
        objective_backend (str): Label of the optimizer actually used.

    Returns:
        dict[str, Path]: ``scalar_objective`` and ``metadata`` paths.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    values = np.asarray(objective_values, dtype=float).reshape(-1)
    df = pd.DataFrame({
        "scalar_objective": values,
        "data_mode": mode.data_mode,
        "active_layers": ",".join(mode.available_layers),
    })
    scalar_path = out / "scalar_objective.csv"
    df.to_csv(scalar_path, index=False)
    metadata_path = write_mode_metadata(out, mode, objective_value=float(values[0]) if values.size else None,
                                        objective_backend=objective_backend)
    return {"scalar_objective": scalar_path, "metadata": metadata_path}

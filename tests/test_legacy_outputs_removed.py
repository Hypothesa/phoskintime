"""The outputs of the former multi-solution (JAX/pymoo) fits are gone (owner decision 2026-12-02): the fit keeps one
vector, so a "pareto front", correlations and distributions across its solutions carried no information. Their
information is in model_spec/, optimization/ (multistart, best_fit, frechet_selection), model_trajectories.csv and
the profiles/posterior."""
import numpy as np


def test_legacy_writers_are_gone():
    import phoskintime.networkmodel.run.export as ex
    import phoskintime.networkmodel.insights as ins
    import phoskintime.networkmodel.run.mode_outputs as mo

    for name in ("export_pareto_front_to_excel", "plot_gof_from_pareto_excel", "process_convergence_history",
                 "export_param_correlations", "export_parameter_distributions"):
        assert not hasattr(ex, name), name
    assert not hasattr(mo, "save_mode_plots") and not hasattr(ins, "run_model_insights")


def test_scalar_objective_table_without_pareto_file(tmp_path):
    from phoskintime.networkmodel.model.backend import detect_data_mode
    from phoskintime.networkmodel.run.mode_outputs import write_scalar_result_tables

    import pandas as pd

    mode = detect_data_mode(protein=np.ones(3))
    paths = write_scalar_result_tables(tmp_path, mode, np.asarray([[0.5]]))
    assert set(paths) == {"scalar_objective", "metadata"}
    assert not (tmp_path / "pareto_F.csv").exists()
    assert pd.read_csv(tmp_path / "scalar_objective.csv")["scalar_objective"].iloc[0] == 0.5

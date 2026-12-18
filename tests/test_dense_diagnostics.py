"""N17: a dense diagnostic grid (>= 1,000 points, not used in the loss) of the drive and all states is saved."""
import inspect


def test_dense_diagnostics_exported_by_runner():
    import phoskintime.networkmodel.run.export as ex
    import phoskintime.networkmodel.run.runner as r

    assert inspect.signature(ex.export_dense_diagnostics).parameters["n_points"].default >= 1000
    assert "export_dense_diagnostics(sys, idx, args.output_dir)" in inspect.getsource(r.main)

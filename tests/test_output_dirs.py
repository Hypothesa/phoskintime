"""X11: workflow output (logs) follows the run's output directory.

No hard-coded shared folder may be created or written when a run redirects its logs and passes
its own output directory.
"""
import logging

import pytest

def test_file_log_directory_is_created_lazily(tmp_path):
    from phoskintime.config.logconf import setup_logger

    log_dir = tmp_path / "default_logs"
    logger = setup_logger(name="x11_lazy_test", log_dir=str(log_dir))
    assert not log_dir.exists(), "setting up a logger must not create its log directory"
    logger.info("first message")
    for h in logger.handlers:
        h.flush()
    assert log_dir.is_dir()
    assert any(log_dir.iterdir())


def test_redirect_file_logs_moves_existing_and_future_loggers(tmp_path):
    from phoskintime.config.logconf import redirect_file_logs, setup_logger

    default_dir = tmp_path / "shared_default"
    run_dir = tmp_path / "run1" / "logs"
    before = setup_logger(name="x11_before_redirect", log_dir=str(default_dir))
    redirect_file_logs(run_dir, [default_dir])
    after = setup_logger(name="x11_after_redirect", log_dir=str(default_dir))
    explicit = setup_logger(name="x11_explicit_dir", log_dir=str(tmp_path / "explicit"))
    for lg in (before, after, explicit):
        lg.info("hello")
        for h in lg.handlers:
            h.flush()

    assert not default_dir.exists()
    names = sorted(p.name for p in run_dir.iterdir())
    assert any(n.startswith("x11_before_redirect_") for n in names)
    assert any(n.startswith("x11_after_redirect_") for n in names)
    assert any((tmp_path / "explicit").iterdir()), "an unrelated log_dir is not redirected"
    file_handlers = [h for h in before.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 1


def test_importing_the_library_writes_no_file(tmp_path):
    """v0.7.4: no module logs into the repository, the config's folder or the working directory when imported and
    used before a run names its folder (phoskintime.config.constants is gone; the default log folder is pending)."""
    import os
    import subprocess
    import sys

    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    code = ("import logging, phoskintime.networkmodel.data.io as io, phoskintime.networkmodel.utils as u, "
            "phoskintime.networkmodel.model.network as n; io.logger.warning('probe'); u.logger.warning('probe')")
    env = {k: v for k, v in os.environ.items() if k != "PHOSKINTIME_LOG_DIR"}
    work = tmp_path / "work"
    work.mkdir()
    conf_dir = __import__("pathlib").Path(env["PHOSKINTIME_NETWORKMODEL_CONFIG"]).parent
    before = {p for p in conf_dir.rglob("*")} | {p for p in (root / "results").rglob("*")} if (root / "results").exists() \
        else {p for p in conf_dir.rglob("*")}
    subprocess.run([sys.executable, "-c", code], cwd=work, env={**env, "PYTHONPATH": str(root)}, check=True,
                   capture_output=True, text=True)
    assert not any(work.iterdir())
    after = {p for p in conf_dir.rglob("*")} | ({p for p in (root / "results").rglob("*")} if (root / "results").exists()
                                                else set())
    assert after == before


def test_a_default_logger_writes_its_file_into_the_run_folder_only(tmp_path, monkeypatch):
    from phoskintime.config import logconf

    monkeypatch.delenv(logconf.LOG_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(logconf, "_LOG_DIR_REDIRECTS", {})
    lg = logconf.setup_logger(name="v074_pending")
    assert any(isinstance(h, logconf.PendingFileHandler) for h in lg.handlers)
    lg.info("before the run folder is known")  # console only
    run = tmp_path / "run"
    logconf.redirect_file_logs(run, [])
    lg.info("after")
    later = logconf.setup_logger(name="v074_later")
    later.info("a logger set up after the redirect")
    for h in lg.handlers + later.handlers:
        h.flush()
    names = sorted(p.name for p in run.iterdir())
    assert any(n.startswith("v074_pending_") for n in names) and any(n.startswith("v074_later_") for n in names)
    text = next(run.glob("v074_pending_*")).read_text()
    assert "after" in text and "before the run folder" not in text


def test_the_log_folder_environment_variable(tmp_path, monkeypatch):
    from phoskintime.config import logconf

    monkeypatch.setattr(logconf, "_LOG_DIR_REDIRECTS", {})
    monkeypatch.setenv(logconf.LOG_DIR_ENV_VAR, str(tmp_path / "logs"))
    lg = logconf.setup_logger(name="v074_env")
    lg.info("x")
    for h in lg.handlers:
        h.flush()
    assert any((tmp_path / "logs").glob("v074_env_*"))

from __future__ import annotations

__version__ = "0.8.0"
__author__ = "Abhinav Mishra"
__email__ = "mishraabhinav36@gmail.com"
__license__ = "BSD-3-Clause"
__description__ = "A Python package for modeling and optimizing kinase-phosphorylation dynamics"
__url__ = "https://github.com/bibymaths/phoskintime"
__project_name__ = "phoskintime"

from phoskintime.common import workers as _workers

_workers.install()  # a multiprocessing worker of phoskintime exits when its parent dies


def main(*args, **kwargs):
    """The phoskintime command line (phoskintime.config.cli: prep, networkmodel, clean)."""
    from phoskintime.config.cli import app
    return app(*args, **kwargs)


_FACADE = ("Model", "Lab", "NotFitted", "compare", "overview")


def __getattr__(name):
    """``phoskintime.Model``, ``Lab``, ``NotFitted`` and ``compare`` (``phoskintime.facade``), loaded on first use so
    that ``import phoskintime`` stays light."""
    if name in _FACADE:
        from phoskintime import facade

        return getattr(facade, name)
    raise AttributeError(f"module 'phoskintime' has no attribute {name!r}")


__all__ = ["main", *_FACADE, "__version__", "__author__", "__email__", "__license__", "__description__", "__url__", "__project_name__"]

"""Network-model package: version metadata and the ``main`` entry point.

``main`` (alias ``app``) delegates to `phoskintime.networkmodel.run.runner.main`, which reads its options from the command line
(``sys.argv``). The runner is imported only when ``main`` is called, so importing this package does not start a run.
The library interface is `phoskintime.networkmodel.run.api`.
"""
__version__ = "0.1.0"
__author__ = "Abhinav Mishra"
__email__ = "mishraabhinav36@gmail.com"


def main(*args, **kwargs):
    """Run the networkmodel command-line entry point (`phoskintime.networkmodel.run.runner.main`).

    The runner is imported lazily and called with the given arguments. `phoskintime.networkmodel.run.runner.main` itself takes no
    arguments and parses ``sys.argv``, so call this without arguments.

    Args:
        *args (Any): Positional arguments forwarded to the runner.
        **kwargs (Any): Keyword arguments forwarded to the runner.

    Returns:
        Any: Whatever `phoskintime.networkmodel.run.runner.main` returns.
    """
    from phoskintime.networkmodel.run.runner import main as _main
    return _main(*args, **kwargs)


app = main

"""`slow` marks the probes that run the simulator for minutes. They are skipped unless selected with `-m slow`
(or any -m expression naming slow), so the default `pytest tests -q` stays fast."""
import os
import pytest

os.environ.setdefault('MUJOCO_GL', 'egl')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: G1 simulator-readiness probes (minutes); run with -m slow')


def pytest_collection_modifyitems(config, items):
    if 'slow' in (config.getoption('-m') or ''):
        return
    skip = pytest.mark.skip(reason='slow G1 probe: run with -m slow')
    here = os.path.dirname(os.path.abspath(__file__))
    for it in items:
        if 'slow' in it.keywords and str(it.fspath).startswith(here):      # only this package's probes
            it.add_marker(skip)

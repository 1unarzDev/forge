"""Runs the AS1 assembly tests (test_assembly.py, catalogue v1) in a v1 subprocess, as tests/test_catalog_v1.py does
for the analytic tier: the catalogue version is chosen at import, so the default (v0) suite cannot run them in-process."""
import os
import subprocess
import sys
import pytest
from forge.analytic.params import CATALOG_VERSION

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


@pytest.mark.skipif(CATALOG_VERSION == 'v1', reason='already a v1 process: test_assembly.py runs directly')
def test_assembly_on_v1_in_a_subprocess():
    env = dict(os.environ, FORGE_CATALOG='v1', OMP_NUM_THREADS='2')
    env.setdefault('MUJOCO_GL', 'egl')
    r = subprocess.run([sys.executable, '-m', 'pytest', os.path.join(HERE, 'test_assembly.py'), '-q', '-x', '-p', 'no:cacheprovider'],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    assert ' passed' in r.stdout and 'skipped' not in r.stdout.splitlines()[-1]

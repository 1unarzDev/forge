"""forge pins BLAS to one thread (forge/__init__.py): LAPACK bits depend on the thread count, so unpinned results
depended on the machine's core count. Checked in fresh interpreters, with numpy imported before and after forge."""
import os
import subprocess
import sys

import pytest

import forge  # noqa: F401  (sets the variables in this process)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _threads(code, **env):
    e = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                          'MKL_NUM_THREADS')}
    e.update(env, PYTHONPATH=ROOT)
    out = subprocess.run([sys.executable, '-c', code + '; import forge; print(forge.blas_threads())'], env=e,
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    return eval(out)


@pytest.mark.parametrize('order', ['import numpy; import forge', 'import forge; import numpy'])
def test_blas_is_single_threaded_whatever_the_import_order(order):
    t = _threads(order)
    if not t:
        pytest.skip('no OpenBLAS found in this process (not Linux or another BLAS)')
    assert t == [1] * len(t)


def test_env_is_set_and_an_explicit_setting_wins():
    assert os.environ.get('OPENBLAS_NUM_THREADS') is not None      # set by importing forge
    t = _threads('import forge; import numpy', OPENBLAS_NUM_THREADS='3')
    if t:
        assert t == [3] * len(t)


def test_pinv_bits_are_those_of_one_thread():
    """The same pinv as an explicitly single-threaded interpreter, bit for bit."""
    code = ('import numpy as np, hashlib; import forge; rng = np.random.default_rng(0); A = rng.normal(size=(60, 66));'
            'print(hashlib.sha1(np.linalg.pinv(A @ A.T, rcond=1e-12).tobytes()).hexdigest())')
    e = {k: v for k, v in os.environ.items() if k not in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}
    e['PYTHONPATH'] = ROOT
    a = subprocess.run([sys.executable, '-c', code], env=e, capture_output=True, text=True, check=True).stdout
    b = subprocess.run([sys.executable, '-c', code], env=dict(e, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
                       capture_output=True, text=True, check=True).stdout
    assert a == b

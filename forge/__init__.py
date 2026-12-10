"""forge. Importing the package pins BLAS / OpenMP to one thread per process.

Why: numpy's bundled OpenBLAS starts one thread per core in every process. (1) The bits of LAPACK results depend on
the thread count (mech._frame_map's pinv differs between 1, 2, 4, 8 and 20 threads), so results depended on the
machine's core count; the rented boxes already ran with OPENBLAS_NUM_THREADS=1 (scripts/dist.py). (2) With several
worker processes the threads oversubscribe the cores: a 60 x 60 pinv took ~500x longer at the default on a loaded
20-core machine. The variables are set with setdefault (an explicit setting wins) before numpy is imported through
forge; if numpy was imported first, the loaded OpenBLAS is set at runtime (pin_blas)."""
import os as _os
import sys as _sys

BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
for _k in BLAS_VARS:
    _os.environ.setdefault(_k, '1')

_SET = ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads', 'openblas_set_num_threads64_',
        'openblas_set_num_threads')
_GET = ('scipy_openblas_get_num_threads64_', 'scipy_openblas_get_num_threads', 'openblas_get_num_threads64_',
        'openblas_get_num_threads')


def _openblas_libs():
    """ctypes handles of the OpenBLAS libraries loaded in this process (Linux: /proc/self/maps)."""
    import ctypes
    paths = []
    try:
        with open('/proc/self/maps') as f:
            for line in f:
                p = line.split()[-1]
                if 'openblas' in p.rsplit('/', 1)[-1] and p not in paths:
                    paths.append(p)
    except OSError:
        return []
    out = []
    for p in paths:
        try:
            out.append(ctypes.CDLL(p))
        except OSError:
            pass
    return out


def _call(lib, names, *args):
    for n in names:
        fn = getattr(lib, n, None)
        if fn is not None:
            return fn(*args)
    return None


def blas_threads():
    """Threads of every loaded OpenBLAS ([] if none is loaded or the platform has no /proc)."""
    return [t for t in (_call(lib, _GET) for lib in _openblas_libs()) if t is not None]


def pin_blas(n=None):
    """Set every loaded OpenBLAS to n threads (default: $OPENBLAS_NUM_THREADS)."""
    n = int(_os.environ.get('OPENBLAS_NUM_THREADS', '1')) if n is None else int(n)
    for lib in _openblas_libs():
        _call(lib, _SET, n)


if 'numpy' in _sys.modules:              # numpy came first: its OpenBLAS read the environment before we set it
    pin_blas()

"""Opt-in speed-up for first-touch mechanics in learning runs: forge.cap.mech spends most of a cold mission in
np.cross on single 3-vectors (face loads inside gap_ok / speed), where numpy's general cross costs ~20 us of axis
bookkeeping. `install()` gives mech a numpy namespace whose `cross` computes 3-vector products directly with the same
float64 operations in the same order as numpy (bitwise-identical results; any other shape or dtype falls back to
numpy), and `r_` concatenates plain 1-D pieces without numpy's index-trick parsing. mech's source is untouched, so
the persistent mechanics cache key is unchanged. tests/learn/test_fastmech.py checks identical face loads and
identical fleet runs. About 2x faster on a cold 8-base mission."""
import types

import numpy as _np

_F64 = _np.dtype('float64')


def _cross(a, b, *args, **kw):
    if not args and not kw:
        a_ = _np.asarray(a)
        b_ = _np.asarray(b)
        if a_.shape == (3,) and b_.shape == (3,) and a_.dtype == _F64 and b_.dtype == _F64:
            a0, a1, a2 = a_
            b0, b1, b2 = b_
            return _np.array((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0))
    return _np.cross(a, b, *args, **kw)


class _R:
    """np.r_ for the plain concatenations mech uses (np.r_[vec, 0.0], np.r_[a, b]); slices or strings fall back."""

    def __getitem__(self, key):
        parts = key if isinstance(key, tuple) else (key,)
        if all(isinstance(x, (_np.ndarray, float, int, list)) and not isinstance(x, bool) for x in parts):
            arrs = [_np.atleast_1d(_np.asarray(x)) for x in parts]
            if all(a.ndim == 1 for a in arrs):
                return _np.concatenate(arrs)
        return _np.r_[key]


def install():
    from forge.cap import mech
    if getattr(mech.np, '_fast_cross', False):
        return
    ns = types.ModuleType('numpy_fastcross')
    ns.__dict__.update(_np.__dict__)
    ns.cross = _cross
    ns.r_ = _R()
    ns._fast_cross = True
    mech.np = ns


def uninstall():
    from forge.cap import mech
    mech.np = _np

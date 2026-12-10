"""Threshold finder on one scalar parameter with a pass/fail predicate.

A threshold is only meaningful when the pass set is an interval that touches one end of the range. The finder
therefore (1) evaluates a coarse grid over the whole range and reports the full pass set, (2) bisects the
transition nearest the passing end (the conservative threshold: the first failure), (3) re-samples both sides of
the result, and (4) re-analyses every point it evaluated. Any second transition is flagged, never hidden."""
from __future__ import annotations
from dataclasses import dataclass, field
import math


@dataclass
class Threshold:
    name: str
    value: float | None            # midpoint of the final bracket; None when the grid has no transition
    bracket: tuple | None          # (last x on the passing side, first x on the failing side)
    direction: str                 # 'below' (small x passes) | 'above' | 'all' | 'none' | 'island' | 'mixed'
    contiguous: bool               # pass set is one interval over every evaluated point
    flags: list = field(default_factory=list)
    points: list = field(default_factory=list)      # sorted (x, ok) of every evaluation
    grid: list = field(default_factory=list)        # the coarse grid only
    info: dict = field(default_factory=dict)        # x -> info returned by the predicate
    outer: float | None = None     # last passing x anywhere (differs from value when non-contiguous)

    @property
    def ok(self):
        return self.value is not None and self.contiguous and not self.flags

    def row(self):
        return dict(name=self.name, value=self.value, bracket=self.bracket, direction=self.direction,
                    contiguous=self.contiguous, flags=list(self.flags), outer=self.outer,
                    grid=[(float(x), bool(o)) for x, o in self.grid], n_eval=len(self.points),
                    points=[(float(x), bool(o)) for x, o in self.points])


def runs(points):
    """[(ok, x_first, x_last, n)] of consecutive equal outcomes over points sorted by x."""
    out = []
    for x, ok in sorted(points):
        if out and out[-1][0] == ok:
            out[-1] = (ok, out[-1][1], x, out[-1][3] + 1)
        else:
            out.append((ok, x, x, 1))
    return out


def analyse(points):
    """dict(direction, contiguous, n_pass_runs, transitions, runs) for (x, ok) points."""
    r = runs(points)
    npass = sum(1 for k in r if k[0])
    if not r:
        return dict(direction='none', contiguous=True, n_pass_runs=0, transitions=0, runs=r)
    if len(r) == 1:
        direction = 'all' if r[0][0] else 'none'
    elif len(r) == 2:
        direction = 'below' if r[0][0] else 'above'
    elif len(r) == 3 and not r[0][0]:
        direction = 'island'
    else:
        direction = 'mixed'
    return dict(direction=direction, contiguous=npass <= 1, n_pass_runs=npass, transitions=len(r) - 1, runs=r)


def pass_set(pred, xs):
    """Evaluate pred on xs. Returns (points, info)."""
    pts, info = [], {}
    for x in xs:
        ok, inf = _call(pred, x)
        pts.append((float(x), ok)); info[float(x)] = inf
    return pts, info


def _call(pred, x):
    r = pred(x)
    if isinstance(r, tuple):
        return bool(r[0]), r[1]
    return bool(r), None


def find_threshold(pred, lo, hi, *, name='', grid=9, tol=None, rel_tol=0.01, direction=None, verify=2, log=False,
                   max_iter=40):
    """Bisect the pass/fail boundary of pred on [lo, hi].

    grid       number of coarse points (ends included), or an explicit list of x
    tol        absolute bracket width to stop at (default rel_tol * (hi - lo))
    direction  expected passing side: 'below' or 'above'; a grid that disagrees is flagged
    verify     points re-sampled on each side of the result, at 2, 4, .. bracket widths
    Flags: non_contiguous, no_transition, direction_mismatch, island, ragged_edge."""
    if isinstance(grid, int):
        if log:
            xs = [lo * (hi / lo) ** (i / (grid - 1)) for i in range(grid)]
        else:
            xs = [lo + (hi - lo) * i / (grid - 1) for i in range(grid)]
    else:
        xs = sorted(float(x) for x in grid)
        lo, hi = xs[0], xs[-1]
    tol = rel_tol * (hi - lo) if tol is None else tol
    cache, info = {}, {}

    def ev(x):
        x = float(x)
        if x not in cache:
            cache[x], info[x] = _call(pred, x)
        return cache[x]

    for x in xs:
        ev(x)
    coarse = sorted((x, cache[x]) for x in xs)
    a = analyse(coarse)
    flags = []
    if not a['contiguous']:
        flags.append('non_contiguous')
    d = a['direction']
    if d in ('all', 'none'):
        flags.append('no_transition')
        return Threshold(name, None, None, d, a['contiguous'], flags, coarse, coarse, info,
                         outer=max((x for x, o in coarse if o), default=None))
    if d == 'island':
        flags.append('island')
    side = direction or ('below' if coarse[0][1] else 'above' if coarse[-1][1] else 'below')
    if direction and d in ('below', 'above') and d != direction:
        flags.append('direction_mismatch')
        side = d
    # bracket = first transition met when walking away from the passing end
    seq = coarse if side == 'below' else coarse[::-1]
    i0 = next((i for i, (x, o) in enumerate(seq) if o), None)       # skip a failing head (island case)
    br = None
    for (x0, o0), (x1, o1) in zip(seq[i0:], seq[i0 + 1:]):
        if o0 and not o1:
            br = [x0, x1]
            break
    if br is None:                    # passes run to the far end: bracket the entry into the island instead
        (x0, o0), (x1, o1) = seq[i0 - 1], seq[i0]
        br = [x1, x0]
    p, f = br
    for _ in range(max_iter):
        if abs(f - p) <= tol:
            break
        mid = math.sqrt(p * f) if log else 0.5 * (p + f)
        if ev(mid):
            p = mid
        else:
            f = mid
    w = max(abs(f - p), tol)
    s = 1.0 if f >= p else -1.0
    for k in range(1, verify + 1):    # both sides of the edge must be clean
        for x, want in ((p - s * 2 * k * w, True), (f + s * 2 * k * w, False)):
            if min(lo, hi) <= x <= max(lo, hi) and ev(x) != want and 'ragged_edge' not in flags:
                flags.append('ragged_edge')
    pts = sorted(cache.items())
    full = analyse(pts)
    if not full['contiguous'] and 'non_contiguous' not in flags and 'ragged_edge' not in flags:
        flags.append('non_contiguous')
    return Threshold(name, 0.5 * (p + f), (p, f), side, full['contiguous'], flags, pts, coarse, info,
                     outer=(max if side == 'below' else min)(x for x, o in pts if o))


def band(values):
    """Relative spread (max - min) / |median| of a set of thresholds; None values make it NaN."""
    v = sorted(x for x in values if x is not None)
    if len(v) < len(list(values)) or not v:
        return float('nan')
    med = v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
    return (v[-1] - v[0]) / abs(med) if med else float('inf')

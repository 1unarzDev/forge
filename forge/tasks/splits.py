"""Sealed-split metadata and the gate in front of every held-out region (T0 s7, D0021).

Two ways to make an `Instance`:

  instance(family, params, subtype)                         open regions only; raises SealedError otherwise
  heldout_instance(family, params, subtype, unseal=..., purpose=...)    any region; needs the unseal phrase

and two generators with the same division of labour: `sample_dev` (never returns a sealed draw: those belong to the
held-out stream and are skipped and counted) and `sample_heldout` (returns only sealed draws; needs the phrase).
EVERY call of a held-out function is appended to the access log, allowed or refused, with the caller's file and
line.  Scene builders call `require_open`, so an Instance whose parameters were edited after creation is caught too.

What is sealed (T0 s7):
  H4s  whole mechanism group F = {F7, F12}
  H4t  subtypes F6 door, F5 gap
  H2a  one interior band per family that straddles a computed flip
  H2b  the top 30 % of the family's load parameter (log scale where the range is log)
  H0   20 % of generated instance ids per family (hash); 10 % dev, 70 % train.  Hand-set reference instances
       (origin 'manual') are not generated draws: they carry h0 = 'manual' and belong to no learner data set.
H1 (inventories), H2c (component parameters), H3 (fleets), H4 rotations, H5 and H6 (mission templates) are properties
of inventories, catalogues and missions, not of one task instance; they are named in SPLIT_NOTES for the layers
that own them and are not enforced here.

INTERPRETATION (flagged in TK1/REPORT.md): T0 says 'the top 30 % (log) of each family's first-listed load
parameter'.  The parameter taken per family is listed in H2B below; where the range starts at 0 the top 30 % is
taken on a linear scale; F8 has no load, its first-listed parameter (wall height) is used."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import logging
import math
import os
import time
import numpy as np

G = 9.81
_LOG = logging.getLogger(__name__)
UNSEAL = 'unseal-heldout-for-scoring'
SEALED_FAMILIES = {'F7': 'H4s group F (lift and hoist)', 'F12': 'H4s group F (lift and hoist)'}
SEALED_SUBTYPES = {('F6', 'door'): 'H4t', ('F5', 'gap'): 'H4t'}
GROUPS = dict(A=('F1', 'F8'), B=('F2', 'F10'), C=('F3', 'F11'), D=('F5', 'F13'), E=('F6',), F=('F7', 'F12'), G=('F4',))

# H2a: (family, subtype or None) -> (label, value(params), lo, hi), closed interval
H2A = {
    ('F1', None): ('mass [kg]', lambda p: p['m'], 1.5, 2.2),
    ('F2', None): ('aperture width [m]', lambda p: p['w'], 0.105, 0.125),
    ('F3', None): ('mu_o M g [N]', lambda p: p['mu_o'] * p['M'] * G, 45.0, 60.0),
    ('F4', None): ('crush limit [N]', lambda p: p['Fc'], 18.0, 28.0),
    ('F5', 'step_up'): ('step [m]', lambda p: p['h'], 0.028, 0.040),
    ('F5', 'step_down'): ('step [m]', lambda p: p['h'], 0.028, 0.040),
    ('F6', 'valve'): ('torque [N m]', lambda p: p['tau'], 4.5, 6.0),
    ('F6', 'drawer'): ('pull force [N]', lambda p: p['force'], 45.0, 60.0),
    ('F8', None): ('lintel [m]', lambda p: p.get('lintel', math.inf), 0.9, 1.1),
    ('F10', None): ('clearance + chamfer [m]', lambda p: p['clearance'] + p['chamfer'], 0.8e-3, 1.2e-3),
    ('F11', None): ('box width [m]', lambda p: p['w'], 0.26, 0.32),
    ('F13', None): ('sill [m]', lambda p: p.get('sill', 0.0), 0.015, 0.022),
}
# H2b: (family, subtype or None) -> (label, key, lo, hi, log?)
H2B = {
    ('F1', None): ('mass [kg]', 'm', 0.1, 8.0, True),
    ('F2', None): ('mass [kg]', 'm', 0.1, 12.0, True),
    ('F3', None): ('mass [kg]', 'M', 2.0, 60.0, True),
    ('F4', None): ('mass [kg]', 'm', 0.03, 6.0, True),
    ('F5', None): ('carried payload [kg]', 'payload', 0.0, 6.0, False),
    ('F6', 'valve'): ('torque [N m]', 'tau', 0.5, 35.0, True),
    ('F6', 'drawer'): ('pull force [N]', 'force', 5.0, 60.0, True),
    ('F8', None): ('wall height [m]', 'Hw', 0.3, 1.6, False),
    ('F10', None): ('insertion force [N]', 'Fi', 2.0, 60.0, True),
    ('F11', None): ('mass [kg]', 'M', 1.0, 40.0, True),
    ('F13', None): ('payload [kg]', 'payload', 0.0, 15.0, False),
}
SPLIT_NOTES = dict(
    H1='inventory cells: no J-H r16 / winch-rich, L-lin-poor / tracks only / single core, two packs (inventory layer)',
    H2c='component parameters: J-H ratio 5-7, wheel radius 85-100 mm, L-lin lead 400-667 N, J-L stall 4.1-6 N m (catalogue layer)',
    H3='fleets with 12 or 24 cores (mission layer)',
    H4='leave-one-group-out over A, B, C, E, G (and D in a mobility-only variant); groups in splits.GROUPS',
    H5='family x regime and family x terrain cells of a strength-2 orthogonal array (generated at mission level)',
    H6='mission template MT1 entirely; variants MT2-b, MT3-c, MT4-c, MT5-b (mission layer)')


class SealedError(PermissionError):
    pass


def h2b_edge(lo, hi, log):
    return lo ** 0.3 * hi ** 0.7 if log else lo + 0.7 * (hi - lo)


def _lookup(table, family, subtype):
    return table.get((family, subtype)) or table.get((family, None))


def classify(family, subtype, params):
    """dict(sealed, tags, group): every sealed split this (family, subtype, params) falls in. No side effects."""
    tags = []
    if family in SEALED_FAMILIES:
        tags.append(f'H4s:{family}')
    if (family, subtype) in SEALED_SUBTYPES:
        tags.append(f'H4t:{family}.{subtype}')
    a = _lookup(H2A, family, subtype)
    if a is not None:
        try:
            v = a[1](params)
            if a[2] <= v <= a[3]:
                tags.append(f'H2a:{a[0]}={v:.4g} in [{a[2]:g}, {a[3]:g}]')
        except KeyError:
            pass
    b = _lookup(H2B, family, subtype)
    if b is not None and b[1] in params:
        edge = h2b_edge(b[2], b[3], b[4])
        if params[b[1]] > edge:
            tags.append(f'H2b:{b[0]}={params[b[1]]:.4g} > {edge:.4g}')
    group = next((g for g, fs in GROUPS.items() if family in fs), None)
    return dict(sealed=bool(tags), tags=tags, group=group)


def _canon(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(f'{float(v):.6g}')
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    return v


def instance_id(family, subtype, params):
    s = json.dumps([family, subtype, {k: _canon(params[k]) for k in sorted(params)}], sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def h0_bucket(iid):
    """'test' (20 %, sealed) | 'dev' (10 %) | 'train' (70 %), from a hash of the instance id."""
    k = int(hashlib.sha256(('forge-T0-split-v1|H0|' + iid).encode()).hexdigest(), 16) % 100
    return 'test' if k < 20 else 'dev' if k < 30 else 'train'


@dataclass(frozen=True)
class Instance:
    family: str
    subtype: str | None
    params: dict
    id: str
    origin: str                 # 'manual' | 'generated' | 'heldout'
    split: dict = field(default_factory=dict)       # classify() + h0

    @property
    def sealed(self):
        return bool(self.split.get('sealed'))

    def row(self):
        return dict(family=self.family, subtype=self.subtype, id=self.id, origin=self.origin, params=dict(self.params),
                    split=dict(self.split))


# ----------------------------------------------------------------------------------------------- access log
def log_path():
    p = os.environ.get('FORGE_SEALED_LOG')
    if p:
        return p
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(root, 'docs', 'experiments', 'TK1', 'data', 'sealed_access.jsonl')


def _caller():
    here = os.path.abspath(__file__)
    for fr in inspect.stack()[2:]:
        if os.path.abspath(fr.filename) != here:
            return f'{fr.filename}:{fr.lineno} in {fr.function}'
    return '?'


def _log(fn, family, subtype, allowed, purpose, n=1, tags=(), iid=None):
    rec = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), fn=fn, family=family, subtype=subtype, allowed=bool(allowed),
               purpose=str(purpose), n=int(n), tags=list(tags), id=iid, caller=_caller(), pid=os.getpid())
    path = log_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    return rec


def read_log(path=None):
    path = path or log_path()
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


# ----------------------------------------------------------------------------------------------- the two doors
def instance(family, params, subtype=None, origin='manual'):
    """An instance in an open region. Raises SealedError (and does not build anything) when it is sealed."""
    cl = classify(family, subtype, params)
    iid = instance_id(family, subtype, params)
    h0 = h0_bucket(iid) if origin == 'generated' else 'manual'
    if cl['sealed'] or h0 == 'test':
        raise SealedError(f'{family}{"." + subtype if subtype else ""} instance {iid} is sealed '
                          f'({"; ".join(cl["tags"]) or "H0 test bucket"}): use heldout_instance(..., unseal=...)')
    return Instance(family, subtype, dict(params), iid, origin, dict(cl, h0=h0))


def heldout_instance(family, params, subtype=None, *, unseal=None, purpose=''):
    """An instance of any region, sealed or not. Needs unseal=splits.UNSEAL and a stated purpose; every call is
    logged, refused ones included."""
    cl = classify(family, subtype, params)
    iid = instance_id(family, subtype, params)
    ok = unseal == UNSEAL and bool(str(purpose).strip())
    _log('heldout_instance', family, subtype, ok, purpose, tags=cl['tags'], iid=iid)
    if not ok:
        raise SealedError('held-out access refused: pass unseal=splits.UNSEAL and a purpose')
    return Instance(family, subtype, dict(params), iid, 'heldout', dict(cl, h0='heldout'))


def require_open(inst, what='build'):
    """Called by every scene builder. A sealed instance passes only if it came through heldout_instance; the use is
    logged again. Re-classifies from the parameters, so an edited Instance does not slip through."""
    cl = classify(inst.family, inst.subtype, inst.params)
    if not cl['sealed'] and inst.split.get('h0') != 'test':
        return
    if inst.origin != 'heldout':
        raise SealedError(f'{inst.family} instance {inst.id} is sealed ({"; ".join(cl["tags"])}) and did not come '
                          f'from heldout_instance')
    _log(what, inst.family, inst.subtype, True, 'use of an unsealed instance', tags=cl['tags'], iid=inst.id)


# ----------------------------------------------------------------------------------------------- generators
def draw(ranges, rng):
    """One draw from a family's ranges: name -> ('u', lo, hi) | ('log', lo, hi) | ('bool',) | ('choice', [..]) |
    ('int', lo, hi) | ('fix', value).  T0 s5: log-uniform for masses, forces, torques, clearances, counts and
    distances; uniform for lengths, heights, friction; fair coins."""
    p = {}
    for k, r in ranges.items():
        t = r[0]
        if t == 'u':
            p[k] = float(rng.uniform(r[1], r[2]))
        elif t == 'log':
            p[k] = float(math.exp(rng.uniform(math.log(r[1]), math.log(r[2]))))
        elif t == 'bool':
            p[k] = bool(rng.random() < 0.5)
        elif t == 'choice':
            p[k] = r[1][int(rng.integers(len(r[1])))]
        elif t == 'int':
            p[k] = int(rng.integers(r[1], r[2] + 1))
        elif t == 'fix':
            p[k] = r[1]
        else:
            raise ValueError(r)
    return p


def _ranges(family, subtype):
    from . import registry
    fam = registry.get(family)
    return fam.ranges(subtype), fam


def _unit_to_params(ranges, u):
    """The same marginals as `draw`, read from unit-interval coordinates (one per non-'fix' entry, in key order)."""
    p, j = {}, 0
    for k, r in ranges.items():
        t = r[0]
        if t == 'fix':
            p[k] = r[1]
            continue
        x = float(u[j])
        j += 1
        if t == 'u':
            p[k] = float(r[1] + x * (r[2] - r[1]))
        elif t == 'log':
            p[k] = float(math.exp(math.log(r[1]) + x * (math.log(r[2]) - math.log(r[1]))))
        elif t == 'bool':
            p[k] = bool(x < 0.5)
        elif t == 'choice':
            p[k] = r[1][min(int(x * len(r[1])), len(r[1]) - 1)]
        elif t == 'int':
            p[k] = int(r[1] + min(int(x * (r[2] - r[1] + 1)), r[2] - r[1]))
        else:
            raise ValueError(r)
    return p


def _n_free(ranges):
    return sum(1 for r in ranges.values() if r[0] != 'fix')


def _scramble_seed(seed, family):
    """Per-family scramble seed: int(sha256(f'{stream_seed}:{family_id}')).  Families of equal dimension must not
    share unit points (that would correlate draws across families); pre-data correction to PREREG P10."""
    return int(hashlib.sha256(f'{int(seed)}:{family}'.encode()).hexdigest(), 16)


def _sobol_engine(d, seed):
    """scipy's scrambled Sobol engine (Owen-type scrambling, 30 bits), scrambled from `seed`."""
    from scipy.stats import qmc
    try:
        return qmc.Sobol(d=d, scramble=True, rng=np.random.default_rng(seed))
    except TypeError:                                                # scipy < 1.15 names the argument 'seed'
        return qmc.Sobol(d=d, scramble=True, seed=np.random.default_rng(seed))


def _sample_dev_sobol(family, n, seed, subtype, max_draws):
    """G2 PREREG P10. One scrambled-Sobol sequence per (family, seed), scrambled from `_scramble_seed`; points are taken in sequence order; a point
    that falls in a sealed region (H4t subtype, H2a band, H2b edge) or in the H0 test bucket is skipped, counted and
    logged, never returned; the stream stops at n accepted points.  The first m instances of an n-point stream are
    the m-point stream (PREREG index ranges 0-63, 64-127, 256-511 rely on this).

    Layout: coordinate 0 picks the subtype when it is not given (equal cells over ALL the family's subtypes, as in
    the generator; a sealed subtype's cell is skipped before any parameter is computed), then one coordinate per
    non-'fix' range entry in key order.  The dimension is fixed per family (the widest open subtype).

    Uniformity.  A Sobol sequence restricted to a region stays equidistributed on it, so the accepted points are
    uniform over the DEV region in the generator's measure (log-uniform where the range is log): rates are unbiased
    over the dev region, not over the generator (PREREG 0.1).  What is lost is the net structure: the n accepted
    points are not a 2^m net (n = 256 accepted is a prefix of a longer raw sequence that need not end on a power of
    two), per-coordinate balance is approximate, and the H0 bucket removes a hash-chosen 20 % irrespective of
    position, which adds an iid-like component to the error.  Spread stays no worse than independent draws (tested),
    so intervals that treat the points as independent remain conservative."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f'sobol mode needs a non-negative integer stream seed, got {seed!r}')
    if (family, subtype) in SEALED_SUBTYPES:
        raise SealedError(f'{family}.{subtype} is sealed ({SEALED_SUBTYPES[(family, subtype)]}): no dev instances exist')
    import scipy
    from . import registry
    fam = registry.get(family)
    subs = tuple(fam.subtypes) if fam.subtypes else (None,)
    pick = subtype is None and len(subs) > 1
    open_subs = [st for st in ((subtype,) if subtype is not None else subs) if (family, st) not in SEALED_SUBTYPES]
    if not open_subs:
        raise SealedError(f'{family}: every subtype is sealed')
    d = int(pick) + max(_n_free(fam.ranges(st)) for st in open_subs)
    sseed = _scramble_seed(seed, family)
    eng = _sobol_engine(max(d, 1), sseed)
    limit = int(max_draws or 200 * n + 200)
    out, skipped, rejected, accepted, draws = [], {}, [], [], 0
    block = 1 << max(int(n) - 1, 1).bit_length()                    # power-of-two blocks; totals stay powers of two
    while len(out) < n and draws < limit:
        pts = eng.random(block)
        block = draws + block                                        # next block doubles the total
        for u in pts:
            if len(out) >= n or draws >= limit:
                break
            idx = draws
            draws += 1
            if subtype is not None:
                st = subtype
            elif pick:
                st = subs[min(int(u[0] * len(subs)), len(subs) - 1)]
            else:
                st = subs[0]
            if (family, st) in SEALED_SUBTYPES:
                kind = 'H4t'
            else:
                p = _unit_to_params(fam.ranges(st), u[int(pick):])
                cl = classify(family, st, p)
                kind = cl['tags'][0][:3] if cl['sealed'] else None
                if kind is None:
                    try:
                        out.append(instance(family, p, st, origin='generated'))      # the gate; raises on H0 test
                        accepted.append(idx)
                        continue
                    except SealedError as e:
                        kind = 'H0' if 'H0 test' in str(e) else 'sealed'
            skipped[kind] = skipped.get(kind, 0) + 1
            rejected.append((idx, kind))
            _LOG.debug('sample_dev sobol %s seed=%d: point %d rejected (%s)', family, seed, idx, kind)
    stats = dict(draws=draws, skipped=skipped, mode='sobol', seed=int(seed), scramble_seed=sseed, dim=d, scipy=scipy.__version__,
                 accepted_index=accepted, rejected=rejected)
    _LOG.info('sample_dev sobol %s subtype=%s seed=%d dim=%d scipy=%s: accepted %d of %d points, rejected %d %s',
              family, subtype, seed, d, scipy.__version__, len(out), draws, len(rejected),
              json.dumps(skipped, sort_keys=True))
    if len(out) < n:
        raise RuntimeError(f'sample_dev sobol {family}: only {len(out)} of {n} dev points in {draws} Sobol points '
                           f'(skipped {skipped}); a short stream is not returned')
    return out, stats


def sample_dev(family, n, seed=0, subtype=None, max_draws=None, mode='iid'):
    """n training/dev instances of an open family. Draws that fall in a sealed region or in the H0 test bucket are
    skipped (they belong to the held-out stream).  Returns (instances, dict(draws, skipped)).

    mode='iid' (default, unchanged): numpy default_rng with rejection.
    mode='sobol' (G2 PREREG P10; the only mode G2 may use): scrambled Sobol in sequence order, see
    `_sample_dev_sobol`; the dict also carries mode, seed, dim, scipy, accepted_index (Sobol index of each returned
    instance) and rejected ([(Sobol index, kind)]); a stream that cannot reach n raises instead of returning short."""
    if family in SEALED_FAMILIES:
        raise SealedError(f'{family} is sealed ({SEALED_FAMILIES[family]}): no dev or training instances exist')
    if mode == 'sobol':
        return _sample_dev_sobol(family, n, seed, subtype, max_draws)
    if mode != 'iid':
        raise ValueError(f"mode must be 'iid' or 'sobol', got {mode!r}")
    from . import registry
    fam = registry.get(family)
    rng = np.random.default_rng([seed, int(hashlib.sha256(f'dev|{family}|{subtype}'.encode()).hexdigest()[:8], 16)])
    out, skipped, draws = [], {}, 0
    while len(out) < n and draws < (max_draws or 200 * n + 200):
        draws += 1
        st = subtype or fam.draw_subtype(rng)
        if (family, st) in SEALED_SUBTYPES:
            skipped['H4t'] = skipped.get('H4t', 0) + 1
            continue
        p = draw(fam.ranges(st), rng)
        try:
            out.append(instance(family, p, st, origin='generated'))
        except SealedError as e:
            k = 'H0' if 'H0 test' in str(e) else str(e).split('(')[1][:3]
            skipped[k] = skipped.get(k, 0) + 1
    return out, dict(draws=draws, skipped=skipped)


def sample_heldout(family, n, seed=0, subtype=None, *, unseal=None, purpose=''):
    """n held-out instances (only draws that ARE sealed, from a stream separate from sample_dev's). Logged."""
    ok = unseal == UNSEAL and bool(str(purpose).strip())
    _log('sample_heldout', family, subtype, ok, purpose, n=n)
    if not ok:
        raise SealedError('held-out access refused: pass unseal=splits.UNSEAL and a purpose')
    from . import registry
    fam = registry.get(family)
    rng = np.random.default_rng([seed, int(hashlib.sha256(f'heldout|{family}|{subtype}'.encode()).hexdigest()[:8], 16)])
    out, draws = [], 0
    while len(out) < n and draws < 200 * n + 200:
        draws += 1
        st = subtype or fam.draw_subtype(rng)
        p = draw(fam.ranges(st), rng)
        cl = classify(family, st, p)
        iid = instance_id(family, st, p)
        if cl['sealed'] or h0_bucket(iid) == 'test':
            out.append(Instance(family, st, p, iid, 'heldout', dict(cl, h0='test' if not cl['sealed'] else 'heldout')))
    return out

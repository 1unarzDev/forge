"""Versioned plan files: a stored body index is only meaningful with the library it was written against.

Why this exists (A3 REPORT 'Open', D0048 item 2): a body is stored as (arm index, base index) into Library.arms /
Library.bases.  The A2 recalibration kept one more arm (6528 against 6527), every arm index from 3358 up moved by
one, and AS1 read the G0.5 v1 plans with the new library: 3170 arm indices pointed at a neighbouring arm, silently.

Rule from A4 on: nothing indexes a library with stored indices unless the file carries a stamp and the stamp matches.

  stamp(L)            what a file must carry: catalogue, rule set (name + hash of every parameter), and the hash of
                      the index space (ordered arm keys, ordered base specs, type list)
  check(st, L, ...)   raises VersionMismatch unless the stamp matches the library (index space always; rules unless
                      rules='any' is asked for by name)
  PlanSet             plans + stamp + the key of every body used ((codes, tool, mount), base spec), so a file stays
                      readable after the library changes: bind(L) returns indices valid for L, either unchanged (same
                      index space) or re-mapped by key (remap=True, explicit), and refuses everything else
  PlanSet.load        refuses a file without a stamp (LegacyPlanFile)
  PlanSet.from_legacy the ONE sanctioned way to read an unstamped plans_*.pkl of G05: it needs the pool meta written
                      next to it (the arm and base lists of the library that produced the indices)
  stamp_pool / check_pool   the same for instance pools (their column tables carry 'a' and 'b' index arrays)

A plan is the dict G05/03_missions.py writes: scale, tight, mission, R, seqs = {robot: [(arm index, base index), ...]}.
"""
from __future__ import annotations
import hashlib
import pickle

SCHEMA = 1


class VersionMismatch(RuntimeError):
    pass


class LegacyPlanFile(VersionMismatch):
    pass


def arm_key(a):
    """Key of a library arm (ArmModel, None for 'no arm', or a stored (codes, tool, mount) triple)."""
    if a is None:
        return None
    if isinstance(a, (tuple, list)):
        return (tuple(a[0]), str(a[1]), str(a[2]))
    return (tuple(a.codes), a.tool, a.mount)


def base_key(b):
    """Key of a base: the BaseSpec fields as a plain tuple (a library base dict, a BaseSpec or a stored tuple)."""
    spec = b['spec'] if isinstance(b, dict) else b
    return tuple(tuple(x) if isinstance(x, (list, tuple)) else x for x in spec)


def _sha(obj):
    return hashlib.sha256(repr(obj).encode()).hexdigest()[:16]


def index_space(arm_keys, base_keys, types):
    """Hash of the ORDERED arm keys, base keys and type list: equal hashes = the same indices mean the same bodies."""
    return _sha((tuple(arm_keys), tuple(base_keys), tuple(types)))


def rules_name(P):
    """The rule-set name of a parameter object if it is exactly that registered set, else 'custom'."""
    if P.VERSION == 'v0':
        from .params import PARAMS_V0
        return 'v0' if P == PARAMS_V0 else 'custom'
    from .params import PARAMS_V1
    try:
        return P.RULES if P.RULES and P == PARAMS_V1.rules(P.RULES) else 'custom'
    except ValueError:
        return 'custom'


def stamp(L):
    from .params import TYPES
    P = L.P
    return dict(schema=SCHEMA, catalog=P.VERSION, rules=rules_name(P), rules_sha=P.rules_sha(),
                index_space=index_space([arm_key(a) for a in L.arms], [base_key(b) for b in L.bases], TYPES),
                n_arms=len(L.arms) - 1, n_bases=len(L.bases), winch=bool(L.winch))


def check(st, L, rules='same', what='file'):
    """Raise VersionMismatch unless stamp `st` matches library L.  rules: 'same' (default) = the rule set must be
    identical too; 'any' = only the index space has to match (say so in the caller: results then mix rule sets)."""
    if not st or 'index_space' not in st:
        raise LegacyPlanFile(f'{what} carries no library stamp: read it with PlanSet.from_legacy and its pool meta')
    now = stamp(L)
    if st['index_space'] != now['index_space']:
        raise VersionMismatch(f"{what} was written against another library (index space {st['index_space']}, {st.get('n_arms')} arms, "
                              f"rules {st.get('rules')}); this library is {now['index_space']}, {now['n_arms']} arms, rules {now['rules']}. "
                              f"Stored indices would point at other bodies. Re-map by key (PlanSet.bind(L, remap=True)) or rebuild the file.")
    if rules == 'same' and st.get('rules_sha') != now['rules_sha']:
        raise VersionMismatch(f"{what} was written under rules {st.get('rules')} ({st.get('rules_sha')}); this library is under "
                              f"{now['rules']} ({now['rules_sha']}). Pass rules='any' only if mixing rule sets is intended.")
    if rules not in ('same', 'any'):
        raise ValueError(rules)
    return now


def stamp_pool(meta, L):
    """Add the stamp to an instance-pool meta dict (G05/01_instances.py layout). Returns meta."""
    meta['stamp'] = stamp(L)
    return meta


def check_pool(pool, L, rules='same'):
    """Check a loaded pool file dict(pool=..., meta=...) against L.  A pool without a stamp is accepted only when its
    meta lists the arms and bases and they are, in order, those of L (then its indices are right by construction)."""
    meta = pool.get('meta', {})
    if 'stamp' in meta:
        return check(meta['stamp'], L, rules, 'pool')
    if 'arms' not in meta or 'bases' not in meta:
        raise LegacyPlanFile('pool carries neither a stamp nor its arm and base lists')
    from .params import TYPES
    sp = index_space([arm_key(a) for a in meta['arms']], [base_key(b) for b in meta['bases']], TYPES)
    if sp != stamp(L)['index_space']:
        raise VersionMismatch(f"pool was written against another library ({len(meta['arms']) - 1} arms; this one has {len(L.arms) - 1})")
    if rules == 'same':
        raise VersionMismatch("unstamped pool: its rule set is unknown; pass rules='any' to use its indices")
    return stamp(L)


def _bodies(plans):
    out = []
    for pl in plans:
        for seq in pl['seqs'].values():
            for body in seq:
                b = (int(body[0]), int(body[1]))
                if b not in out:
                    out.append(b)
    return out


class Bound:
    """Plans whose indices have been checked (or re-mapped) against one library.  .plans has the 03_missions layout."""

    def __init__(self, plans, L, how, source):
        self.plans, self.L, self.how, self.source = plans, L, how, source

    def bodies(self):
        """Distinct bodies in file order: [(arm index, base index)]."""
        return _bodies(self.plans)

    def transitions(self):
        """Distinct (scale, src or None, dst, cores) in file order; consecutive equal bodies are no transition."""
        rows, seen = [], set()
        for pl in self.plans:
            for seq in pl['seqs'].values():
                prev = None
                for body in seq:
                    body = (int(body[0]), int(body[1]))
                    if prev is not None and prev == body:
                        continue
                    if (prev, body) not in seen:
                        seen.add((prev, body)); rows.append((pl['scale'], prev, body, pl['R']))
                    prev = body
        return rows


class PlanSet:
    def __init__(self, plans, st, keys, source=''):
        self.plans, self.stamp, self.keys, self.source = list(plans), dict(st), dict(keys), source

    # ---- writing
    @classmethod
    def from_library(cls, plans, L, source=''):
        """Plans just produced with library L (indices are L's)."""
        keys = {b: (arm_key(L.arms[b[0]]), base_key(L.bases[b[1]])) for b in _bodies(plans)}
        return cls(plans, stamp(L), keys, source)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(dict(forge_planset=SCHEMA, stamp=self.stamp, keys=self.keys, plans=self.plans, source=self.source), f)

    # ---- reading
    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        if not (isinstance(d, dict) and d.get('forge_planset')):
            raise LegacyPlanFile(f'{path} is an unstamped plan file: read it with PlanSet.from_legacy(path, pool_meta)')
        return cls(d['plans'], d['stamp'], d['keys'], d.get('source') or str(path))

    @classmethod
    def from_legacy(cls, path, pool_meta, rules='legacy', types=None):
        """An unstamped plans_*.pkl together with the meta of the pool it was planned on (same run directory): the
        meta's arm and base lists ARE the index space of the stored indices.  types: the type list of that run
        (default: the current one; a pool written before a type was appended still maps by key)."""
        from .params import TYPES
        with open(path, 'rb') as f:
            plans = pickle.load(f)
        if isinstance(plans, dict) and plans.get('forge_planset'):
            raise ValueError(f'{path} is stamped: use PlanSet.load')
        ak = [arm_key(a) for a in pool_meta['arms']]
        bk = [base_key(b) for b in pool_meta['bases']]
        keys = {}
        for a, b in _bodies(plans):
            if not (0 <= a < len(ak) and 0 <= b < len(bk)):
                raise VersionMismatch(f'{path}: body ({a}, {b}) is outside the pool meta ({len(ak)} arms, {len(bk)} bases): wrong meta')
            keys[(a, b)] = (ak[a], bk[b])
        st = dict(schema=SCHEMA, catalog=None, rules=rules, rules_sha=None, index_space=index_space(ak, bk, types or TYPES),
                  n_arms=len(ak) - 1, n_bases=len(bk), winch=None, legacy=True)
        return cls(plans, st, keys, str(path))

    def bind(self, L, rules='same', remap=False):
        """Indices valid for library L.  Same index space: unchanged.  Another index space: refused, unless
        remap=True, in which case every body is looked up by its key and a body L does not have is an error.
        rules='same' also demands the identical rule set (a legacy file has none: it needs rules='any')."""
        now = stamp(L)
        if rules == 'same' and self.stamp.get('rules_sha') != now['rules_sha']:
            raise VersionMismatch(f"{self.source}: plans were made under rules {self.stamp.get('rules')} ({self.stamp.get('rules_sha')}), "
                                  f"the library is under {now['rules']} ({now['rules_sha']}). Pass rules='any' only if that is intended.")
        if rules not in ('same', 'any'):
            raise ValueError(rules)
        if self.stamp['index_space'] == now['index_space']:
            for (a, b), (ka, kb) in self.keys.items():           # belt and braces: the keys must agree as well
                if arm_key(L.arms[a]) != ka or base_key(L.bases[b]) != kb:
                    raise VersionMismatch(f'{self.source}: body ({a}, {b}) is {ka} in the file and {arm_key(L.arms[a])} in the library')
            return Bound(self.plans, L, 'same index space', self.source)
        if not remap:
            raise VersionMismatch(f"{self.source}: plans index another library (index space {self.stamp['index_space']}, "
                                  f"{self.stamp.get('n_arms')} arms; this library {now['index_space']}, {now['n_arms']} arms). "
                                  f"Stored indices would point at other bodies; bind(L, remap=True) re-maps them by key.")
        amap = {arm_key(a): i for i, a in enumerate(L.arms)}
        bmap = {base_key(b): i for i, b in enumerate(L.bases)}
        conv, missing = {}, []
        for body, (ka, kb) in self.keys.items():
            if ka not in amap or kb not in bmap:
                missing.append((body, ka, kb))
            else:
                conv[body] = (amap[ka], bmap[kb])
        if missing:
            raise VersionMismatch(f'{self.source}: {len(missing)} planned bodies do not exist in this library, first {missing[0]}')
        plans = [dict(pl, seqs={r: [conv[(int(x[0]), int(x[1]))] for x in seq] for r, seq in pl['seqs'].items()}) for pl in self.plans]
        n = sum(1 for k, v in conv.items() if k != v)
        return Bound(plans, L, f're-mapped by key ({n} of {len(conv)} bodies changed index)', self.source)

"""Row registry of the ported cross-fidelity table.  row() and skip() keep S1's signatures; they record a row instead
of running it.  Group of a row: GROUPS[family] (S1's family strings), or the terrain group a terrain row is declared
in.  A skip() belongs to the group of the row registered just before it (the order of S1's file)."""
from forge.analytic import v1_examples

T0 = {(e, q): v for e, q, ref, v, lvl in v1_examples.table()}
ROWS, SKIPS = [], []
GROUPS = {'arm: face-limited': 'arm', 'arm: joint-limited': 'arm', 'L-lin: rod side moment': 'arm', 'joint speed under load': 'arm',
          'boom': 'mech', 'L-lin: force and speed': 'mech', 'traction push': 'mech', 'tipping': 'mech', 'locomotion speed': 'mech',
          'winch': 'mech', 'docking': 'mech'}
_CUR = {'group': 'arm'}


def t0(ex, prefix):
    hit = [(k, v) for k, v in T0.items() if k[0] == ex and k[1].startswith(prefix)]
    assert len(hit) == 1, (ex, prefix, hit)
    return hit[0][0][1], float(hit[0][1])


def row(family, ex, prefix, fn, unit='', scale=1.0, rule=None, note='', group=None):
    q, a = t0(ex, prefix) if isinstance(prefix, str) else prefix
    g = group or GROUPS[family]
    _CUR['group'] = g
    ROWS.append(dict(group=g, family=family, example=ex, quantity=q, prefix=prefix if isinstance(prefix, str) else q,
                     T0=a, fn=fn, unit=unit, scale=scale, rule=rule, note=note))


def skip(ex, prefix, why, group=None):
    for (e, q), v in T0.items():
        if e == ex and q.startswith(prefix):
            SKIPS.append(dict(group=group or _CUR['group'], example=e, quantity=q, T0=float(v), reason=why, status='RUN-AFTER-TAG'))

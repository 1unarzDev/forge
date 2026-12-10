"""Value of an outcome (what is stored as the label) and the fitness the search climbs.

value    success * (1 - TIME_WEIGHT * t_read / T_h): a completed task is worth 1 at t = 0 and 0.5 at the horizon; a
         failed one 0.  (Energy and risk terms of the mission value are not in the pilot: no task plugs the power
         model in yet, TK1 finding 9.)
fitness  value for a success; for a failure SHAPE * progress in [0, SHAPE] with SHAPE < 0.5, so no failure outranks a
         success.  A guard trip costs GUARD_PEN; an impulsive push (F3 push report) costs IMPULSE_PEN because D0020
         makes such an outcome conditional on a T2 re-run.  Fitness is a search aid and is never reported as a label."""
from __future__ import annotations

TIME_WEIGHT = 0.5
SHAPE = 0.4
GUARD_PEN = 0.05
IMPULSE_PEN = 0.10


def guard_stats(o, name):
    return next((g['stats'] for g in o['guards'] if g['name'] == name), {})


def impulsive(o):
    return bool(guard_stats(o, 'push_report').get('impulsive', False))


def invalid(o):
    """An INVALID episode (D0092: a known simulator limitation was active): neither pass nor fail."""
    return o.get('status') == 'invalid' or o.get('success', False) is None


def value(o):
    """None for an INVALID episode: it has no value, and 0.0 would read as a failure."""
    if invalid(o):
        return None
    return (1.0 - TIME_WEIGHT * o['t_read'] / o['T_h']) if o['success'] else 0.0


def _frac(now, start, goal):
    return 0.0 if abs(goal - start) < 1e-9 else float(min(1.0, max(0.0, (now - start) / (goal - start))))


def progress(o):
    """Progress in [0, 1] from the success predicate's own read-out: o['detail'] at the end against o['detail0'], the
    same read-out taken before the controller started (absent: the family's nominal start)."""
    d, d0, fam, st, p = o.get('detail') or {}, o.get('detail0') or {}, o['family'], o.get('subtype'), o['params']
    if not d:
        return 0.0
    if fam == 'F8':
        return 0.7 * d.get('best_frac', 0.0) + 0.3 * min(d.get('dwell_s', 0.0), 1.0)
    if fam == 'F11':
        return _frac(d.get('face_err_deg', 90.0), 90.0, 0.0)
    if fam in ('F1', 'F3', 'F4', 'F12'):
        e0 = d0.get('err_m', p.get('D', 1.0))
        return _frac(d.get('err_m', e0), e0, 0.0)
    if fam == 'F2':
        return _frac(d['obj_x'], d0.get('obj_x', d['zone_x'] + 0.5), d['zone_x'])
    if fam in ('F5', 'F13'):
        goal = d.get('far_x', d.get('zone_x'))
        pr = _frac(d['rear_x'], d0.get('rear_x', goal - 1.0), goal)
        return pr * (1.0 if d.get('load_on_deck', True) else 0.5)
    if fam == 'F6' and st == 'valve':
        return _frac(d['err_deg'], d0.get('err_deg', d['target_deg']), 0.0)
    if fam == 'F6' and st == 'drawer':
        return _frac(d['travel_m'], 0.0, d['target_m'])
    if fam == 'F6' and st == 'door':
        return _frac(d['angle_deg'], 0.0, 80.0)
    if fam == 'F7':
        return _frac(d['lift_point_z'], d0.get('lift_point_z', 0.0), d['need'])
    return 0.0


def fitness(o):
    """Search signal only.  An INVALID episode gets 0.0 so that the search moves away from controller settings that run
    into the limitation; that is not a score of the episode: its record keeps status 'invalid' and value None."""
    if invalid(o):
        return 0.0
    if o['success']:
        return value(o) - (IMPULSE_PEN if impulsive(o) else 0.0)
    return max(0.0, SHAPE * progress(o) - (GUARD_PEN if o['reason'].startswith('guard') else 0.0))

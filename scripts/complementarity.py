"""Complementarity table (R9-R11): for every pair of base types and each attachment, what the latched pair (and the
unlatched pair as a coalition) can do that neither base can alone, from forge.cap.mech at the executor's settings
(surface mu from forge.mission.world.MU, connector mech.CONNECTOR, attachment on the pair's stronger base).

  python scripts/complementarity.py      # -> results/rules/complementarity.csv (per body), complementarity_pairs.csv
"""
import csv, itertools, math, os

import numpy as np

from forge.cap import mech, rules
from forge.cap.body import Body, Item
from forge.exec.fleet import MU_SLED, coalition_body, Unit
from forge.mission.world import MU
from forge.spec.catalog_v2 import BASES, G

KEYS = ('Bm435', 'Bm312', 'Bm117', 'Bbig')
ATTS = ('none', 'lifter', 'camera', 'deck', 'pack')
STRONG = ('Bm117', 'Bbig', 'Bm312', 'Bm435')        # executor BASE_ORDER: attachments go on the strongest base
CRATE = (0.6, 0.4)
PALLET = (1.2, 0.8)


def body(keys, att):
    cells = {(i, 0): k for i, k in enumerate(keys)}
    at = {}
    if att != 'none':
        i = min(range(len(keys)), key=lambda j: STRONG.index(keys[j]))
        at = {(i, 0): [att]}
    return Body(cells, at)


def with_item(b, P, dims, z=0.15):
    t = Body(dict(b.cells), {k: list(v) for k, v in b.attach.items()}, list(b.items), dict(b.stack))
    if P:
        t.items.append(Item(P, None, z, *dims))
    return t


def bisect(ok, lo=0.0, hi=400.0, it=34):
    if not ok(lo):
        return 0.0
    if ok(hi):
        return hi
    for _ in range(it):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if ok(m) else (lo, m)
    return lo


def tip_ok(b, th):
    return all(mech.tip_margin(b, th, d, mech.A_BRAKE) >= mech.TIP_MARGIN for d in ((1, 0), (-1, 0)))


def metrics(b, coal=None):
    """Capabilities of body b (a latched body) or, with coal = (units_a, units_b), of the unlatched coalition."""
    r = {}
    dry, dusty, wet = MU['dry'], MU['dusty'], MU['wet']
    if coal is None:
        r['v_flat'] = mech.speed(b, mu=dry)
        r['v_crate20'] = mech.speed(with_item(b, 20, CRATE), mu=dry) if mech.carry_ok(b, Item(20, None, 0.15, *CRATE)) else 0.0
        r['P_crate_flat'] = bisect(lambda P: mech.carry_ok(b, Item(P, None, 0.15, *CRATE))
                                   and mech.speed(with_item(b, P, CRATE), mu=dry) > 0)
        r['P_crate_10deg_dusty'] = bisect(lambda P: mech.carry_ok(b, Item(P, None, 0.15, *CRATE))
                                          and mech.speed(with_item(b, P, CRATE), math.radians(10), mu=dusty) > 0
                                          and tip_ok(with_item(b, P, CRATE), math.radians(10)))
        r['slope_dusty'] = bisect(lambda s: mech.speed(b, math.radians(s), mu=dusty) > 0 and tip_ok(b, math.radians(s)),
                                  0.0, 45.0)
        r['slope_wet_10kg'] = bisect(lambda s: mech.speed(with_item(b, 10, CRATE), math.radians(s), mu=wet) > 0
                                     and tip_ok(with_item(b, 10, CRATE), math.radians(s)), 0.0, 45.0)
        r['sled_kg'] = bisect(lambda D: mech.speed(b, 0.0, mu=dry, drawbar=D) > 0, 0.0, 3000.0) / (MU_SLED * G)
        r['gap_m'] = bisect(lambda g: mech.gap_ok(b, g, n_pos=200), 0.0, 1.5, 24)
        lx, ly, h = b.extent()
        r['width_m'] = min(lx, ly)
        r['height_m'] = h
        r['strafe'] = float(mech.speed(b, strafe=True, mu=dry) > 0)
        r['reach_5kg'] = mech.lift_reach(b, 5.0)
        r['totes_8kg'] = _totes(b, 8.0)
        r['wh'] = mech.energy_wh(b)
        r['P_pallet_flat'] = bisect(lambda P: mech.carry_ok(b, Item(P, None, 0.15, *PALLET))
                                    and mech.speed(with_item(b, P, PALLET), mu=dry) > 0)
    else:
        ua, ub = coal

        def coal_ok(P, dims):
            cb = coalition_body(ua, ub, Item(P, None, 0.15, *dims))
            return (mech.tip_margin(cb) >= mech.TIP_MARGIN and mech.wheel_load_ok(cb)
                    and mech.speed(cb, mu=dry) > 0)
        r['P_pallet_flat'] = bisect(lambda P: coal_ok(P, PALLET))
        r['P_litter_flat'] = bisect(lambda P: coal_ok(P, (2.0, 0.55)))
    return r


def _totes(b, m):
    k = b.slots()
    while k > 0:
        slots = [c for c in b.cells if c not in b.stack]
        t = Body(dict(b.cells), {kk: list(v) for kk, v in b.attach.items()},
                 [Item(m, slots[j % len(slots)], 0.15, 0.4, 0.3) for j in range(k)])
        if mech.tip_margin(t) >= mech.TIP_MARGIN and mech.wheel_load_ok(t):
            return k
        k -= 1
    return 0


HIGHER = ('v_flat', 'v_crate20', 'P_crate_flat', 'P_crate_10deg_dusty', 'slope_dusty', 'slope_wet_10kg', 'sled_kg',
          'gap_m', 'strafe', 'reach_5kg', 'totes_8kg', 'wh', 'P_pallet_flat')
LOWER = ('width_m', 'height_m')


def main():
    os.makedirs('results/rules', exist_ok=True)
    rows, pairs = [], []
    single = {}
    for k in KEYS:
        for att in ATTS:
            single[(k, att)] = metrics(body([k], att))
            rows.append(dict(body=k, att=att, kind='single', **{m: round(v, 3) for m, v in single[(k, att)].items()}))
    for a, b in itertools.combinations_with_replacement(KEYS, 2):
        for att in ATTS:
            pm = metrics(body([a, b], att))
            cm = metrics(None, coal=([Unit(0, a, [att] if att != 'none' else [])], [Unit(1, b)]))
            rows.append(dict(body=f'{a}+{b}', att=att, kind='latched', **{m: round(v, 3) for m, v in pm.items()}))
            rows.append(dict(body=f'{a}+{b}', att=att, kind='coalition', **{m: round(v, 3) for m, v in cm.items()}))
            # the attachment goes to whichever single uses it best; "neither alone" = max over the two singles
            sa = {m: max(single[(a, att)][m], single[(b, att)][m]) for m in HIGHER}
            sl = {m: min(single[(a, att)][m], single[(b, att)][m]) for m in LOWER}
            gains, losses = [], []
            for m in HIGHER:
                if pm[m] > sa[m] * 1.02 + 1e-6:
                    gains.append(f'{m} {pm[m]:.3g} (alone {sa[m]:.3g})')
                elif pm[m] < min(single[(a, att)][m], single[(b, att)][m]) * 0.98 - 1e-6:
                    losses.append(f'{m} {pm[m]:.3g} (alone {min(single[(a, att)][m], single[(b, att)][m]):.3g})')
            for m in LOWER:
                if pm[m] > sl[m] * 1.02 + 1e-6:
                    losses.append(f'{m} {pm[m]:.3g} (alone {sl[m]:.3g})')
            if cm['P_pallet_flat'] > max(pm['P_pallet_flat'], sa['P_pallet_flat']) * 1.02 + 1e-6:
                gains.append(f'coalition pallet {cm["P_pallet_flat"]:.3g} kg (latched {pm["P_pallet_flat"]:.3g})')
            if cm['P_litter_flat'] > 0:
                gains.append(f'coalition litter {cm["P_litter_flat"]:.3g} kg (latched/alone 0)')
            pairs.append(dict(pair=f'{a}+{b}', att=att, gains='; '.join(gains), losses='; '.join(losses)))
            print(f'{a}+{b} {att}: + {"; ".join(gains)} | - {"; ".join(losses)}', flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('body', 'att', 'kind'), k))
    with open('results/rules/complementarity.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open('results/rules/complementarity_pairs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)


if __name__ == '__main__':
    main()

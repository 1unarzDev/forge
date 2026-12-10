"""Summarise scripts/attrib_dev.py outputs into the per-family attribution table (B2).

  python scripts/attrib_summary.py results/dev/attrib      # -> results/dev/attrib_family.csv, attrib_windows_sum.csv
"""
import ast, csv, sys
from collections import defaultdict

import numpy as np

pre = sys.argv[1] if len(sys.argv) > 1 else 'results/dev/attrib'


def load(name):
    try:
        with open(f'{pre}_{name}.csv') as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


tasks, ceil, wins = load('tasks'), load('ceiling'), load('windows')
FAM = ('move_small', 'crate', 'pallet', 'litter', 'reach', 'inspect', 'tow')
seeds = sorted({int(r['seed']) for r in (ceil or tasks or wins)})
methods = sorted({r['method'] for r in tasks if not r['method'].startswith('menu')})
menus = sorted({r['method'] for r in tasks if r['method'].startswith('menu')})
# only seeds every source has
for m in methods + menus:
    seeds = [s for s in seeds if any(int(r['seed']) == s and r['method'] == m for r in tasks)]
S = set(seeds)
print(f'seeds used: {seeds}')
NB = max(sum(ast.literal_eval(m[4:])) for m in menus) if menus else 8      # fleet size
ONE, SING = f'menu[{NB}]', 'menu[' + ','.join(['1'] * NB) + ']'
if menus and ONE not in menus:                  # > 10 bases: the fewest-bodies partition of the k x m family
    ONE = min(menus, key=lambda m: len(ast.literal_eval(m[4:])))

worth = defaultdict(float)
cnt = defaultdict(int)
ceilv = defaultdict(float)
singv = defaultdict(float)
for r in ceil:
    if int(r['seed']) not in S:
        continue
    f = r['family']
    worth[f] += float(r['worth'])
    cnt[f] += 1
    ceilv[f] += min(float(r['ceiling']), float(r['worth']))
    singv[f] += min(float(r['single']), float(r['worth']))

val = defaultdict(float)            # (method, family) -> value
merged = defaultdict(float)         # (method, family) -> value of tasks served by a latched or coalition job
for r in tasks:
    if int(r['seed']) not in S:
        continue
    k = (r['method'], r['family'])
    v = float(r['value'])
    val[k] += v
    if any(x in r['kinds'] for x in ('latched', 'coalition')):
        merged[k] += v

# menu oracle per mission (the best fixed partition on that mission) and the parallelism spectrum by #bodies
mtot = defaultdict(float)
for r in tasks:
    if r['method'].startswith('menu') and int(r['seed']) in S:
        mtot[(int(r['seed']), r['method'])] += float(r['value'])
oracle = {s: max(menus, key=lambda m: mtot[(s, m)]) for s in seeds}
for r in tasks:
    if r['method'].startswith('menu') and int(r['seed']) in S and r['method'] == oracle[int(r['seed'])]:
        val[('menu-oracle', r['family'])] += float(r['value'])
        if any(x in r['kinds'] for x in ('latched', 'coalition')):
            merged[('menu-oracle', r['family'])] += float(r['value'])
nb = lambda m: len(ast.literal_eval(m[4:]))
best_by_nb = {}
for b in range(1, NB + 1):
    ms = [m for m in menus if nb(m) == b]
    if not ms:
        continue
    for s in seeds:
        mb = max(ms, key=lambda m: mtot[(s, m)])
        for r in tasks:
            if int(r['seed']) == s and r['method'] == mb:
                best_by_nb[(b, r['family'])] = best_by_nb.get((b, r['family']), 0.0) + float(r['value'])

allm = [m for m in ('alns-greedy', 'splitmerge-rollout', 'splitmerge-greedy', 'auction', 'ssi', 'alns-ssi-frozen',
                    'coalition', 'singles', 'menu-oracle') if m in methods + ['menu-oracle']]
REF = next(m for m in ('alns-greedy', 'splitmerge-rollout', 'splitmerge-greedy') if m in methods)
print('reference method:', REF)
fams = [f for f in FAM if cnt[f]] + ['ALL']
for d in (worth, cnt, ceilv, singv):
    d['ALL'] = sum(d[f] for f in FAM)
for m in allm + [ONE, SING]:
    for d in (val, merged):
        d[(m, 'ALL')] = sum(d[(m, f)] for f in FAM)
for b in range(1, NB + 1):
    best_by_nb[(b, 'ALL')] = sum(best_by_nb.get((b, f), 0.0) for f in FAM)

rows = []
W = worth['ALL']
for f in fams:
    r = dict(family=f, tasks=cnt[f], worth=round(worth[f], 1), worth_share=round(worth[f] / W, 3),
             unreachable=round((worth[f] - ceilv[f]) / worth[f], 3),
             needs_merge=round((ceilv[f] - singv[f]) / worth[f], 3))
    for m in allm + [ONE, SING]:
        r[f'got_{m}'.replace(ONE, 'menu[one]').replace(SING, 'menu[singles]')] = round(val[(m, f)] / worth[f], 3)
    for m in (REF, 'menu-oracle'):
        r[f'merged_{m}'] = round(merged[(m, f)] / worth[f], 3)
    for b in range(1, NB + 1):
        r[f'best_{b}bodies'] = round(best_by_nb.get((b, f), 0.0) / worth[f], 3)
    r['split_gain_vs_one_body'] = round((val[(REF, f)] - val[(ONE, f)]) / worth[f], 3)
    r['merge_gain_vs_singles'] = round((val[(REF, f)] - val[(SING, f)]) / worth[f], 3)
    r['ref_minus_ssi_pts'] = round(100 * (val[(REF, f)] - val[('ssi', f)]) / W, 2)
    rows.append(r)
with open(f'{pre}_family.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
cols = ['family', 'tasks', 'worth_share', 'unreachable', 'needs_merge', 'got_' + REF, 'got_splitmerge-greedy',
        'got_ssi', 'got_menu-oracle', 'got_singles', 'got_menu[one]', 'merged_' + REF, 'split_gain_vs_one_body', 'ref_minus_ssi_pts',
        'merge_gain_vs_singles']
print(' '.join(f'{c[:14]:>14s}' for c in cols))
for r in rows:
    print(' '.join(f'{str(r.get(c, "")):>14s}' for c in cols))
print('best fixed partition with b bodies (share of worth):')
for r in rows:
    print(f'  {r["family"]:12s}', ' '.join(f'{r[f"best_{b}bodies"]:.3f}' for b in range(1, NB + 1)
                                           if any(rr[f"best_{b}bodies"] for rr in rows)))
print('oracle partitions:', sorted(oracle.items()))

# needs-merge value by the size and kind of the smallest-best isolated body (ceiling oracle)
nm = defaultdict(float)
for r in ceil:
    if int(r['seed']) not in S:
        continue
    gap = min(float(r['ceiling']), float(r['worth'])) - min(float(r['single']), float(r['worth']))
    if gap > 1e-9:
        n = int(r['best_n'])
        nm[(r['best_kind'], '2' if n <= 2 else '3-4' if n <= 4 else '5-6' if n <= 6 else '7+')] += gap
print('needs-merge value by best isolated body (share of all worth):',
      ', '.join(f'{k}/{n}: {v / W:.3f}' for (k, n), v in sorted(nm.items())))

# windows: how often the best fixed partition changes between arrival windows
for mode in sorted({r.get('mode', 'equal') for r in wins}):
    by = defaultdict(dict)
    wv = defaultdict(float)
    for r in wins:
        if r.get('mode', 'equal') != mode or int(r['seed']) not in S:
            continue
        s, k = int(r['seed']), int(r['window'])
        by[(s, k)][r['partition']] = float(r['value'])
        wv[(s, k)] = float(r['worth'])
    changes = pairs = 0
    regret_or = regret_w0 = regret_prev = tot = tot_pairs = 0.0
    nbest = []
    out = []
    for s in sorted({s for s, _ in by}):
        ks = sorted(k for ss, k in by if ss == s)
        prev = None
        orc = oracle.get(s)
        orc_p = str(tuple(ast.literal_eval(orc[4:]))) if orc else None
        w0best = None
        for k in ks:
            d = by[(s, k)]
            top = max(d.values())
            best = {p for p, v in d.items() if v >= top - 1e-6}
            nbest.append(len(best))
            if prev is not None:
                pairs += 1
                changes += not (best & prev)
                regret_prev += top - max(d[p] for p in prev)      # keep the previous window's best partition
                tot_pairs += wv[(s, k)]
            if w0best is None:
                w0best = max(d, key=d.get)
            regret_or += top - d.get(orc_p, top) if orc_p else 0.0
            regret_w0 += top - d[w0best]
            tot += wv[(s, k)]
            out.append(dict(seed=s, mode=mode, window=k, n_best=len(best), best=' | '.join(sorted(best))[:200],
                            value_best=round(top, 2), worth=wv[(s, k)],
                            value_oracle_partition=round(d.get(orc_p, float('nan')), 2) if orc_p else ''))
            prev = best
    with open(f'{pre}_windows_sum_{mode}.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'windows[{mode}]: best-partition set changes in {changes}/{pairs} consecutive window pairs '
          f'({len(out)} windows, {len({o["seed"] for o in out})} seeds); median ties {np.median(nbest):.0f} of '
          f'{len(menus)}; regret per window (share of window worth): mission-oracle partition {regret_or / tot:.3f}, '
          f'window-0 best {regret_w0 / tot:.3f}, previous window best {regret_prev / max(tot_pairs, 1e-9):.3f}')

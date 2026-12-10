"""Analysis for the fresh evaluation (docs/BENCHMARKS.md §Final evaluation). Written and dry-run on dev outputs before
the method tag; run unchanged on the fresh CSVs.

  python scripts/analyze_final.py 'results/final/paper-method-v1/*/shard*.csv' --pool final8b=final8 \
      --planned final8=96 --planned final8+final8b=144 --contrast final8:final8off \
      --out results/final/paper-method-v1/analysis.md
  python scripts/analyze_final.py results/dist/m8v2/shard0.csv --dev        # dev dry run (mixed commits allowed)

Input: bench CSVs (bench_auction, bench_baselines, bench_fixed) or `.partial` jsonl. Columns used: mission, seed,
bases, method, frac (+ value, tasks_done, n_tasks, secs, commit, meta, fam, regime, side, fault counters).
Grouping: a batch is the CSV's directory name (one condition per directory; --pool A=B merges batch A into B, e.g. the
second 8-base fresh block into the first); within a batch, rows with a `regime` column (bench_fixed) form one group per
regime. Rows are keyed (group, bases, seed, method); arm names are unique across bench_fixed's sides (a clash raises).
bench_fixed writes {dir}/{regime}/fix.csv + mod.csv, so final8/F0onA and final8b/F0onA pool by name.
Integrity (errors unless --dev): a duplicate key with a different frac; more than one commit in a group; a group mixing
world / faults / exact_keys / connector / world_kw / t_dock / p_dock (the `meta` column). Unparsable rows are counted.
Output per (group, bases):
  - ladder: per-method n, mean frac, SD, tasks-done share, mean and max seconds, commits;
  - every COMPARISONS pair present: paired n vs planned n (--planned), mean Δ in points (100 × frac), 95 % percentile
    bootstrap CI over missions (10,000 resamples, RNG seed 0; a t interval is added when n < 20), SD, W/T/L
    (|Δ| < 0.05 points is a tie), bootstrap two-sided p and Holm-adjusted p over the non-primary comparisons of the
    group; when a forge arm misses planned missions, a sensitivity line with frac 0 for its missing missions;
  - EQUIVALENCE pairs: 90 % CI against the stated margin (TOST);
  - regime map (per-family value share, paired per-family Δ for REGIME pairs), physical-layer counters, missing cells;
  - --contrast A:B: per method in both batches, the paired difference A − B (e.g. the physical layer on vs off).
Nothing here is chosen from the data: comparisons, primaries, margins, the tie threshold, the bootstrap and its seed are
fixed before the method tag."""
import argparse
import csv
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

# (arm, comparator, plan row). PRIMARY rows are reported without multiplicity adjustment (named in the plan);
# every other comparison of a group is Holm-adjusted.
COMPARISONS = [
    ('alns-greedy', 'ssi', 'F1'), ('alns-greedy', 'menu-oracle', 'F1'), ('alns-greedy', 'menu', 'F1'),
    ('alns-greedy', 'itags', 'F1'), ('alns-greedy', 'price-sm', 'F1'),
    ('reshape-ssi-known', 'ssi', 'F1'), ('reshape-ssi-known', 'menu-oracle', 'F1'),
    ('alns-greedy', 'fixed-alns', 'F1-fixed'), ('alns-greedy', 'big-alns', 'F1-fixed'),
    ('alns-greedy', 'mono-menu-oracle', 'F1-fixed'), ('alns-greedy', 'modular-menu-oracle', 'F1-fixed'),
    ('alns-greedy', 'alns-ssi-frozen', 'F2'), ('alns-greedy-kit', 'alns-ssi-frozen', 'F2b'),
    ('alns-greedy', 'alns-greedy-kit', 'F2b'), ('splitmerge-greedy', 'splitmerge-greedy-kit', 'F2b'),
    ('splitmerge-greedy', 'ssi', 'F3'), ('splitmerge-rollout', 'splitmerge-greedy', 'F3'),
    ('alns-greedy', 'splitmerge-rollout', 'F3'), ('splitmerge-greedy', 'random-sm', 'F3'),
    ('splitmerge-greedy', 'singles', 'F3'), ('random-sm', 'singles', 'F3'), ('ssi', 'singles', 'F3'),
    ('splitmerge-greedy-all', 'splitmerge-greedy', 'F3b'), ('alns-greedy-all', 'alns-greedy', 'F3b'),
]
PRIMARY = {('alns-greedy', 'ssi'), ('alns-greedy', 'fixed-alns'), ('alns-greedy', 'alns-ssi-frozen')}
EQUIVALENCE = [('reshape-ssi-known', 'alns-greedy', 2.0)]      # margin in points (TOST, 90 % CI inside ±margin)
FORGE = {'alns-greedy', 'reshape-ssi-known', 'splitmerge-greedy', 'splitmerge-rollout', 'splitmerge-greedy-all',
         'alns-greedy-all', 'alns-greedy-kit', 'splitmerge-greedy-kit'}
REGIME = [('alns-greedy', 'ssi'), ('alns-greedy', 'menu-oracle'), ('alns-greedy', 'alns-ssi-frozen'),
          ('alns-greedy', 'fixed-alns')]
FX = ('faults', 'dock_aborts', 'shortfalls', 'broken')
META_FIXED = ('world', 'faults', 'exact_keys', 'connector', 'world_kw', 't_dock', 'p_dock')
B, TIE, RNG_SEED = 10_000, 0.0005, 0
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20,
        12: 2.18, 13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09}


class Integrity(RuntimeError):
    pass


def load(paths, pool, dev):
    rows, dup, bad, conflicts = {}, 0, 0, []
    for p in paths:
        batch = os.path.basename(os.path.dirname(os.path.abspath(p)))
        batch = pool.get(batch, batch)
        with open(p) as fh:
            src = [json.loads(x) for x in fh if x.strip()] if p.endswith('.partial') else list(csv.DictReader(fh))
        for r in src:
            r = {k: (v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v))
                 for k, v in r.items()}
            try:
                g = (batch, r.get('regime') or '-')
                k = (g, int(r['bases']), int(r['seed']), r['method'])        # arm names are unique across sides
                r['frac'] = float(r['frac'])
                if not math.isfinite(r['frac']):
                    raise ValueError
            except (KeyError, ValueError, TypeError):
                bad += 1
                continue
            if k in rows:
                dup += 1
                if abs(rows[k]['frac'] - r['frac']) > 1e-9:
                    conflicts.append(f'{k}: {rows[k]["frac"]} vs {r["frac"]}')
            rows[k] = r
    if conflicts and not dev:
        raise Integrity(f'{len(conflicts)} duplicate keys with different frac, e.g. {conflicts[:3]}')
    return rows, dup, bad, conflicts


def boot_means(d, rng):
    n = len(d)
    return sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))


def mean(x):
    return sum(x) / len(x) if x else float('nan')


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else float('nan')


def pct(ms, q):
    return ms[min(len(ms) - 1, max(0, int(q * len(ms))))]


def stats(d):
    ms = boot_means(d, random.Random(RNG_SEED))
    p = min(1.0, 2 * min(sum(m <= 0 for m in ms), sum(m >= 0 for m in ms)) / len(ms))
    return dict(lo=pct(ms, 0.025), hi=pct(ms, 0.975), lo90=pct(ms, 0.05), hi90=pct(ms, 0.95), p=p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def fams(r):
    return {k: float(v) for k, _, v in (x.partition('=') for x in (r.get('fam') or '').split()) if v}


def meta_of(r):
    try:
        m = json.loads(r.get('meta') or '{}')
    except json.JSONDecodeError:
        return {}
    return {k: m.get(k) for k in META_FIXED if k in m}


def paired(M, x, y, get=lambda r: r['frac']):
    ss = sorted(s for s in set(M[x]) & set(M[y]) if get(M[x][s]) is not None and get(M[y][s]) is not None)
    return ss, [100 * (get(M[x][s]) - get(M[y][s])) for s in ss]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='+')
    ap.add_argument('--out', default='')
    ap.add_argument('--pool', action='append', default=[], help='A=B: rows of batch A count as batch B')
    ap.add_argument('--planned', action='append', default=[], help='batch=n: planned missions per arm')
    ap.add_argument('--contrast', action='append', default=[], help='A:B: per-method paired difference A − B')
    ap.add_argument('--share', action='append', default=[],
                    help='SRC:DST1,DST2: copy the arms of group SRC (batch name) into groups DST* where absent '
                         '(bench_fixed: modular F0on arms paired with the F0onA / F0onb fixed designs)')
    ap.add_argument('--dev', action='store_true', help='dry run: integrity problems are reported, not raised')
    a = ap.parse_args()
    pool = dict(x.split('=') for x in a.pool)
    planned = {k.split('+')[-1] if '+' in k else k: int(v) for k, v in (x.split('=') for x in a.planned)}
    paths = sorted({p for g in a.csv for p in (glob.glob(g) or [g])})
    rows, dup, bad, conflicts = load(paths, pool, a.dev)
    out = [f'# Analysis ({len(rows)} rows from {len(paths)} files; {dup} duplicate keys ({len(conflicts)} with a '
           f'different frac); {bad} unparsable rows)', '']
    if conflicts:
        out += ['**Conflicting duplicates (dev mode):** ' + '; '.join(conflicts[:5]), '']
    groups = defaultdict(lambda: defaultdict(dict))
    for (g, b, s, m), r in rows.items():
        groups[(g, b)][m][s] = r
    for sh in a.share:
        src, dsts = sh.split(':')
        for (g, b) in list(groups):
            if g[0] != src:
                continue
            for dst in dsts.split(','):
                tgt = [k for k in groups if k[0][0] == dst and k[1] == b]
                for k in tgt or [((dst, g[1]), b)]:
                    for m, v in groups[(g, b)].items():
                        groups[k].setdefault(m, v)
    problems = []
    for (g, b) in sorted(groups):
        M = groups[(g, b)]
        name = g[0] + ('' if g[1] == '-' else f' / {g[1]}')
        allseeds = sorted(set().union(*[set(v) for v in M.values()]))
        commits = sorted({r.get('commit', '?') for v in M.values() for r in v.values()})
        metas = sorted({json.dumps(meta_of(r), sort_keys=True) for v in M.values() for r in v.values()})
        if len(commits) > 1:
            problems.append(f'{name}: {len(commits)} commits {commits}')
        if len([m for m in metas if m != '{}']) > 1:
            problems.append(f'{name}: mixed run settings {metas}')
        n_plan = planned.get(g[0])
        out += [f'## {name}: {b} bases ({len(allseeds)} missions{f", planned {n_plan}" if n_plan else ""})', '',
                f'commits {commits}; settings {metas}', '',
                '| method | n | mean frac | SD | tasks share | mean s | max s |', '|---|---|---|---|---|---|---|']
        for m in sorted(M, key=lambda m: -mean([r['frac'] for r in M[m].values()])):
            f = [r['frac'] for r in M[m].values()]
            ts = [float(r['tasks_done']) / float(r['n_tasks']) for r in M[m].values()
                  if r.get('tasks_done') and r.get('n_tasks') and float(r['n_tasks']) > 0]
            se = [float(r['secs']) for r in M[m].values() if r.get('secs')]
            out.append(f'| {m} | {len(f)} | {mean(f):.4f} | {sd(f):.4f} | {mean(ts):.3f} | {mean(se):.0f} | '
                       f'{max(se) if se else float("nan"):.0f} |')
        res, missing = [], []
        for x, y, row in COMPARISONS:
            if x not in M or y not in M:
                missing.append(f'{x} vs {y}')
                continue
            ss, d = paired(M, x, y)
            if len(d) < 2:
                missing.append(f'{x} vs {y} (n={len(d)})')
                continue
            st = stats(d)
            w, l = sum(v > 100 * TIE for v in d), sum(v < -100 * TIE for v in d)
            res.append(dict(x=x, y=y, row=row, d=d, ss=ss, w=w, l=l, **st, primary=(x, y) in PRIMARY))
        adj = holm([r['p'] for r in res if not r['primary']])
        it = iter(adj)
        out += ['', '| row | arm | comparator | n (planned) | Δ points | 95 % CI | SD | W/T/L | p | Holm p |',
                '|---|---|---|---|---|---|---|---|---|---|']
        for r in res:
            n = len(r['d'])
            ci = f"[{r['lo']:+.2f}, {r['hi']:+.2f}]"
            if n < 20:
                h = T975[n - 1] * sd(r['d']) / math.sqrt(n)
                ci += f" (t: ±{h:.2f})"
            hp = '(primary)' if r['primary'] else f'{next(it):.4f}'
            out.append(f"| {r['row']} | {r['x']} | {r['y']} | {n} ({n_plan or '–'}) | {mean(r['d']):+.2f} | {ci} | "
                       f"{sd(r['d']):.2f} | {r['w']}/{n - r['w'] - r['l']}/{r['l']} | {r['p']:.4f} | {hp} |")
            if r['x'] in FORGE:
                miss = [s for s in M[r['y']] if s not in M[r['x']]]
                if miss:
                    d0 = r['d'] + [100 * (0.0 - M[r['y']][s]['frac']) for s in miss]
                    out.append(f"|   ↳ sensitivity: {r['x']} missing {len(miss)} missions scored 0 | | | {len(d0)} | "
                               f"{mean(d0):+.2f} | | | | | |")
        for x, y, mg in EQUIVALENCE:
            if x in M and y in M:
                ss, d = paired(M, x, y)
                if len(d) >= 2:
                    st = stats(d)
                    ok = -mg < st['lo90'] and st['hi90'] < mg
                    out.append(f'\nEquivalence {x} vs {y} (margin ±{mg} points): 90 % CI [{st["lo90"]:+.2f}, '
                               f'{st["hi90"]:+.2f}] → {"equivalent" if ok else "not shown equivalent"} (n={len(d)})')
        if missing:
            out += ['', 'Comparisons not in this group: ' + '; '.join(missing)]
        F = sorted(set().union(*[set(fams(r)) for v in M.values() for r in v.values()]))
        if F:
            out += ['', 'Regime map: mean value share per task family', '',
                    '| method | ' + ' | '.join(F) + ' |', '|---' * (len(F) + 1) + '|']
            for m in sorted(M):
                out.append(f'| {m} | ' + ' | '.join(f'{mean([fams(r)[k] for r in M[m].values() if k in fams(r)]):.3f}'
                                                    for k in F) + ' |')
            for x, y in REGIME:
                if x in M and y in M:
                    cells = []
                    for k in F:
                        _, d = paired(M, x, y, lambda r: fams(r).get(k))
                        if len(d) >= 2:
                            st = stats(d)
                            cells.append(f"{mean(d):+.1f} [{st['lo']:+.1f}, {st['hi']:+.1f}]")
                        else:
                            cells.append('–')
                    out.append(f'| Δ {x} − {y} (points) | ' + ' | '.join(cells) + ' |')
        out += ['', '| method | ' + ' | '.join(FX) + ' | missing missions |', '|---' * (len(FX) + 2) + '|']
        for m in sorted(M):
            vals = [mean([float(r[k]) for r in M[m].values() if r.get(k) not in (None, '')]) for k in FX]
            miss = [s for s in allseeds if s not in M[m]]
            out.append(f'| {m} | ' + ' | '.join(f'{v:.2f}' for v in vals) + f' | {len(miss)} {miss[:6]} |')
        out.append('')
    for c in a.contrast:
        A, Bn = c.split(':')
        out += [f'## Contrast {A} − {Bn} (same missions, same method)', '',
                '| bases | method | n | Δ points | 95 % CI | W/T/L |', '|---|---|---|---|---|---|']
        for (g, b) in sorted(groups):
            if g[0] != A or (( Bn, g[1]), b) not in groups:
                continue
            MA, MB = groups[(g, b)], groups[((Bn, g[1]), b)]
            for m in sorted(set(MA) & set(MB)):
                ss = sorted(set(MA[m]) & set(MB[m]))
                d = [100 * (MA[m][s]['frac'] - MB[m][s]['frac']) for s in ss]
                if len(d) >= 2:
                    st = stats(d)
                    w, l = sum(v > 100 * TIE for v in d), sum(v < -100 * TIE for v in d)
                    out.append(f"| {b} | {m} | {len(d)} | {mean(d):+.2f} | [{st['lo']:+.2f}, {st['hi']:+.2f}] | "
                               f"{w}/{len(d) - w - l}/{l} |")
        out.append('')
    if problems:
        out = ['**Integrity problems:** ' + '; '.join(problems), ''] + out
    text = '\n'.join(out)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(text + '\n')
    print(text)
    if problems and not a.dev:
        raise Integrity('; '.join(problems))


if __name__ == '__main__':
    sys.exit(main())

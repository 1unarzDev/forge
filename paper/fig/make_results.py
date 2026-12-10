"""Main-result figure and table rows from final result CSVs (columns: mission, method, frac[, secs]).

    python paper/fig/make_results.py results/final/*.csv --ours alns-greedy [--draft] [--out paper/fig/results]

Writes <out>.pdf (paired difference ours - method per mission, mean with a 95 % t interval, wins/ties/losses) and
<out>_rows.tex (one LaTeX table row per method: label & mean +- s.e. & paired diff +- s.e., W/T/L), and prints the
same numbers for paper/NUMBERS.md. First file wins on duplicate (mission, method) rows, as in scripts/summarize.py.
--draft stamps the figure "DRAFT" so a dev result can never be mistaken for a paper number.
"""
import argparse
import csv
import math
import os

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {
    'alns-greedy': 'ALNS split/merge (ours)', 'splitmerge-rollout': 'rollout split/merge',
    'splitmerge-greedy': 'greedy split/merge', 'menu-oracle': 'menu, per-mission oracle', 'menu-tuned': 'menu, tuned',
    'price-sm': 'price-based merge/split', 'ssi': 'SSI auction', 'itags': 'ITAGS-style', 'coalition': 'coalition',
    'random-sm': 'random split/merge', 'singles': 'singles', 'alns-ssi-frozen': 'ALNS on frozen SSI bodies',
    'auction': 'split/merge auction',
}
INK, INK2, GRID, BLUE = '#1a1a1a', '#6b6b6b', '#e3e3e3', '#1b64be'

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--ours', default='alns-greedy')
ap.add_argument('--draft', action='store_true')
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
a = ap.parse_args()

rows, seen = [], set()
for f in a.files:
    with open(f) as fh:
        for r in csv.DictReader(fh):
            k = (r['mission'], r['method'])
            if k not in seen:
                seen.add(k)
                rows.append(r)
methods = list(dict.fromkeys(r['method'] for r in rows))
val = {m: {r['mission']: float(r['frac']) for r in rows if r['method'] == m} for m in methods}
ours = val[a.ours]
res = []
for m in methods:
    v = np.array(list(val[m].values()))
    se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
    if m == a.ours:
        res.append((m, v.mean(), se, None))
        continue
    ks = sorted(set(val[m]) & set(ours))
    d = np.array([ours[k] - val[m][k] for k in ks])
    dse = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    h = stats.t.ppf(0.975, len(d) - 1) * dse if len(d) > 1 else 0.0
    wtl = (int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum()))
    res.append((m, v.mean(), se, (d.mean(), dse, h, wtl, len(d))))
res.sort(key=lambda x: -x[1])

with open(a.out + '_rows.tex', 'w') as f:
    for m, mu, se, p in res:
        lab = LABELS.get(m, m)
        diff = '--' if p is None else f'{p[0]:+.3f}$\\pm${p[1]:.3f}, {p[3][0]}/{p[3][1]}/{p[3][2]}'
        f.write(f'{lab} & {mu:.3f}$\\pm${se:.3f} & {diff} \\\\\n')
for m, mu, se, p in res:
    print(f'{m:22s} {mu:.4f} ± {se:.4f}' + ('' if p is None else
          f'   ours - m {p[0]:+.4f} ± {p[1]:.4f} (95% ±{p[2]:.4f}) W/T/L {p[3]} n={p[4]}'))

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 7.5, 'pdf.fonttype': 42})
others = [x for x in res if x[3] is not None][::-1]
fig, ax = plt.subplots(figsize=(3.45, 0.22 * len(others) + 0.6), constrained_layout=True)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(INK2)
ax.tick_params(colors=INK2, labelcolor=INK, labelsize=7, width=0.6, length=2.5)
ax.grid(True, axis='x', color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
ax.axvline(0, color=INK2, lw=0.8)
for i, (m, mu, se, p) in enumerate(others):
    ax.plot([p[0] - p[2], p[0] + p[2]], [i, i], color=BLUE, lw=1.6, solid_capstyle='round')
    ax.plot(p[0], i, 'o', color=BLUE, ms=4.5, mec='white', mew=0.8)
    ax.text(1.0, i, f'{p[3][0]}/{p[3][1]}/{p[3][2]}', transform=ax.get_yaxis_transform(), ha='left', va='center',
            fontsize=6.5, color=INK2)
ax.set_yticks(range(len(others)))
ax.set_yticklabels([LABELS.get(x[0], x[0]) for x in others])
ax.set_xlabel('ours $-$ method, value share (95 % CI)', color=INK)
ax.text(1.0, len(others) - 0.35, 'W/T/L', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=6.5, color=INK2)
if a.draft:
    ax.text(0.5, 0.5, 'DRAFT', transform=ax.transAxes, fontsize=28, color='red', alpha=0.25, ha='center',
            va='center', rotation=20)
fig.savefig(a.out + '.pdf')
print('wrote', a.out + '.pdf', a.out + '_rows.tex')

"""Figures for paper/main.tex, computed from the capability layer (forge/cap) at the current commit.

    TMPDIR=.tmp PYTHONPATH=. .venv/bin/python paper/fig/make_figs.py

Writes paper/fig/climb.csv, paper/fig/carry.csv (the plotted data, with the commit) and paper/fig/mechanics.pdf.
results/cap/climb.csv was written at 67e63d74, before the R2 correction (rolling resistance is a motor-side moment),
so it caps at 21.0 deg instead of atan(0.6/sqrt2) = 23.0 deg; this script recomputes the same quantity on today's
mechanics and spreads the item over the row (the indivisible-load case of R1/R3).
"""
import csv
import math
import os
import subprocess

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from forge.cap import mech
from forge.cap.body import Body, Item

HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                        cwd=HERE).stdout.strip()
RAMP = ['#84b9f3', '#338ced', '#1b64be', '#0e3d7e']      # ordinal blue ramp (n = 1..4)
INK, INK2, GRID = '#1a1a1a', '#6b6b6b', '#e3e3e3'
ORANGE = '#f47230'


def body_with(n, P, spread=True, base='Bm312'):
    b = Body.row(n, base)
    it = Item(P, None, 0.1, length=(0.3 * n if spread else 0.3))
    return b, it


def feasible(n, P, slope_deg, spread=True, mu=None):
    """Steady sustained motion with payload P: drive (speed-torque, continuous rating, traction), wheel ratings,
    tip margin and latch-face loads (connector f100_assumed), as the planner sees it."""
    b, it = body_with(n, P, spread)
    if P:
        if not mech.carry_ok(b, it):
            return False
        b.items.append(it)
    return mech.speed(b, math.radians(slope_deg), mu=mu) > 0


def climb_rows():
    rows = []
    for mu_name, mu in (('dry', None), ('wet', 0.25)):
        for n in (1, 2, 3, 4):
            for P in range(0, 81, 2):
                ok = [s for s in np.arange(0, 30.01, 0.25) if feasible(n, P, s, True, mu)]
                rows.append(dict(surface=mu_name, bases=n, payload_kg=P,
                                 climb_deg=round(max(ok), 2) if ok else 0.0, commit=COMMIT))
    return rows


def carry_rows():
    rows = []
    for slope in (0, 10):
        for n in range(1, 7):
            for spread in (True, False):
                lo = 0.0
                for P in np.arange(0, 250.01, 0.5):
                    if feasible(n, P, slope, spread):
                        lo = P
                    else:
                        break
                rows.append(dict(slope_deg=slope, bases=n, load='spread' if spread else 'one_cell',
                                 max_payload_kg=lo, capped=lo >= 250, commit=COMMIT))
    return rows


def write(rows, name):
    with open(os.path.join(HERE, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=7, width=0.6, length=2.5)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def plot(climb, carry):
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 7.5, 'pdf.fonttype': 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.25), constrained_layout=True)
    # (a) steepest sustained climb vs payload
    style(a)
    th_dry = math.degrees(math.atan(0.6 / math.sqrt(2)))
    th_wet = math.degrees(math.atan(0.25 / math.sqrt(2)))
    for th, lab in ((th_dry, r'R2 ceiling, dry $\mu$ 0.6: $\arctan(\mu/\sqrt{2})$'),
                    (th_wet, r'R2 wet ($\mu$ 0.25)')):
        a.axhline(th, color=INK2, lw=0.7, ls=(0, (3, 2)))
        if th == th_dry:
            a.text(80, th + 0.5, lab, ha='right', va='bottom', fontsize=6.5, color=INK2)
        else:
            a.text(0.8, th - 0.6, lab, ha='left', va='top', fontsize=6.5, color=INK2)
    for n in (1, 2, 3, 4):
        for surf, ls in (('dry', '-'),):
            r = [x for x in climb if x['bases'] == n and x['surface'] == surf]
            a.plot([x['payload_kg'] for x in r], [x['climb_deg'] for x in r], color=RAMP[n - 1], lw=1.6 if
                   surf == 'dry' else 1.2, ls=ls, label=f'{n} base{"s" if n > 1 else ""}' if surf == 'dry' else None)
    a.set_xlabel('indivisible payload spread over the row (kg)', color=INK)
    a.set_ylabel('steepest sustained climb (deg)', color=INK)
    a.set_xlim(0, 80)
    a.set_ylim(0, 26)
    a.legend(frameon=False, fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, 0.86), handlelength=1.6)
    a.set_title('(a) merging raises climbable payload, not the ceiling (R1-R3)', fontsize=7.5, color=INK, loc='left')
    # (b) max payload vs row length
    style(b)
    ns = list(range(1, 7))
    for slope, ls in ((0, '-'), (10, (0, (3, 1.5)))):
        for load, col, mk in (('spread', RAMP[2], 'o'), ('one_cell', ORANGE, 's')):
            r = [x for x in carry if x['slope_deg'] == slope and x['load'] == load]
            ys = [x['max_payload_kg'] for x in r]
            b.plot(ns, ys, color=col, ls=ls, lw=1.4, marker=mk, ms=3.5, mec='white', mew=0.6)
    b.set_ylim(0, 260)
    b.axhline(250, color=GRID, lw=0.6)
    b.text(1.05, 252, 'search cap 250 kg', fontsize=6, color=INK2, va='bottom')
    b.text(3.55, 207, 'spread, flat', fontsize=6.5, color=INK, ha='right')
    b.text(6.0, 104, 'spread, 10°', fontsize=6.5, color=INK, ha='right')
    b.text(4.1, 44, 'one cell (faces bind, R8)', fontsize=6.5, color=INK, ha='left')
    from matplotlib.lines import Line2D
    b.legend(handles=[Line2D([], [], color=INK2, lw=1.2, ls='-'), Line2D([], [], color=INK2, lw=1.2, ls=(0, (3, 1.5)))],
             labels=['flat', '10° climb'], frameon=False, fontsize=6.5, loc='upper left', bbox_to_anchor=(0.0, 0.93))
    b.set_xlabel('latched bases in a row', color=INK)
    b.set_ylabel('largest payload carried (kg)', color=INK)
    b.set_xticks(ns)
    b.set_title('(b) a longer row carries less on one cell (R8)', fontsize=7.5, color=INK, loc='left')
    fig.savefig(os.path.join(HERE, 'mechanics.pdf'))


def read(name):
    with open(os.path.join(HERE, name)) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if '.' in v else int(v)
            except ValueError:
                pass
    return rows


if __name__ == '__main__':
    import sys
    if '--plot-only' in sys.argv:
        climb, carry = read('climb.csv'), read('carry.csv')
    else:
        climb, carry = climb_rows(), carry_rows()
        write(climb, 'climb.csv')
        write(carry, 'carry.csv')
    plot(climb, carry)
    print('commit', COMMIT)

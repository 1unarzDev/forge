"""Top-down 2D replay of logged forge runs on the frozen paper world (MP4 via ffmpeg, GIF, snapshot PNGs).

  python scripts/viz/replay.py results/viz/runs/alns-greedy_s3.json results/viz/runs/ssi_s3.json \
      --out results/viz/replay_s3 [--speed 30 --fps 20] [--snap 300,900,1500,2100]

Everything drawn comes from the replay logs through scripts/viz/reconstruct.py (each job's phases re-derived with the
executor's Router and checked against the executor's t_end). Simplifications, shown on screen:
  - 2D schematic of the site graph; body glyphs are not to scale (a base is 0.30 m, the site ~170 m);
  - bodies move along graph edges at the executor's edge times (linear in time within an edge);
  - docking, mounting, loading, lifting and inspecting are timed intervals at a node (the executor charges time,
    there is no docking trajectory); the order of phases inside a job is reconstructed, durations are the executor's.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle    # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reconstruct import Recon                                      # noqa: E402

from forge.exec.fleet import Fleet                                 # noqa: E402
from forge.mission.world import generate_v2                       # noqa: E402

FFMPEG = '/usr/bin/ffmpeg'
BASE_COL = {'Bm435': '#3b82c4', 'Bm312': '#5fa8a0', 'Bm117': '#8a6bbf', 'Bbig': '#c8783a'}
BASE_TXT = {'Bm435': 'fast mecanum', 'Bm312': 'mid mecanum', 'Bm117': 'high-torque mecanum', 'Bbig': 'big-wheel base'}
ATT_CH = {'lifter': 'L', 'camera': 'C', 'arm': 'A', 'gripper': 'G'}
KIND_MK = {'move': 's', 'heavy': 'D', 'reach': '^', 'inspect': 'o', 'tow': 'P', 'grasp': '*', 'drag': 'X'}
PHASE_EDGE = {'idle': '#9aa0a6', 'travel': '#1f2937', 'drive': '#111827', 'carry': '#111827', 'work': '#16a34a',
              'dock': '#eab308', 'mount': '#0ea5e9', 'release': '#ef4444', 'wait': '#9aa0a6', 'unexplained': '#ff00ff'}
BG = '#fbfaf7'
CELL = 5.0                                    # glyph cell size in site metres (schematic, not to scale)


def node_names(w):
    names = {w.depot: 'depot'}
    for i in range(3):
        for j in range(3):
            names[1 + 3 * i + j] = f'floor {i + 1}{j + 1}'
    for i in range(3):
        names[10 + i] = f'shelf {i + 1}'
    names.update({13: 'ramp top', 14: 'rubble 1', 15: 'rubble 2', 16: 'rubble 3', 17: 'detour', 18: 'narrow entry',
                  19: 'narrow 1', 20: 'narrow 2', 21: 'narrow 3'})
    return names


def mmss(t):
    return f'{int(t // 60):02d}:{int(t % 60):02d}'


class Side:
    """One run on one map axis."""

    def __init__(self, w, run, title):
        self.w, self.run, self.title = w, run, title
        self.rc = Recon(w, run).build()
        self.jobs = [e for e in run['replay'] if e['ev'] == 'job']
        self.keys = {u[0]: u[1] for b in run['init_bodies'] for u in b['units']}
        self.att0 = {u[0]: list(u[2]) for b in run['init_bodies'] for u in b['units']}
        self.mounts = sorted([(e['t1'], int(u), a) for e in self.rc.events if e['kind'] == 'mount'
                              for u, a in e['uids'].items()])
        self.deliv = sorted((e['t'], e['value'], e['task'], e['job']) for e in self.rc.events if e['kind'] == 'deliver')
        self.worth = run['result']['worth']
        # task completion time: last delivery of the task (or never)
        self.done_t = {}
        rem = {tk.id: (tk.n_items if tk.kind == 'move' and tk.divisible else 1) for tk in w.tasks}
        for j, rec in enumerate(self.jobs):
            rem[rec['task']] -= rec['items']
            if rem[rec['task']] <= 0:
                self.done_t[rec['task']] = rec['t_end']
        self.assigned = {}
        for rec in self.jobs:
            self.assigned.setdefault(rec['task'], rec['t'])
        self.n_merge_t = sorted(e['t'] for e in self.rc.events if e['kind'] == 'dock')
        self.n_split_t = sorted(e['t'] for e in self.rc.events if e['kind'] == 'split')
        self.glyphs = sorted(self.rc.glyphs, key=lambda g: g['t0'])

    def att(self, uid, t):
        a = list(self.att0[uid])
        for tm, u, x in self.mounts:
            if u == uid and tm <= t:
                a.append(x)
        return a

    def value_at(self, t):
        return sum(v for tt, v, _, _ in self.deliv if tt <= t)

    def active(self, t):
        return [g for g in self.glyphs if g['t0'] <= t < g['t1'] or (t >= self.w.horizon and g['t1'] >= self.w.horizon
                                                                       and g['t0'] <= t)]

    def job_caption(self, j, names):
        rec = self.jobs[j]
        tk = self.w.tasks[rec['task']]
        kind = 'heavy' if (tk.kind == 'move' and not tk.divisible) else tk.kind
        what = {'move': f'{rec["items"]} tote(s)', 'heavy': f'{tk.mass:.0f} kg rigid item', 'reach':
                f'shelf pick at {tk.height:.2f} m', 'inspect': 'camera inspection', 'tow': f'tow {tk.mass:.0f} kg sled',
                'grasp': f'arm grasp {tk.mass:.1f} kg at {tk.standoff:.2f} m standoff', 'drag': f'drag {tk.mass:.0f} kg'}
        who = {'single': f'{rec["n"]}-base body', 'latched': f'{len(rec["members"])} bodies latch into {rec["n"]} bases',
               'coalition': f'2-row coalition ({rec["n"]} bases, unlatched)'}[rec['kind']]
        route = names[tk.a] + ('' if tk.a == tk.b else f' -> {names[tk.b]}')
        return f'{mmss(rec["t"])}  {what[kind]}, {route}: {who}'


def site_style(e):
    if e.gap > 0:
        return dict(color='#dc2626', lw=3.0, ls=(0, (2, 1.5)))
    if e.surface == 'wet':
        return dict(color='#2563eb', lw=4.0, ls='-')
    if e.width < 1.0 or e.height < 1.0:
        return dict(color='#7c3aed', lw=1.6, ls='-')
    if e.slope != 0:
        return dict(color='#a16207', lw=4.0, ls='-')
    if e.width < 2.0:
        return dict(color='#6b7280', lw=2.0, ls='-')
    return dict(color='#d1d5db', lw=6.0, ls='-', solid_capstyle='round')


def draw_site(ax, w, names):
    xy = w.xy
    ax.set_facecolor(BG)
    # zones
    for (x0, y0, x1, y1, lab, c) in ((22, -34, 86, 32, 'warehouse floor', '#eef2f7'),
                                    (-98, -24, -24, 36, 'rubble zone', '#f5ede3'),
                                    (-10, -96, 48, -28, 'narrow passages', '#f1edf8'),
                                    (22, 34, 86, 50, 'shelves', '#eef6ee')):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=4', fc=c,
                                    ec='none', zorder=0))
        # zone titles placed where task markers and glyphs do not go (below or beside the zone)
        lx, ly, ha, va = {'warehouse floor': (x1 - 2, y0 + 1.5, 'right', 'bottom'),
                          'shelves': (x1 + 1.5, y1 - 1, 'left', 'top'),
                          'rubble zone': (x0 + 2, y0 + 1.5, 'left', 'bottom'),
                          'narrow passages': (x0 + 2, y0 + 1.5, 'left', 'bottom')}[lab]
        ax.text(lx, ly, lab, fontsize=8, color='#6b7280', va=va, ha=ha, style='italic', zorder=1)
    for e in w.edges:
        st = site_style(e)
        ax.plot(*zip(xy[e.a], xy[e.b]), zorder=2, **st)
        mx, my = (xy[e.a] + xy[e.b]) / 2
        lab = []
        if e.gap > 0:
            lab.append(f'gap {e.gap * 100:.0f} cm')
        if e.surface == 'wet':
            lab.append(f'wet ramp {abs(math.degrees(e.slope)):.1f}°')
        elif e.slope != 0:
            lab.append(f'dusty ramp {abs(math.degrees(e.slope)):.1f}°')
        if e.step > 0:
            lab.append(f'step {e.step * 1000:.0f} mm')
        if e.width < 1.0:
            lab.append(f'{e.width * 100:.0f} cm wide')
        if e.height < 1.0:
            lab.append(f'{e.height * 100:.0f} cm ceiling')
        if lab:
            # offset perpendicular to the edge (left of a->b, upward-ish) so labels clear nodes and node names
            d = xy[e.b] - xy[e.a]
            nrm = np.array([-d[1], d[0]]) / max(1e-9, float(np.hypot(*d)))
            if nrm[1] < -0.1 or (abs(nrm[1]) <= 0.1 and nrm[0] < 0):
                nrm = -nrm
            px, py = mx + 3.0 * nrm[0], my + 3.0 * nrm[1]
            ha = 'center' if abs(nrm[0]) < 0.5 else ('left' if nrm[0] > 0 else 'right')
            va = 'bottom' if nrm[1] > 0.5 else 'center'
            ax.text(px, py, '\n'.join(lab), fontsize=6.5, ha=ha, va=va, color=st['color'], zorder=3,
                    bbox=dict(fc=BG, ec='none', alpha=0.75, pad=0.3))
    for i, (x, y) in enumerate(xy):
        if i == w.depot:
            ax.add_patch(Rectangle((x - 4, y - 4), 8, 8, fc='#374151', ec='none', zorder=3))
            ax.text(x, y - 6, 'DEPOT\n(mount station)', fontsize=7, ha='center', va='top', color='#374151', zorder=3)
        else:
            ax.plot(x, y, 'o', ms=4, color='#6b7280', zorder=3)
            if names[i].startswith('shelf'):            # beside the node: glyphs fan out below, tasks above
                ax.text(x + 1.8, y + 0.5, names[i], fontsize=6.5, ha='left', va='bottom', color='#4b5563', zorder=3)
            elif names[i].startswith('narrow entry'):
                ax.text(x - 1.8, y, names[i], fontsize=6.5, ha='right', va='center', color='#4b5563', zorder=3)
            elif names[i].startswith(('rubble', 'narrow', 'ramp', 'detour')):
                ax.text(x, y - 2.5, names[i], fontsize=6.5, ha='center', va='top', color='#4b5563', zorder=3)
    ax.set_xlim(-100, 90)
    ax.set_ylim(-98, 54)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def glyph_cells(n, shape, split_at=None):
    if shape == 'pair':
        a = split_at or n // 2
        return [(k, 0) for k in range(a)] + [(a + 1 + k, 0) for k in range(n - a)]
    if shape == 'block':
        return [(k // 2, k % 2) for k in range(n)]
    return [(k, 0) for k in range(n)]


def pos_on(g, t, xy):
    if g['at'][0] == 'node':
        return xy[g['at'][1]], None
    segs = g['at'][1]
    for (u, v, ts, te) in segs:
        if t <= te or (u, v, ts, te) == tuple(segs[-1]):
            f = 0.0 if te <= ts else min(1.0, max(0.0, (t - ts) / (te - ts)))
            return xy[u] + f * (xy[v] - xy[u]), (u, v, ts, te)
    return xy[segs[-1][1]], None


class Renderer:
    def __init__(self, w, sides, out, fps=20, speed=30.0, size=(19.2, 10.8), dpi=100, paper=False, note=''):
        self.w, self.sides, self.out = w, sides, out
        self.paper = paper                      # paper stills: no stats box / job ticker on the maps
        self.fps, self.speed = fps, speed
        self.names = node_names(w)
        self.edge_of = {}
        for e in w.edges:
            self.edge_of[(e.a, e.b)] = self.edge_of[(e.b, e.a)] = e
        self.fig = plt.figure(figsize=size, dpi=dpi, facecolor=BG)
        n = len(sides)
        gs = self.fig.add_gridspec(3, 2 * n, height_ratios=[0.07, 0.70, 0.23], hspace=0.06, wspace=0.03,
                                   left=0.005, right=0.995, top=0.985, bottom=0.035)
        self.maps = [self.fig.add_subplot(gs[1, 2 * k:2 * k + 2]) for k in range(n)]
        self.hdr = self.fig.add_subplot(gs[0, :])
        self.hdr.axis('off')
        if n > 1:
            self.val = self.fig.add_subplot(gs[2, :n])
            self.logax = self.fig.add_subplot(gs[2, n:n + 1])
            self.legax = self.fig.add_subplot(gs[2, n + 1:])
        else:
            self.val = self.fig.add_subplot(gs[2, :1])
            self.logax = None
            self.legax = self.fig.add_subplot(gs[2, 1:])
        self.legax.axis('off')
        b = self.val.get_position()
        self.val.set_position([b.x0 + 0.045, b.y0, b.width - 0.05, b.height])
        for ax, s in zip(self.maps, sides):
            draw_site(ax, w, self.names)
            ax.set_title(s.title, fontsize=12.5, loc='left', color='#111827', pad=3, fontweight='bold')
        self._static_value()
        self.legend()
        if note and self.logax is not None:     # e.g. 'seed chosen for illustration; mean over N dev seeds: +X'
            self.logax.text(0.03, 0.02, note, transform=self.logax.transAxes, va='bottom', fontsize=9.5,
                            color='#7f1d1d', style='italic')
        self.dyn = []

    def legend(self):
        h = self.hdr
        h.text(0.0, 1.0, f'forge mission replay  -  seed {self.sides[0].run["seed"]} of the frozen paper world '
               '(paper-world-v1), 8 base modules + lifters, cameras, arms, grippers', fontsize=15, va='top',
               fontweight='bold', color='#111827', transform=h.transAxes)
        h.text(0.0, 0.3, "2D schematic, glyphs not to scale. Bodies follow graph edges at the executor's edge "
               'times; docking, mounting, loading and lifting are timed intervals at a node (no trajectory). Every '
               'merge, split, route and task comes from the logged run.', fontsize=9, va='top', color='#4b5563',
               transform=h.transAxes)
        L = self.legax
        y = 0.97
        L.text(0.0, y, 'base modules (cell colour)', fontsize=8.5, fontweight='bold', va='top', transform=L.transAxes)
        for i, (k, c) in enumerate(BASE_COL.items()):
            yy = y - 0.15 - 0.105 * i
            L.add_patch(Rectangle((0.0, yy - 0.04), 0.03, 0.08, transform=L.transAxes, fc=c, ec='none'))
            L.text(0.042, yy, BASE_TXT[k], fontsize=8, va='center', transform=L.transAxes)
        L.text(0.0, 0.44, 'cell letters: L lifter, C camera,\nA arm, G gripper (mounted\nat the depot station)',
               fontsize=8, va='top', transform=L.transAxes)
        L.text(0.47, y, 'tasks (size ~ worth)', fontsize=8.5, fontweight='bold', va='top', transform=L.transAxes)
        items = [('s', 'totes'), ('D', 'rigid item'), ('^', 'shelf pick'), ('o', 'inspect'), ('P', 'tow sled'),
                 ('*', 'arm grasp'), ('X', 'drag')]
        for i, (mk, lab) in enumerate(items):
            xx, yy = 0.47 + 0.24 * (i % 2), y - 0.15 - 0.10 * (i // 2)
            L.plot([xx + 0.012], [yy], mk, ms=6.5, mfc='#16a34a', mec='#16a34a', transform=L.transAxes)
            L.text(xx + 0.035, yy, lab, fontsize=8, va='center', transform=L.transAxes)
        L.text(0.47, 0.44, 'green: before deadline\norange: near it\nred: late (value decaying)\nhollow: assigned',
               fontsize=7.5, va='top', transform=L.transAxes, color='#374151')
        L.text(0.0, 0.13, 'yellow box: dock (latch) interval   red box: split   blue text: mounting\n'
               'green outline: working   brown bar: carrying   faint line: route', fontsize=7.5,
               va='top', transform=L.transAxes, color='#374151')

    def _static_value(self):
        ax = self.val
        ax.set_facecolor(BG)
        H = self.w.horizon
        cols = ['#c2410c', '#475569', '#0f766e']
        self.vcols = cols
        for s, c in zip(self.sides, cols):
            ts = [0.0] + [d[0] for d in s.deliv] + [H]
            vs = np.cumsum([0.0] + [d[1] for d in s.deliv] + [0.0])
            ax.step(ts, vs / s.worth * 100, where='post', color=c, alpha=0.25, lw=1.5)
        ax.set_xlim(0, H * 1.16)                 # room right of the cursor for the end-value labels
        ax.spines['bottom'].set_bounds(0, H)
        top = max(sum(d[1] for d in s.deliv) / s.worth * 100 for s in self.sides)
        ax.set_ylim(0, max(10, top * 1.15))
        ax.set_xticks(np.arange(0, H + 1, 300))
        ax.set_xticklabels([mmss(x) for x in np.arange(0, H + 1, 300)], fontsize=8)
        ax.set_ylabel('value delivered\n(% of mission worth)', fontsize=9)
        ax.tick_params(labelsize=8)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        # task releases as ticks along the bottom
        rel = [tk.release for tk in self.w.tasks]
        ax.plot(rel, np.full(len(rel), 0.8), '|', color='#9ca3af', ms=6)
        ax.text(H, 1.5, 'ticks: task releases', fontsize=7, ha='right', color='#9ca3af')
        if self.logax is not None:
            self.logax.axis('off')

    def clear(self):
        for a in self.dyn:
            a.remove()
        self.dyn = []

    def add(self, a):
        self.dyn.append(a)
        return a

    def frame(self, t):
        self.clear()
        H = self.w.horizon
        xy = self.w.xy
        for ax, s in zip(self.maps, self.sides):
            self.draw_tasks(ax, s, t)
            self.draw_bodies(ax, s, t)
            v = s.value_at(t)
            nb = len({tuple(g['units']) for g in s.active(t)})
            dk = sum(1 for x in s.n_merge_t if x <= t)
            sp = sum(1 for x in s.n_split_t if x <= t)
            done = sum(1 for x in s.done_t.values() if x <= t)
            if self.paper:
                continue
            self.add(ax.text(0.99, 0.24, f'value {v:6.0f}  ({v / s.worth * 100:4.1f} %)\n'
                             f'tasks done {done}/{len(self.w.tasks)}   bodies now {nb}\n'
                             f'dock events {dk}   splits {sp}', transform=ax.transAxes, ha='right', va='bottom',
                             fontsize=10, family='monospace', color='#111827',
                             bbox=dict(fc='white', ec='#d1d5db', alpha=0.9, pad=4)))
            # event ticker: the last jobs started
            js = [j for j, rec in enumerate(s.jobs) if rec['t'] <= t][-4:]
            txt = '\n'.join(s.job_caption(j, self.names) for j in js)
            self.add(ax.text(0.01, 0.01, txt, transform=ax.transAxes, ha='left', va='bottom', fontsize=7.5,
                             family='monospace', color='#1f2937', bbox=dict(fc='white', ec='none', alpha=0.8, pad=3)))
        # clock
        self.add(self.hdr.text(0.995, 1.0, f't = {mmss(min(t, H))}', transform=self.hdr.transAxes, ha='right',
                               va='top', fontsize=22, family='monospace', fontweight='bold', color='#111827'))
        self.add(self.hdr.text(0.995, 0.25, f'of {mmss(H)}  ({self.speed:.0f}x real time)',
                               transform=self.hdr.transAxes, ha='right', va='top', fontsize=9, color='#4b5563'))
        # value panel
        ax = self.val
        labs = []
        for s, c in zip(self.sides, self.vcols):
            ts = [0.0] + [d[0] for d in s.deliv if d[0] <= t] + [t]
            vs = np.cumsum([0.0] + [d[1] for d in s.deliv if d[0] <= t] + [0.0])
            self.add(ax.step(ts, vs / s.worth * 100, where='post', color=c, lw=2.5)[0])
            labs.append([vs[-1] / s.worth * 100, f' {s.short}: {vs[-1]:.0f}', c])
        gap = 0.07 * ax.get_ylim()[1]                     # keep the end labels apart when the curves are close
        labs.sort(key=lambda x: x[0])
        for i in range(1, len(labs)):
            labs[i][0] = max(labs[i][0], labs[i - 1][0] + gap)
        for y, txt, c in labs:
            self.add(ax.text(t + 15, y, txt, color=c, fontsize=9, va='center', fontweight='bold'))
        self.add(ax.axvline(t, color='#111827', lw=0.8, alpha=0.6))
        if self.logax is not None and len(self.sides) > 1:
            a, b = self.sides[0], self.sides[1]
            va, vb = a.value_at(t), b.value_at(t)
            fa, fb = a.run['result']['frac'] * 100, b.run['result']['frac'] * 100
            self.add(self.logax.text(0.03, 0.95, f'value so far\n  {a.short:<14s}{va:7.0f}\n  {b.short:<14s}{vb:7.0f}'
                                     f'\n  difference    {va - vb:+7.0f}\n\nfinal (whole mission)\n  {a.short:<14s}'
                                     f'{fa:6.1f} %\n  {b.short:<14s}{fb:6.1f} %', transform=self.logax.transAxes,
                                     va='top', fontsize=10.5, family='monospace', color='#111827'))

    def draw_tasks(self, ax, s, t):
        """Open tasks at their pick node: released, not yet complete, value not yet zero."""
        xy = self.w.xy
        per = {}
        for tk in self.w.tasks:
            if tk.release > t or s.done_t.get(tk.id, math.inf) <= t or tk.value_at(t) <= 0:
                continue
            per.setdefault(tk.a, []).append(tk)
        for node, tks in per.items():
            for k, tk in enumerate(sorted(tks, key=lambda x: x.release)):
                due = tk.release + tk.deadline
                if t <= due - 0.25 * tk.deadline:
                    c = '#16a34a'
                elif t <= due:
                    c = '#f59e0b'
                else:
                    c = '#dc2626'
                kind = 'heavy' if (tk.kind == 'move' and not tk.divisible) else tk.kind
                x0, y0 = xy[node]
                x, y = x0 - 6 + 2.6 * (k % 6), y0 + 4.5 + 2.6 * (k // 6)
                busy = tk.id in s.assigned and s.assigned[tk.id] <= t
                ms = 4 + 4 * (tk.worth / 120) ** 0.5
                self.add(ax.plot(x, y, KIND_MK[kind], ms=ms, mfc=('white' if busy else c), mec=c, mew=1.3,
                                 zorder=6)[0])

    def draw_bodies(self, ax, s, t):
        xy = self.w.xy
        act = s.active(t)
        at_node = {}
        moving = []
        for g in act:
            p, seg = pos_on(g, t, xy)
            if seg is None:
                at_node.setdefault(tuple(np.round(p, 3)), []).append(g)
            else:
                moving.append((g, p, seg))
        patches, edges, fcs, lws = [], [], [], []
        texts = []

        def put(g, cx, cy, tag=True):
            ids = g['units']
            cells = glyph_cells(len(ids), g['shape'], g.get('split_at'))
            nx = max(c[0] for c in cells) + 1
            ny = max(c[1] for c in cells) + 1
            ox, oy = cx - nx * CELL / 2, cy - ny * CELL / 2
            ec = PHASE_EDGE.get(g['phase'], '#111827')
            for uid, (i, j) in zip(ids, cells):
                r = Rectangle((ox + i * CELL, oy + j * CELL), CELL * 0.92, CELL * 0.92)
                patches.append(r)
                fcs.append(BASE_COL[s.keys[uid].split('~')[0]])
                edges.append(ec)
                lws.append(1.8 if g['phase'] in ('work', 'dock', 'mount', 'release') else 0.8)
                a = s.att(uid, t)
                if a:
                    texts.append((ox + (i + 0.46) * CELL, oy + (j + 0.46) * CELL, ''.join(ATT_CH[x] for x in a)))
            if g['shape'] == 'pair' and g['phase'] in ('carry', 'work'):
                self.add(ax.add_patch(Rectangle((ox, oy + ny * CELL), nx * CELL * 0.96, 0.9, fc='#78350f', ec='none',
                                                zorder=8)))
            if g['phase'] == 'carry' and g['shape'] != 'pair':
                self.add(ax.add_patch(Rectangle((ox + 0.3, oy + ny * CELL), nx * CELL * 0.8, 0.8, fc='#92400e',
                                                ec='none', zorder=8)))
            if g['phase'] in ('dock', 'release') and (g['phase'] == 'dock' or t - g['t0'] < 7.0):
                ph = (t - g['t0']) / max(1.0, g['t1'] - g['t0'])
                pad = CELL * (0.5 + 0.2 * math.sin(ph * 12 * math.pi)) if g['phase'] == 'dock' else CELL * 0.5
                col = '#eab308' if g['phase'] == 'dock' else '#ef4444'
                self.add(ax.add_patch(FancyBboxPatch((ox - pad, oy - pad), nx * CELL + 2 * pad, ny * CELL + 2 * pad,
                                                     boxstyle=f'round,pad=0,rounding_size={CELL * 0.6}', fc='none',
                                                     ec=col, lw=3, zorder=9)))
                txt = g['label'].replace('dock', 'DOCK') if g['phase'] == 'dock' else 'SPLIT'
                if tag:
                    self.add(ax.text(cx, oy + ny * CELL + pad + 0.6, txt, fontsize=7.5, color=col, ha='center',
                                     va='bottom', fontweight='bold', zorder=10,
                                     bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.4)))
                return oy + ny * CELL + pad
            elif g['phase'] == 'mount':
                self.add(ax.text(cx, cy + ny * CELL / 2 + 1.2, g['label'], fontsize=7, color='#0369a1', ha='center',
                                 va='bottom', zorder=10))
            elif g['phase'] == 'work' and g['label']:
                self.add(ax.text(cx, cy - ny * CELL / 2 - 1.0, g['label'], fontsize=7, color='#15803d', ha='center',
                                 va='top', zorder=10, bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5)))
        # bodies at nodes: fan out around the node
        for p, gs in at_node.items():
            gs = sorted(gs, key=lambda g: min(g['units']))
            k = len(gs)
            # parallel release: several bodies splitting at one node share one SPLIT label above the group
            rel = [g for g in gs if g['phase'] == 'release' and t - g['t0'] < 7.0]
            tops = []
            for i, g in enumerate(gs):
                if k == 1:
                    cx, cy = p[0], p[1] - 1.6 * CELL
                else:
                    ang = -math.pi / 2 + (i - (k - 1) / 2) * min(0.9, 2.6 / k)
                    rr = 2.0 * CELL + 0.5 * k
                    cx, cy = p[0] + rr * math.cos(ang), p[1] + rr * math.sin(ang) * 0.9
                top = put(g, cx, cy, tag=len(rel) < 2)
                if g in rel and top is not None:
                    tops.append(top)
            if len(rel) >= 2 and tops:
                self.add(ax.text(p[0], max(tops) + 0.6, 'SPLIT', fontsize=7.5, color='#ef4444', ha='center',
                                 va='bottom', fontweight='bold', zorder=10,
                                 bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.4)))
        # moving bodies: route line (planned path faint, traversed part darker) and the glyph
        for g, p, seg in moving:
            pts = [xy[g['at'][1][0][0]]] + [xy[v] for (u, v, ts, te) in g['at'][1]]
            col = '#c2410c' if g['phase'] == 'carry' else '#1f2937'
            self.add(ax.add_collection(LineCollection([pts], colors=col, linewidths=1.2, alpha=0.25, zorder=4)))
            done = [xy[g['at'][1][0][0]]] + [xy[v] for (u, v, ts, te) in g['at'][1] if te <= t] + [p]
            self.add(ax.add_collection(LineCollection([done], colors=col, linewidths=2.2, alpha=0.6, zorder=4)))
            put(g, p[0], p[1])
            e = self.edge_of.get((seg[0], seg[1]))
            if e is not None:
                hard = []
                if e.gap > 0:
                    hard.append(f'gap {e.gap * 100:.0f} cm')
                if e.step > 0:
                    hard.append(f'step {e.step * 1000:.0f} mm')
                if e.surface == 'wet':
                    hard.append('wet ramp')
                if e.width < 1.0:
                    hard.append(f'{e.width * 100:.0f} cm passage')
                if e.height < 1.0:
                    hard.append(f'{e.height * 100:.0f} cm ceiling')
                if hard:
                    n = len(g['units'])
                    who = 'coalition' if g['shape'] == 'pair' else f'{n}-base body'
                    self.add(ax.text(p[0] + (CELL if self.paper else 0), p[1] + (1.4 if self.paper else 2.2) * CELL,
                                     f'{who}: {" + ".join(hard)}', fontsize=6.5 if self.paper else 8,
                                     color='#7f1d1d', ha='right' if self.paper else 'center', va='bottom', fontweight='bold', zorder=11,
                                     bbox=dict(fc='#fef3c7', ec='#f59e0b', lw=0.6, pad=1.0 if self.paper else 1.5)))
        if patches:
            pc = PatchCollection(patches, facecolors=fcs, edgecolors=edges, linewidths=lws, zorder=7)
            self.add(ax.add_collection(pc))
        for x, y, txt in texts:
            self.add(ax.text(x, y, txt, fontsize=6 if len(txt) < 2 else 4.8, color='white', ha='center',
                             va='center', fontweight='bold', zorder=8))

    def rgb(self):
        """Blitting: the static site, legends and faint value curves are drawn once; each frame restores them and
        draws only the dynamic artists (in z-order)."""
        cv = self.fig.canvas
        if getattr(self, '_bg', None) is None:
            for a in self.dyn:
                a.set_visible(False)
            cv.draw()
            self._bg = cv.copy_from_bbox(self.fig.bbox)
            for a in self.dyn:
                a.set_visible(True)
        cv.restore_region(self._bg)
        for a in sorted(self.dyn, key=lambda a: a.get_zorder()):
            a.axes.draw_artist(a)
        return np.asarray(cv.buffer_rgba())[..., :3].copy()

    def video(self, path, t_end=None):
        H = self.w.horizon if t_end is None else t_end
        n = int(math.ceil(H / self.speed * self.fps)) + self.fps * 2
        W, Hh = self.fig.canvas.get_width_height()
        cmd = [FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{Hh}', '-r',
               str(self.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium',
               path]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(n):
            t = min(H, i * self.speed / self.fps)
            self.frame(t)
            p.stdin.write(self.rgb().tobytes())
        p.stdin.close()
        p.wait()

    def png(self, t, path):
        self.frame(t)
        self.fig.savefig(path, dpi=self.fig.dpi, facecolor=BG)


def gif_from_mp4(mp4, gif, fps=10, width=1280):
    vf = f'fps={fps},scale={width}:-1:flags=lanczos'
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', mp4, '-vf', f'{vf},palettegen=max_colors=128',
                    gif + '.pal.png'], check=True)
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', mp4, '-i', gif + '.pal.png', '-lavfi',
                    f'{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4', gif], check=True)
    os.remove(gif + '.pal.png')


TITLES = {'alns-greedy': ('forge planner: split-merge ALNS (bodies merge and split)', 'forge ALNS'),
          'splitmerge-greedy': ('forge split-merge greedy (bodies merge and split)', 'forge greedy'),
          'splitmerge-rollout': ('forge split-merge rollout (bodies merge and split)', 'forge rollout'),
          'ssi': ('baseline: SSI auction on fixed bodies {p} (tuned)', 'SSI fixed')}


def load_side(w, fn):
    run = json.load(open(fn))
    title, short = TITLES[run['method']]
    if run['method'] == 'ssi':
        title = title.format(p=tuple(run['params']['ssi']['partition']))
    title += f'  -  {run["result"]["frac"] * 100:.1f} % of worth'
    s = Side(w, run, title)
    s.short = short
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True, help='output stem (adds .mp4 / .gif / _tMMSS.png)')
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--speed', type=float, default=30.0)
    ap.add_argument('--snap', default='', help='comma-separated times (s) for PNG snapshots')
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--gif', action='store_true')
    ap.add_argument('--note', default='', help='static on-frame note under the value box (\\n for newline)')
    a = ap.parse_args()
    Fleet.EXACT_KEYS = True
    runs = [json.load(open(f)) for f in a.runs]
    seed = runs[0]['seed']
    assert all(r['seed'] == seed for r in runs)
    w = generate_v2(seed, n_bases=8, load=4, scale=3)
    assert all(r['world'] == w.name for r in runs)
    sides = [load_side(w, f) for f in a.runs]
    for s in sides:
        print(s.run['method'], 'jobs', len(s.jobs), 'issues', len(s.rc.issues))
        for i in s.rc.issues[:20]:
            print('   ', i)
    R = Renderer(w, sides, a.out, fps=a.fps, speed=a.speed, note=a.note.replace('\\n', '\n'))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    for x in [float(v) for v in a.snap.split(',') if v]:
        R.png(x, f'{a.out}_t{mmss(x).replace(":", "")}.png')
    if not a.no_video:
        R.video(a.out + '.mp4')
        if a.gif:
            gif_from_mp4(a.out + '.mp4', a.out + '.gif')


if __name__ == '__main__':
    main()

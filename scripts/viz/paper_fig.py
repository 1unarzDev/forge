"""Paper figure: three replay snapshots of one logged mission, the value curve of both methods, and two MuJoCo stills.

  python scripts/viz/paper_fig.py results/viz/runs/alns-greedy_s9.json results/viz/runs/ssi_s9.json \
      --times 1700,30,2100 --zoom west,floor,floor --captions 'merge to cross|stack to reach|split for totes' \
      --out paper/fig/replay_panels

Writes <out>.pdf/.png (7.16 in, IEEE double column) and <out>_col.pdf/.png (3.5 in, single column).
Map panels come from scripts/viz/replay.py (same reconstruction and checks as the video). The value curve is
plotted here from the same delivery events. The stills are unlabelled MuJoCo frames from scripts/viz/hero3d.py
(results/viz/raw/).
"""
import argparse
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP                                               # noqa: E402

from forge.exec.fleet import Fleet                                # noqa: E402
from forge.mission.world import generate_v2                      # noqa: E402

ZOOM = {'all': ((-100, 90), (-98, 54)), 'floor': ((-14, 90), (-36, 54)), 'rubble': ((-100, 12), (-34, 40)),
        'west': ((-100, 54), (-98, 40)), 'east': ((-20, 90), (-98, 54))}
RAW = os.path.join('results', 'viz', 'raw')
FS = 6.5                       # pt, figure text at print size
plt.rcParams.update({'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS - 0.5,
                     'ytick.labelsize': FS - 0.5, 'pdf.fonttype': 42})


def map_img(w, side, t, zoom, mapw, dpi=500):
    """Render one map snapshot whose axes are `mapw` inches wide (fonts shrink by panel width / mapw)."""
    (x0, x1), (y0, y1) = ZOOM[zoom]
    aspect = (y1 - y0) / (x1 - x0)
    W = mapw / 0.99
    H = W * aspect / (0.70 * 0.95 * 0.93) + 0.2
    R = RP.Renderer(w, [side], '', paper=True, size=(W, H), dpi=100)
    ax = R.maps[0]
    ax.set_title('')
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    R.frame(t)
    R.fig.canvas.draw()
    bb = ax.get_window_extent(R.fig.canvas.get_renderer()).transformed(R.fig.dpi_scale_trans.inverted())
    buf = io.BytesIO()
    R.fig.savefig(buf, format='png', dpi=dpi, bbox_inches=bb, facecolor=RP.BG)
    plt.close(R.fig)
    buf.seek(0)
    return plt.imread(buf)


def strip(files, crop):
    """Raw MuJoCo frames side by side, cropped to (row0, row1, col0, col1) fractions."""
    r0, r1, c0, c1 = crop
    ims = []
    for fn in files:
        im = plt.imread(os.path.join(RAW, fn))
        h, w = im.shape[:2]
        ims.append(im[int(r0 * h):int(r1 * h), int(c0 * w):int(c1 * w), :3])
    sep = np.ones((ims[0].shape[0], 8, 3), ims[0].dtype)
    out = [ims[0]]
    for im in ims[1:]:
        out += [sep, im]
    return np.concatenate(out, 1)


def still(ax, img, labels, title):
    ax.imshow(img)
    ax.axis('off')
    for k, txt in enumerate(labels):
        x = 0.01 + k / len(labels)
        ax.text(x, 0.97, txt, transform=ax.transAxes, va='top', ha='left', fontsize=FS - 0.5,
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.2))
    ax.set_title(title, loc='left', pad=2)


def value_panel(ax, sides, times, letters, title):
    H = sides[0].w.horizon
    cols = ['#c2410c', '#475569']
    for k, (s, c) in enumerate(zip(sides, cols)):
        ts = [0.0] + [d[0] for d in s.deliv] + [H]
        vs = np.cumsum([0.0] + [d[1] for d in s.deliv] + [0.0]) / s.worth * 100
        ax.step(np.array(ts) / 60, vs, where='post', color=c, lw=1.3)
        ax.text(0.03, 0.96 - 0.1 * k, f'{s.short}: {vs[-1]:.1f} %', color=c, transform=ax.transAxes,
                ha='left', va='top', fontsize=FS - 0.5, fontweight='bold')
    s = sides[0]
    for t, l in zip(times, letters):              # snapshot times, marked on the forge curve
        v = sum(d[1] for d in s.deliv if d[0] <= t) / s.worth * 100
        ax.plot([t / 60], [v], 'o', ms=2.5, color='#111827', zorder=5)
        ax.annotate(l, (t / 60, v), xytext=(-3, 4), textcoords='offset points', ha='right', fontsize=FS - 0.5,
                    color='#111827')
    ax.set_xlim(0, H / 60)
    ax.set_ylim(0, None)
    ax.set_xlabel('mission time (min)', labelpad=1)
    ax.set_ylabel('value delivered (% of worth)', labelpad=1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=2, pad=1)
    ax.set_title(title, loc='left', pad=2)


def build(w, sides, a, width):
    times = [float(x) for x in a.times.split(',')]
    double = width > 5
    caps = (a.captions if double or not a.captions_col else a.captions_col).split('|')
    zooms = a.zoom.split(',')
    ncol = 3 if double else 2
    pw = (width - 0.1) / ncol                        # panel width at print size
    imgs = [map_img(w, sides[0], t, z, pw / a.shrink) for t, z in zip(times, zooms)]
    H3 = json.load(open(os.path.join('results', 'viz', 'hero3d.json')))
    seed = sides[0].run['seed']
    assert H3['gap_seed'] == seed and H3['step_seed'] == seed, f'run hero3d.py gap step --seed {seed} first'
    gap = strip([f'gap_{r["n"]}.png' for r in H3['gap']], (0.18, 0.80, 0.08, 0.92))
    step = strip(['step_1.png', 'step_2.png'], (0.28, 0.66, 0.0, 1.0))
    def short(r, verb):                      # '1 base: drops in', '3 latched: cross'
        ok = r.get('crossed', r.get('climbed'))
        if r['n'] == 1:
            return '1 base: ' + (verb[0] + 's' if ok else verb[1])
        return f'{r["n"]} latched: ' + (verb[0] if ok else verb[2])
    gap_lab = [short(r, ('cross', 'drops in', 'drop in')) for r in H3['gap']]
    step_lab = [short(r, ('climb', 'stalls', 'stall')) for r in H3['step']]
    gap_cm, step_mm = H3['gap'][0]['gap_m'] * 100, H3['step'][0]['step_mm']
    # heights from the image aspects
    hm = max(im.shape[0] / im.shape[1] for im in imgs) * pw
    hs = max(gap.shape[0] / gap.shape[1], step.shape[0] / step.shape[1]) * pw
    hv = 0.62 * pw
    letters = [f'({chr(97 + k)})' for k in range(6)]
    if double:
        sw = 2 * pw                                  # stills span two columns, stacked
        hg = gap.shape[0] / gap.shape[1] * sw
        hst = step.shape[0] / step.shape[1] * sw
        rows = [hm + 0.25, hg + hst + 0.45]
        fig = plt.figure(figsize=(width, sum(rows)))
        gs = fig.add_gridspec(2, 3, height_ratios=rows, hspace=0.12, wspace=0.06, left=0.005, right=0.995,
                              top=0.975, bottom=0.01)
        map_axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
        sub = gs[1, 1:].subgridspec(2, 1, height_ratios=[hg + 0.2, hst + 0.2], hspace=0.1)
        vax, gax, sax = fig.add_subplot(gs[1, 0]), fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        vax_pos = True
    else:
        hg = gap.shape[0] / gap.shape[1] * width
        hst = step.shape[0] / step.shape[1] * width
        rows = [hm + 0.22, max(hm, hv) + 0.3, hg + 0.2, hst + 0.2]
        fig = plt.figure(figsize=(width, sum(rows)))
        gs = fig.add_gridspec(4, 2, height_ratios=rows, hspace=0.3, wspace=0.06, left=0.005, right=0.995,
                              top=0.98, bottom=0.03)
        map_axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])]
        vax = fig.add_subplot(gs[1, 1])
        gax, sax = fig.add_subplot(gs[2, :]), fig.add_subplot(gs[3, :])
        vax_pos = True
    for k, (ax, t, img, c) in enumerate(zip(map_axes, times, imgs, caps)):
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(f'{letters[k]} {RP.mmss(t)} {c}', loc='left', pad=2)
    value_panel(vax, sides, times, letters[:3], f'{letters[3]} value, seed {sides[0].run["seed"]}\n(chosen for illustration)')
    if vax_pos:          # make room for the value axis labels inside its grid cell
        b = vax.get_position()
        H_in = fig.get_size_inches()[1]
        vax.set_position([b.x0 + 0.38 / width, b.y0 + 0.32 / H_in, b.width - 0.45 / width, b.height - 0.5 / H_in])
    for ax in (gax, sax):
        ax.set_anchor('W')
    still(gax, gap, gap_lab, f'{letters[4]} MuJoCo: the {gap_cm:.1f} cm rubble-entry gap of seed {seed}')
    still(sax, step, step_lab, f'{letters[5]} MuJoCo: the {step_mm:.1f} mm detour step of seed {seed}, dusty (mu 0.45)')
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs=2, help='forge run, baseline run (same seed)')
    ap.add_argument('--times', required=True, help='three snapshot times (s)')
    ap.add_argument('--zoom', required=True, help='three regions: ' + ' | '.join(ZOOM))
    ap.add_argument('--captions', required=True, help='three |-separated captions')
    ap.add_argument('--captions-col', default='', help='shorter captions for the 3.5 in version')
    ap.add_argument('--shrink', type=float, default=0.82, help='map text scale at print size (1 = as on screen)')
    ap.add_argument('--out', default='paper/fig/replay_panels')
    a = ap.parse_args()
    Fleet.EXACT_KEYS = True
    runs = [json.load(open(f)) for f in a.runs]
    assert runs[0]['seed'] == runs[1]['seed']
    w = generate_v2(runs[0]['seed'], n_bases=8, load=4, scale=3)
    sides = [RP.load_side(w, f) for f in a.runs]
    for s in sides:
        assert not s.rc.issues, s.rc.issues[:5]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for width, suf in ((7.16, ''), (3.5, '_col')):
        fig = build(w, sides, a, width)
        fig.savefig(a.out + suf + '.pdf')
        fig.savefig(a.out + suf + '.png', dpi=300)
        plt.close(fig)
        print(a.out + suf, fig.get_size_inches())


if __name__ == '__main__':
    main()

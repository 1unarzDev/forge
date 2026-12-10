"""Build results/dashboard.html from the CSVs in results/ (`make dashboard`). Inline SVG, no libraries."""
import csv
import datetime
import html
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
R = os.path.join(ROOT, 'results')


def rd(p):
    p = os.path.join(R, p)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def climb_csv():
    """Steepest sustained climb vs payload for 1-4 latched bases (capability layer)."""
    from forge.cap import mech
    from forge.cap.body import Body, Item
    out = os.path.join(R, 'cap', 'climb.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for n in (1, 2, 3, 4):
        for P in range(0, 81, 5):
            b = Body.row(n)
            if P:
                b.items.append(Item(P, None, 0.1))
            ok = [s for s in np.arange(0, 30.01, 0.25) if mech.speed(b, math.radians(s)) > 0]
            rows.append(dict(bases=n, payload_kg=P, climb_deg=round(max(ok), 2) if ok else 0.0,
                             v_flat=round(mech.speed(b), 3)))
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


E = html.escape


def bar_chart(stats, ours):
    """Horizontal bars: mean value share with +-1 SE whiskers."""
    W, rowh, left, right, top = 640, 34, 170, 70, 26
    H = top + rowh * len(stats) + 28
    x = lambda v: left + v * (W - left - right)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Mean share of mission value by method">']
    for t in (0, .25, .5, .75, 1.0):
        s.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{H - 24}" class="grid"/>')
        s.append(f'<text x="{x(t):.1f}" y="{H - 8}" class="tick" text-anchor="middle">{t:.2f}</text>')
    for i, (m, mu, se, n) in enumerate(stats):
        y = top + i * rowh
        cls = 'bar ours' if m == ours else ('bar oracle' if 'oracle' in m else 'bar')
        wbar = x(mu) - left
        s.append(f'<g class="mark"><title>{E(m)}: {mu:.3f} ± {se:.3f} (n = {n})</title>'
                 f'<rect x="{left}" y="{y}" width="{wbar:.1f}" height="{rowh - 12}" rx="3" class="{cls}"/>'
                 f'<rect x="0" y="{y - 4}" width="{W}" height="{rowh}" fill="transparent"/></g>')
        s.append(f'<line x1="{x(mu - se):.1f}" x2="{x(mu + se):.1f}" y1="{y + (rowh - 12) / 2}" '
                 f'y2="{y + (rowh - 12) / 2}" class="whisk"/>')
        s.append(f'<text x="{left - 10}" y="{y + 15}" class="lab" text-anchor="end">{E(m)}</text>')
        s.append(f'<text x="{x(mu + se) + 6:.1f}" y="{y + 15}" class="val">{mu:.3f}</text>')
    s.append('</svg>')
    return ''.join(s)


def line_chart(rows):
    W, H, l, r, t, b = 640, 300, 48, 92, 16, 40
    xs = lambda v: l + v / 80 * (W - l - r)
    ys = lambda v: t + (1 - v / 25) * (H - t - b)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Steepest sustained climb vs payload, 1 to 4 bases">']
    for v in (0, 5, 10, 15, 20, 25):
        s.append(f'<line x1="{l}" x2="{W - r}" y1="{ys(v):.1f}" y2="{ys(v):.1f}" class="grid"/>'
                 f'<text x="{l - 8}" y="{ys(v) + 4:.1f}" class="tick" text-anchor="end">{v}°</text>')
    for v in (0, 20, 40, 60, 80):
        s.append(f'<text x="{xs(v):.1f}" y="{H - 20}" class="tick" text-anchor="middle">{v}</text>')
    s.append(f'<text x="{(l + W - r) / 2}" y="{H - 4}" class="tick" text-anchor="middle">payload (kg)</text>')
    for n in (1, 2, 3, 4):
        pts = [(float(q['payload_kg']), float(q['climb_deg'])) for q in rows if int(q['bases']) == n]
        d = ' '.join(f'{xs(p):.1f},{ys(c):.1f}' for p, c in pts)
        s.append(f'<polyline points="{d}" class="ln s{n}"/>')
        for p, c in pts:
            s.append(f'<circle cx="{xs(p):.1f}" cy="{ys(c):.1f}" r="7" fill="transparent" class="hit">'
                     f'<title>{n} base{"s" if n > 1 else ""}, {p:.0f} kg: {c:.1f}°</title></circle>')
        p, c = pts[-1]
        lab_y = ys(c) + 4 + {1: 6, 2: 2, 3: -2, 4: -6}[n] * (1 if c < 1 else 0)
        s.append(f'<circle cx="{xs(p):.1f}" cy="{ys(c):.1f}" r="4" class="end s{n}"/>'
                 f'<text x="{xs(p) + 8:.1f}" y="{lab_y:.1f}" class="lab">{n} base{"s" if n > 1 else ""}</text>')
    s.append('</svg>')
    return ''.join(s)


CSS = """
:root{--bg:#f6f7f9;--panel:#ffffff;--ink:#16202c;--ink2:#5a6676;--rule:#dfe3e9;--accent:#257de0;
--muted:#b7c0cc;--oracle:#8d98a7;--good:#0a7d2c;--warn:#a86400;--s1:#257de0;--s2:#f47230;--s3:#00a383;--s4:#c98a00;
--display:'IBM Plex Sans Condensed','Arial Narrow',sans-serif;--body:'IBM Plex Sans',system-ui,sans-serif;
--mono:'IBM Plex Mono',ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#11161d;--panel:#18202a;--ink:#e8edf3;
--ink2:#9aa6b5;--rule:#2a3441;--accent:#338ced;--muted:#4a5666;--oracle:#6c7889;--good:#3cc463;--warn:#e0a03a;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#11161d;--panel:#18202a;--ink:#e8edf3;--ink2:#9aa6b5;--rule:#2a3441;--accent:#338ced;
--muted:#4a5666;--oracle:#6c7889;--good:#3cc463;--warn:#e0a03a;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;
color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:15px/1.5 var(--body);padding-block:24px 48px;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1040px;margin:0 auto;display:grid;gap:20px}
header{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px 24px}
h1{font:600 30px/1.1 var(--display);letter-spacing:.01em;margin:0}
h2{font:600 19px/1.2 var(--display);margin:0 0 4px;text-wrap:balance}
.meta{font:12px var(--mono);color:var(--ink2)}
p{margin:0;max-width:68ch}.sub{color:var(--ink2);font-size:14px}
section{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:18px 20px;display:grid;gap:12px;
min-width:0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:20px}
.miles{display:flex;flex-wrap:wrap;gap:8px}
.chip{font:600 12px var(--mono);letter-spacing:.04em;padding:4px 10px;border-radius:999px;border:1px solid var(--rule);
color:var(--ink2)}.chip.on{border-color:var(--accent);color:var(--accent)}.chip.done{border-color:var(--good);color:var(--good)}
svg{width:100%;height:auto;display:block}
svg .grid{stroke:var(--rule);stroke-width:1}svg .tick{fill:var(--ink2);font:11px var(--mono)}
svg .lab{fill:var(--ink);font:12px var(--body)}svg .val{fill:var(--ink);font:600 12px var(--mono)}
svg .bar{fill:var(--muted)}svg .bar.ours{fill:var(--accent)}svg .bar.oracle{fill:var(--oracle)}
svg .whisk{stroke:var(--ink);stroke-width:1.5}
svg .ln{fill:none;stroke-width:2}svg .end{stroke:var(--panel);stroke-width:2}
svg .s1{stroke:var(--s1)}svg .end.s1{fill:var(--s1)}svg .s2{stroke:var(--s2)}svg .end.s2{fill:var(--s2)}
svg .s3{stroke:var(--s3)}svg .end.s3{fill:var(--s3)}svg .s4{stroke:var(--s4)}svg .end.s4{fill:var(--s4)}
svg .mark:hover rect.bar{opacity:.8}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--ink2)}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font:600 12px var(--mono);color:var(--ink2);letter-spacing:.03em}
td.best{font-weight:700;color:var(--accent)}
ul.status{margin:0;padding:0;list-style:none;display:grid;gap:8px}
ul.status li{display:grid;grid-template-columns:110px 1fr;gap:12px;align-items:baseline}
.pill{font:600 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;padding:2px 8px;border-radius:4px;
text-align:center;border:1px solid currentColor}.pill.run{color:var(--warn)}.pill.ok{color:var(--good)}
.pill.todo{color:var(--ink2)}
"""


def main():
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                            cwd=ROOT).stdout.strip()
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    main = rd('dev/main8.csv')                      # bench_auction table (ALNS, controls); wins over duplicates
    seen = {r['method'] for r in main}
    dev = main + [r for r in rd('dev/policies.csv') + rd('dev/baselines.csv') if r['method'] not in seen]
    climb = climb_csv()
    order = ['singles', 'coalition', 'random-sm', 'price-sm', 'itags', 'menu-tuned', 'ssi', 'menu-oracle', 'splitmerge-greedy', 'splitmerge-rollout', 'alns-ssi-frozen', 'auction', 'alns-greedy']
    order += sorted({r['method'] for r in dev} - set(order))
    stats = []
    for m in order:
        v = [float(r['frac']) for r in dev if r['method'] == m]
        if v:
            stats.append((m, float(np.mean(v)), float(np.std(v) / math.sqrt(len(v))), len(v)))
    seeds = sorted({int(r['seed']) for r in dev})
    methods = [m for m, *_ in stats]
    trows = []
    for sd in seeds:
        vals = {r['method']: float(r['frac']) for r in dev if int(r['seed']) == sd}
        best = max((v for k, v in vals.items() if 'oracle' not in k), default=None)
        tds = ''.join(f'<td class="{"best" if vals.get(m) == best and "oracle" not in m else ""}">'
                      f'{vals[m]:.3f}</td>' if m in vals else '<td>–</td>' for m in methods)
        trows.append(f'<tr><td>mixed-s{sd}</td>{tds}</tr>')
    dev_commit = dev[0]['commit'] if dev else '–'
    val = rd('crane_ac/validation.csv')
    vrows = ''.join(f'<tr><td>{E(r.get("scenario", ""))}</td><td>{E(r.get("metric", ""))}</td>'
                    f'<td>{E(r.get("crane", ""))}</td><td>{E(r.get("mujoco", ""))}</td><td>{E(r.get("unit", ""))}</td>'
                    f'<td style="text-align:left">{E(r.get("note", ""))}</td></tr>' for r in val)
    status = [
        ('ok', 'SYSTEM v1', 'Architecture: mobile mecanum bases, capability from mechanics, CRANE-AC, fleet-schedule planner.'),
        ('ok', 'Capability', 'Loads, traction, speed–torque, tipping, gaps, clearance, lift and stack reach (forge/cap).'),
        ('ok', 'Executor', 'Event executor with merges, splits, coalitions, dock retries, home-reachability.'),
        ('ok', 'CRANE-AC v0', 'Matches MuJoCo on five scenarios; 2–3× faster on CPU, merge 18× faster; MuJoCo Warp on GPU still 3–11× faster.'),
        ('run', 'Consolidate', 'Branches s3-xb, alloc-wip, sim-fix, gen-model into main (worker 3).'),
        ('ok', 'Sources', 'Verified datasheets and papers in SOURCES.md; remaining ASSUMED values are swept.'),
        ('ok', 'Planner v1', 'Greedy with mechanics rules (R1 pruning), rollout lookahead over known tasks.'),
        ('run', 'ALNS', 'Decoder ALNS over task priorities and body-size hints, rolling horizon (worker 5).'),
        ('run', 'Physics check', 'Capability layer and rules R1–R7 against CRANE-AC and MuJoCo (worker 2).'),
    ]
    st = ''.join(f'<li><span class="pill {c}">{"done" if c == "ok" else ("running" if c == "run" else "next")}</span>'
                 f'<span><b>{E(a)}.</b> {E(b)}</span></li>' for c, a, b in status)
    leg = ''.join(f'<span><i style="background:var(--s{n})"></i>{n} base{"s" if n > 1 else ""}</span>'
                  for n in (1, 2, 3, 4))
    page = f"""<title>forge results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Sans:wght@400;600;700&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header><h1>forge results</h1><span class="meta">built {now} · main @ {commit}</span></header>
<p class="sub">Modular mecanum fleets that merge for capability and split for parallelism. All numbers are dev-world results
from the current simulator. None are hardware results.</p>
<div class="miles"><span class="chip on">M0 world: in progress</span><span class="chip on">M1 core system: in progress</span>
<span class="chip">M2 frontier</span><span class="chip">M3 stress</span><span class="chip">M4 paper</span></div>
<section><h2>Build status</h2><ul class="status">{st}</ul></section>
<div class="grid2">
<section><h2>Share of mission value delivered</h2>
<p class="sub">Dev missions: {len(seeds)} mixed sites, 8 heterogeneous bases, 32 tasks (load 4), 120 m site (scale 3), half the tasks arriving during the mission. Baselines are cited and tuned on separate training missions with 132 runs each. Mean ± 1 SE.
The tuned menu is the best fixed partition chosen on separate training missions. The oracle menu is chosen per mission
on that mission, so it is an upper bound for fixed designs. Commit {E(dev_commit)}.</p>
{bar_chart(stats, 'splitmerge-rollout')}</section>
<section><h2>Merging lets loaded bodies climb</h2>
<p class="sub">Steepest sustained climb by payload for 1–4 latched bases. Flat-floor speed barely changes with load, so
merging pays on slopes, where it is limited by continuous motor torque and then by mecanum traction (μ/√2, μ = 0.6).
Drive values are goBILDA 5203 datasheet numbers.</p>
<div class="legend">{leg}</div>{line_chart(climb)}</section>
</div>
<section><h2>Per-mission results</h2><p class="sub">Best non-oracle method per mission in bold.</p>
<div class="tbl"><table><thead><tr><th>mission</th>{''.join(f'<th>{E(m)}</th>' for m in methods)}</tr></thead>
<tbody>{''.join(trows)}</tbody></table></div></section>
<section><h2>CRANE-AC vs MuJoCo</h2>
{('<div class="tbl"><table><thead><tr><th>scenario</th><th>metric</th><th>CRANE-AC</th><th>MuJoCo</th><th>unit</th><th style="text-align:left">note</th></tr></thead><tbody>' + vrows + '</tbody></table></div>') if val else '<p class="sub">Validation is running. Results will appear here when the engine reports.</p>'}
</section>
</div>"""
    out = os.path.join(R, 'dashboard.html')
    with open(out, 'w') as f:
        f.write(page)
    print(out)


if __name__ == '__main__':
    main()

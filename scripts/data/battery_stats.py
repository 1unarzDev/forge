"""Cell-to-cell capacity spread and capacity fade from the NASA PCoE accelerated-life battery dataset (Fricke,
Nascimento, Viana 2023, "An accelerated Life Testing Dataset for Lithium-Ion Batteries with Constant and Variable
Loading Conditions", MIT licence; data/external/nasa_pcoe_battery/battery_alt_dataset.zip, gitignored), mapped to the
catalogue-v2 base pack (3S4P Samsung INR18650-35E) for the faults layer (forge/exec/faults.py, pack='pcoe').

  python -I scripts/data/battery_stats.py <battery_alt_dataset.zip | extracted dir>  -> results/data/battery_stats.json

What the data is (checked here, not assumed): 2S Li-ion packs (8.34 V at rest after charge = 2 x 4.17 V), reference
discharges at a constant 2.5 A (mission_type 0) that start every pack's life and recur every ~20 missions, and regular
full-depth discharge missions at 7.5-19 A (README: constant or random-step current). Capacity is measured here as the
integral of the load current over each reference discharge (the dataset has no capacity column). The cell type is
not named in the data files; ~2.45 Ah at 1C and 19 A missions fit an 18650 power cell (25R class, 2500 mAh nominal).

Pack mapping (derived, checked by Monte Carlo below). A 2S pack's capacity is that of its weaker cell. With iid normal
cells (mean mu, sd s) the minimum of k has mean mu - e_k s and sd d_k s (k=2: e = 1/sqrt(pi) = 0.564, d = sqrt(1 - 1/pi)
= 0.826; k=3: e = 0.846, d = 0.748). So CV_cell = CV_2S / d_2 (to first order in CV). The catalogue-v2 pack is 3S4P:
each parallel group of 4 sums its cells (CV_group = CV_cell / sqrt(4)); the series string delivers the weakest group's
capacity, so capacity_pack / nominal = 1 - e_3 CV_cell / 2 on average with relative sd d_3 CV_cell / 2.

Fade: capacity at each reference discharge vs equivalent full cycles (EFC = discharged Ah / initial capacity), linear
fit per pack while capacity >= 80 % of initial
(recommissioned packs: first life stage only, capacity >= 2.2 Ah, where they run at a regular constant current). These are accelerated tests (3-8C missions); the faults layer keeps
the cell datasheet's fade anchor for the mean (35E: >= 60 % after 500 cycles at 0.5C charge / 1C discharge) and takes
only the measured *relative spread* of fade rates between packs of the same load condition.
"""
import io
import json
import math
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

SRC = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                                                          'results', 'data', 'battery_stats.json')
COLS = ['time', 'mode', 'voltage_charger', 'current_load', 'mission_type']
# load condition per pack (folder READMEs): regular constant current, regular random-step, recommissioned first stage
COND = {'00': 'cc16.0', '10': 'cc16.0', '01': 'cc9.3', '11': 'cc9.3', '22': 'cc12.9', '31': 'cc12.9',
        '23': 'cc14.3', '52': 'cc14.3', '20': 'cc19.0', '30': 'cc19.0', '21': 'cc19.0',
        '41': 'var14.3', '51': 'var14.3', '40': 'var17.0', '50': 'var17.0',
        # recommissioned packs: first life stage (until ~2.2 Ah) at the regular constant-current levels
        '32': 'cc16.0', '02': 'cc16.0', '33': 'cc16.0', '12': 'cc16.0', '24': 'cc16.0', '03': 'cc16.0',
        '25': 'cc16.0', '53': 'cc14.3'}
STAGE1_AH = 2.2                        # recommissioned packs switch load level at ~2.2 Ah (folder README)
GROUPS = ('regular_alt_batteries', 'recommissioned_batteries')      # second-life packs are not fresh: excluded


def files():
    if SRC.endswith('.zip'):
        z = zipfile.ZipFile(SRC)
        for n in sorted(z.namelist()):
            parts = n.split('/')
            if (len(parts) == 3 and parts[0] == 'battery_alt_dataset' and parts[1] in GROUPS
                    and re.fullmatch(r'battery\d\d\.csv', parts[2])):
                yield parts[1], parts[2][7:9], (lambda n=n: io.BytesIO(z.read(n)))
    else:
        for g in GROUPS:
            d = os.path.join(SRC, g)
            for f in sorted(os.listdir(d)):
                if re.fullmatch(r'battery\d\d\.csv', f):
                    yield g, f[7:9], (lambda p=os.path.join(d, f): p)


def segments(d):
    """Discharge segments: (t0, duration s, mission type, mean A, Ah)."""
    m = d['mode'].to_numpy()
    t = d['time'].to_numpy()
    I = np.nan_to_num(d['current_load'].to_numpy())
    mt = d['mission_type'].to_numpy()
    cut = np.flatnonzero(np.diff(m) != 0) + 1
    out = []
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(m)]):
        if m[s] != -1 or e - s < 3:
            continue
        dt = np.diff(t[s:e], prepend=t[s])
        k = mt[s:e]
        typ = int(np.nanmax(k)) if np.isfinite(k).any() else -1
        out.append((float(t[s]), float(t[e - 1] - t[s]), typ, float(I[s:e][I[s:e] > 0.1].mean()) if (I[s:e] > 0.1).any()
                    else 0.0, float((I[s:e] * dt).sum() / 3600.0)))
    return pd.DataFrame(out, columns=['t0', 'dur', 'type', 'amps', 'ah'])


packs = {}
for grp, pid, opener in files():
    d = pd.read_csv(opener(), usecols=COLS)
    v_rest = float(d.loc[(d['mode'] == 0) & (d['voltage_charger'] > 1.0), 'voltage_charger'].quantile(0.99))
    S = segments(d)
    del d
    ref = S[(S.type == 0) & (S.amps > 2.3) & (S.amps < 2.7) & (S.dur > 1500)]
    if ref.empty:
        continue
    S['cum_ah'] = S.ah.cumsum()
    c0 = float(ref.ah.iloc[0])
    efc = (S.loc[ref.index, 'cum_ah'] - S.loc[ref.index, 'ah']).to_numpy() / c0     # throughput before each ref
    cap = ref.ah.to_numpy()
    keep = cap >= (STAGE1_AH if grp == 'recommissioned_batteries' else 0.8 * c0)
    fade = float(np.polyfit(efc[keep], cap[keep] / c0, 1)[0]) if keep.sum() >= 3 else None
    packs[pid] = dict(group=grp, cond=COND.get(pid, '?'), v_rest_p99=round(v_rest, 3), c0_ah=round(c0, 4),
                      ref_amps=round(float(ref.amps.iloc[0]), 3), n_missions=int((S.type == 1).sum()),
                      n_refs=int(len(ref)), ref_cap_ah=[round(float(x), 4) for x in cap],
                      ref_efc=[round(float(x), 2) for x in efc], cap_end_rel=round(float(cap[-1] / c0), 4),
                      fade_per_100efc=None if fade is None else round(-100 * fade, 4),
                      mission_amps=round(float(S.loc[S.type == 1, 'amps'].mean()), 2) if (S.type == 1).any() else None)
    print(pid, packs[pid]['cond'], packs[pid]['c0_ah'], packs[pid]['fade_per_100efc'], packs[pid]['n_refs'],
          flush=True)

c0 = np.array([p['c0_ah'] for p in packs.values()])
cv2 = float(c0.std(ddof=1) / c0.mean())
E2, D2 = 1 / math.sqrt(math.pi), math.sqrt(1 - 1 / math.pi)


def order_min(k, n=400_000, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, k)).min(1)
    return float(-x.mean()), float(x.std())


e3, d3 = order_min(3)
cv_cell = cv2 / D2
cv_pack = d3 * cv_cell / 2
mean_pack = 1 - e3 * cv_cell / 2
# Monte Carlo check of the 3S4P mapping with cells drawn at cv_cell
rng = np.random.default_rng(1)
cells = 1 + cv_cell * rng.standard_normal((200_000, 3, 4))
pk = cells.sum(2).min(1) / 4
# and of the 2S inversion: 2S packs from cells at cv_cell reproduce cv2
s2 = (1 + cv_cell * rng.standard_normal((200_000, 2))).min(1)

# fade spread within a load condition (relative sd of the per-pack linear fade rate about its condition mean)
fr = pd.DataFrame([(p['cond'], p['fade_per_100efc']) for p in packs.values() if p['fade_per_100efc'] is not None],
                  columns=['cond', 'fade'])
rel = []
for c, g in fr.groupby('cond'):
    if len(g) >= 2:
        rel += list(g.fade / g.fade.mean() - 1)
rel = np.array(rel)
cc = fr[fr.cond.str.startswith('cc')].copy()
cc['amps'] = cc.cond.str[2:].astype(float)
slope, icpt = np.polyfit(cc.amps, cc.fade, 1) if len(cc) >= 3 else (None, None)

out = dict(
    source='NASA PCoE / UCF PML accelerated life testing dataset (Fricke, Nascimento, Viana 2023), MIT licence',
    n_packs=len(packs), packs=packs,
    chemistry_check=dict(v_rest_p99_median=float(np.median([p['v_rest_p99'] for p in packs.values()])),
                         note='2S Li-ion (2 x ~4.2 V at full charge); capacity from integrated 2.5 A reference '
                              'discharges'),
    initial_capacity_ah=dict(mean=round(float(c0.mean()), 4), sd=round(float(c0.std(ddof=1)), 4),
                             min=round(float(c0.min()), 4), max=round(float(c0.max()), 4)),
    cv_2s_pack=round(cv2, 5),
    cv_cell=round(cv_cell, 5),
    pack_3s4p=dict(cv=round(cv_pack, 5), mean_rel=round(mean_pack, 5), e3=round(e3, 4), d3=round(d3, 4),
                   mc_cv=round(float(pk.std() / pk.mean()), 5), mc_mean_rel=round(float(pk.mean()), 5),
                   mc_check_cv_2s=round(float(s2.std() / s2.mean()), 5),
                   mapping='CV_cell = CV_2S / sqrt(1 - 1/pi); 3S4P: mean 1 - e3 CV_cell / 2, CV = d3 CV_cell / 2 '
                           '(min of 3 iid normal group sums, each group sd CV_cell / sqrt(4))'),
    fade=dict(per_100efc_by_pack={k: p['fade_per_100efc'] for k, p in packs.items()},
              per_100efc_mean=round(float(fr.fade.mean()), 4), per_100efc_min=round(float(fr.fade.min()), 4),
              per_100efc_max=round(float(fr.fade.max()), 4),
              rel_sd_within_condition=round(float(rel.std(ddof=1)), 4) if len(rel) > 2 else None,
              n_within_condition=int(len(rel)),
              per_100efc_by_condition={c: round(float(g.fade.mean()), 4) for c, g in fr.groupby('cond')},
              n_by_condition={c: int(len(g)) for c, g in fr.groupby('cond')},
              cc_linear_vs_amps=None if slope is None else dict(slope_per_A=round(float(slope), 4),
                                                                 intercept=round(float(icpt), 4)),
              note='accelerated (3-8C missions); use the relative spread, not the absolute rate, for 0.1-0.5C use'),
)
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
with open(OUT, 'w') as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('packs',)}, indent=1))

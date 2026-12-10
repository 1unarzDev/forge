"""Statistics from the footwear-warehouse order-picking dataset (data/external/warehouse_footwear, gitignored) that
ground the v2 mission generator: order arrivals (rate, burstiness), lines and units per order, pick-level heights.
  python -I scripts/data/warehouse_stats.py <dataset dir>   -> results/data/warehouse_stats.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1]
co = pd.read_csv(os.path.join(D, 'Customer_Order.csv'), sep=';', encoding='utf-8-sig')
co.columns = [c.strip() for c in co.columns]
co['t'] = pd.to_datetime(co['creationDate'], format='%d/%m/%Y %H:%M')
orders = co.groupby('orderNumber').agg(t=('t', 'min'), lines=('Reference', 'size'),
                                        units=('quantity (units)', 'sum'))
out = {'n_order_lines': int(len(co)), 'n_orders': int(len(orders)),
       'span': [str(orders.t.min()), str(orders.t.max())]}
q = lambda s: {k: float(v) for k, v in zip(('p10', 'p25', 'p50', 'p75', 'p90', 'mean'),
                                           list(np.percentile(s, [10, 25, 50, 75, 90])) + [float(np.mean(s))])}
out['lines_per_order'] = q(orders.lines)
out['units_per_order'] = q(orders.units)
out['units_per_line'] = q(co['quantity (units)'])
# arrivals: orders per working hour (hours with at least one order), dispersion index var/mean (1 = Poisson)
ph = orders.set_index('t').resample('1h').size()
ph = ph[ph > 0]
out['orders_per_active_hour'] = q(ph)
out['dispersion_per_hour'] = float(ph.var() / ph.mean())
gaps = orders.t.sort_values().diff().dt.total_seconds().dropna()
gaps = gaps[gaps < 3600]                                  # within-shift inter-arrival times
out['interarrival_s_within_shift'] = q(gaps)
out['interarrival_cv'] = float(gaps.std() / gaps.mean())
out['share_simultaneous'] = float((gaps == 0).mean())    # minute resolution: same-minute batches
# share of orders by hour of day (demand drift over a shift)
hod = orders.t.dt.hour.value_counts(normalize=True).sort_index()
out['share_by_hour_of_day'] = {int(k): round(float(v), 4) for k, v in hod.items()}
# pick levels
sl = pd.read_csv(os.path.join(D, 'Storage_Location.csv'))
out['storage_z_levels'] = {int(k): int(v) for k, v in sl['z'].value_counts().sort_index().items()}
out['storage_xy_extent_units'] = [float(sl.x.min()), float(sl.x.max()), float(sl.y.min()), float(sl.y.max())]
pw = pd.read_csv(os.path.join(D, 'Picking_Wave.csv'), sep=';', encoding='utf-8-sig')
pw.columns = [c.strip() for c in pw.columns]
pw['loc'] = pw['locations'].astype(str).str.strip()
z = pw.merge(sl.rename(columns={'originalLocation': 'loc'}), on='loc', how='left')['z']
out['pick_z_level_share'] = {int(k): round(float(v), 4) for k, v in z.dropna().value_counts(normalize=True).sort_index().items()}
out['pick_rows_matched'] = float(z.notna().mean())
os.makedirs('results/data', exist_ok=True)
json.dump(out, open('results/data/warehouse_stats.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
# waves: orders per wave, waves per working day, and time from a day's first order to each wave's release
wv = co.groupby('waveNumber').agg(t=('t', 'min'), orders=('orderNumber', 'nunique'), lines=('Reference', 'size'))
wv['day'] = wv.t.dt.date
out['orders_per_wave'] = q(wv.orders)
out['waves_per_day'] = q(wv.groupby('day').size())
first = wv.groupby('day').t.transform('min')
span = (wv.groupby('day').t.transform('max') - first).dt.total_seconds()
frac = ((wv.t - first).dt.total_seconds() / span.where(span > 0)).dropna()
out['wave_release_frac_of_day'] = q(frac)
day_orders = wv.groupby('day').orders.sum()
first_wave_share = wv.sort_values('t').groupby('day').orders.first() / day_orders
out['first_wave_share_of_day'] = q(first_wave_share)
json.dump(out, open('results/data/warehouse_stats.json', 'w'), indent=1)
print({k: out[k] for k in ('orders_per_wave', 'waves_per_day', 'wave_release_frac_of_day', 'first_wave_share_of_day')})
# compact per-day profile for the v2 generator (committed): normalized creation time in the day's order span
# (0..1, 3 decimals) and lines per order, days with >= 20 orders
days = []
for d, g in orders.assign(day=orders.t.dt.date).groupby('day'):
    if len(g) < 20:
        continue
    s = (g.t - g.t.min()).dt.total_seconds()
    sp = s.max()
    if sp <= 0:
        continue
    days.append({'day': str(d), 'f': [round(float(x), 3) for x in s / sp], 'lines': [int(x) for x in g.lines]})
json.dump({'source': 'Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company (Mendeley Data); '
                     'derived by scripts/data/warehouse_stats.py', 'days': days},
          open('forge/mission/warehouse_days.json', 'w'), separators=(',', ':'))
print('days', len(days), 'orders', sum(len(x['f']) for x in days))

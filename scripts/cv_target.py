"""Control-variate advantage targets (lead's test of the noise explanation for the full-mission target).

The full-target and known-target pi_0 runs on a training seed record the same decisions and candidates (same
behaviour policy, exploration and recorder streams; checked here row by row), so each row has both y_known (known-task
continuation) and y_full (full-mission continuation). The known-task value is a control variate for the full return:
  y_cv = y_known + (y_full - (a + b * y_known)),   (a, b) = least squares of y_full on y_known over all rows,
i.e. the known value plus what the future adds beyond its linear prediction from the known value.

  python scripts/cv_target.py results/learn/v2var/pi0/data results/learn/v2var_full/pi0/data results/learn/v2var_cv/pi0/data
"""
import glob, os, sys

import numpy as np

kdir, fdir, out = sys.argv[1:4]
pairs = []
for fn in sorted(glob.glob(f'{fdir}/m*.npz')):
    kn = os.path.join(kdir, os.path.basename(fn))
    if not os.path.exists(kn):
        continue
    zk, zf = dict(np.load(kn)), dict(np.load(fn))
    assert np.allclose(zk['X'], zf['X']) and np.array_equal(zk['g'], zf['g']), fn      # same decisions / candidates
    pairs.append((os.path.basename(fn), zk, zf))
yk = np.concatenate([p[1]['y'] for p in pairs])
yf = np.concatenate([p[2]['y'] for p in pairs])
b, a = np.polyfit(yk, yf, 1)
r = yf - (a + b * yk)
print(f'{len(pairs)} missions, {len(yk)} rows: y_full = {a:+.3f} + {b:.3f} y_known; sd y_known {yk.std():.3f}, '
      f'sd y_full {yf.std():.3f}, sd residual {r.std():.3f}, corr {np.corrcoef(yk, yf)[0, 1]:.3f}')
os.makedirs(out, exist_ok=True)
for name, zk, zf in pairs:
    z = dict(zk)
    z['y'] = zk['y'] + (zf['y'] - (a + b * zk['y']))
    z['tag'] = 'cv'
    np.savez_compressed(os.path.join(out, name), **z)

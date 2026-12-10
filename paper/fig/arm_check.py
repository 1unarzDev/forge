"""Arm reach-tip law check and capacity table for the paper (W-c, forge/cap/arm.py).

    TMPDIR=.tmp PYTHONPATH=. .venv/bin/python paper/fig/arm_check.py > paper/fig/arm_check.txt
"""
import subprocess

from forge.cap import arm
from forge.cap.body import Body

commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
rows = arm.check()
print(f'# forge.cap.arm.check() at {commit}: {sum(r[4] for r in rows)}/{len(rows)} agree (closed form vs numeric tip)')
print('# arm.capacity(body, standoff, z_obj) in kg, Bm312 bases, arm on the last cell; z = 0.2 / 0.5 / 0.8 m')
for name, cells in {'1': [(0, 0)], 'row2': [(0, 0), (1, 0)], 'row3': [(0, 0), (1, 0), (2, 0)],
                    'block2x2': [(0, 0), (1, 0), (0, 1), (1, 1)]}.items():
    b = Body({c: 'Bm312' for c in cells}, {max(cells): ['arm']})
    for so in (0.05, 0.2, 0.35):
        print(name, 'standoff', so, [round(float(arm.capacity(b, so, z)), 2) for z in (0.2, 0.5, 0.8)])

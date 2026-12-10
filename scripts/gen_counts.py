"""Design-space counts of catalogue-v2 bodies (forge/learn/generator.py count_space_burnside; exact, checked against
enumeration in tests/learn/test_generator.py) -> results/learn/generator_counts.txt.

    TMPDIR=.tmp PYTHONPATH=. nice python scripts/gen_counts.py
"""
import time

from forge.learn import generator as g
from forge.mission.world import inventory

INVS = {
    'v2 8 bases (generate_v2 + manip)': ({'Bm435': 2, 'Bm312': 3, 'Bm117': 2, 'Bbig': 1, 'lifter': 3, 'camera': 2,
                                          'arm': 2, 'gripper': 2}, 8),
    'v2 20 bases': (dict(inventory(20), arm=5, gripper=5), 8),
}
lines = []
t0 = time.time()
lines.append('shapes (fixed polyominoes, long side along x, up to axis-preserving symmetry): '
             + ', '.join(f'n={n}: {len(g.shapes(n))}' for n in range(1, 9)))
for name, (inv, nmax) in INVS.items():
    lines.append(f'\n{name}: {inv}')
    for kind in g.KINDS:
        c = g.count_space_burnside(kind, inv, nmax)
        cum = 0
        parts = []
        for n in range(1, nmax + 1):
            cum += c[n]
            parts.append(f'<={n}: {cum:,}')
        lines.append(f'  {kind:8s} ' + '  '.join(parts))
        print(lines[-1], flush=True)
lines.append(f'\n({time.time() - t0:.0f} s)')
txt = '\n'.join(lines)
print(txt)
with open('results/learn/generator_counts.txt', 'w') as f:
    f.write(txt + '\n')

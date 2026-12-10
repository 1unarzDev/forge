"""Worker 19 check of the design-space counts quoted in the paper (worker 15's generator, branch a3f26459)."""
import importlib.util
import inspect
import sys
from collections import Counter

spec = importlib.util.spec_from_file_location('gen15', sys.argv[1])
g = importlib.util.module_from_spec(spec)
sys.modules['gen15'] = g
spec.loader.exec_module(g)
from forge.mission.world import inventory  # noqa: E402

inv20 = dict(inventory(20), arm=5, gripper=5)
inv8 = {'Bm435': 2, 'Bm312': 3, 'Bm117': 2, 'Bbig': 1, 'lifter': 3, 'camera': 2, 'arm': 2, 'gripper': 2}
print('inv20', inv20)
print('enumerate_designs sig:', inspect.signature(g.enumerate_designs))
for kind in ('move', 'reach'):
    c = g.count_space_burnside(kind, inv8, 4)
    try:
        e = list(g.enumerate_designs(kind, inv8, 4))
        print(kind, 'burnside n<=4 total', sum(c[n] for n in range(1, 5)), 'enumerated total', len(e))
    except Exception as ex:
        print(kind, 'burnside', dict(c), 'enum failed', repr(ex))
for name, inv in (('8', inv8), ('20', inv20)):
    for kind in g.KINDS:
        c = g.count_space_burnside(kind, inv, 8)
        print(name, kind, f'{sum(c[n] for n in range(1, 9)):,}', flush=True)

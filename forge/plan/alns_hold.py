"""ALNS with coalition reservation ('hold'): the decoder may reserve bodies for a high-worth joint task.

Why (frozen world paper-world-v1, 8 bases; litters = 80 kg x 2 m rigid items, 11 % of worth): alns-greedy serves
0.22-0.37 of litter value, SSI 0.51-0.52. With no latched option across the rubble gaps, a litter needs an unlatched
two-row coalition of 4-6 specific bases (seed 1: Bbig + both Bm117 + a Bm312), all idle at once before the deadline.
The ALNS decoder (forge/plan/alns.py) dispatches, at each event time, the highest-priority task that has an option
among the bodies idle *now*; a litter at the front of the order has none (its members are out on short jobs), so it
is skipped and the next tasks take the bases as they free, one by one: the coalition never forms (seed 1: litter 11
released at 42 s, first option at 562 s, past its 519 s deadline; SSI and reshape-ssi serve it at 230-270 s). SSI
gets it because a pair leg is synchronised at the later of its bodies' schedule ends: the earlier body waits.

Fix: a per-task gene 'hold' (stored in Enc.pref, so warm starts and memo keys carry it). For a held rigid task the
decoder also builds options over the idle bodies plus the bodies that free up within `wait` s (nearest first; the job
starts when its last member is free: Fleet._finish), so the idle members are reserved for it now and the busy ones
join when they finish. Only the encoding decides which tasks are held (operator 'reserve': hold a rigid task and move
it earlier; 'flip_pref' cycles None -> coal -> latched -> hold); the greedy continuation and the plain greedy decode
are unchanged, so the executed plan is still never worse than greedy on the known tasks. The executor offers the same
wait options for every rigid task (a superset; ALNS only takes the plan's jobs), built by the same function, so a
held plan's jobs match the executor's options exactly in expected mode.
"""

from forge.plan.alns import OPS, ALNSFleet, Decoder, Enc, rigid
from forge.plan.greedy_plus import PlusOptions

OPS_HOLD = OPS + ('reserve',)


class HoldDecoder(PlusOptions, Decoder):
    hold = frozenset()

    def options(self, task, idle, t):
        if task.id in self.hold:
            return PlusOptions.options(self, task, idle, t)
        return Decoder.options(self, task, idle, t)

    def decode(self, enc, t0, prefix=None, until=float('inf')):
        self.hold = frozenset(i for i, p in enc.pref.items() if p == 'hold')
        return Decoder.decode(self, enc, t0, prefix, until)


class ALNSHold(PlusOptions, ALNSFleet):
    def __init__(self, world, wait=900.0, **kw):
        kw.setdefault('ops', OPS_HOLD)
        super().__init__(world, **kw)
        self.wait = float(wait)
        self.fill = False

    def _base(self):
        c = self.clone()
        c.__class__ = HoldDecoder
        c.trace = []
        return c

    def _context(self, opts, t, open_):
        # operator facts from the options over the idle bodies only (the executor's wait options are a superset)
        return ALNSFleet._context(self, [o for o in opts if all(self.bodies[b].free <= t for b in o.members)],
                                  t, open_)

    def op_flip_pref(self, enc, rng):
        pool = self.ctx['rigid']
        if not pool:
            return None
        i = pool[rng.integers(len(pool))]
        e = enc.copy()
        e.pref[i] = {None: 'coal', 'coal': 'latched', 'latched': 'hold', 'hold': None}[enc.pref.get(i)]
        return e

    def op_reserve(self, enc, rng):
        """Hold a rigid task (or release a held one) and move a newly held task earlier in the order."""
        pool = self.ctx['rigid']
        if not pool:
            return None
        i = pool[rng.integers(len(pool))]
        e = enc.copy()
        if enc.pref.get(i) == 'hold':
            e.pref.pop(i)
            return e
        e.pref[i] = 'hold'
        p = e.perm.index(i)
        if p > 0:
            e.perm.pop(p)
            e.perm.insert(int(rng.integers(0, p)), i)
        return e

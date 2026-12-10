"""Greedy split/merge with two dispatch fixes from the per-family attribution (paper world, 8 bases, 12 seeds):

  totes (31 % of worth): greedy 0.84 vs singles 0.96. The lam score (value - lam x bases x seconds) is a ranking
      device, but Fleet.choose also uses it as a threshold: a job is only dispatched if its score is positive. A
      one-line order (median order size 1) earns ~5-15 while lam x 1 base x a 200-400 s trip costs 6-12, so many tote
      orders never score positive and idle bases sit next to them until their value decays.
      fill: if no option scores positive, an idle body still takes the best-scoring option with positive value.
  litters (11 %): greedy 0.31 vs SSI 0.56; tows (7 %): greedy 0.49 vs best menu 0.75. Both need several bases at
      once (two-row coalitions under a 2 m litter, long latched rows for a sled). Greedy builds options only from
      the bodies idle now and dispatches every body the moment it frees, so enough idle bases rarely coexist: the
      joint task waits forever. SSI's pair legs synchronise two bodies at the later of their schedule ends.
      wait = W s: for rigid items, tows and drags the options are also built over bodies that free up within W s
      (nearest first, the job starts when its last member is free; the executor already handles busy members:
      Fleet._finish starts at the members' latest free time). Only options using such a body are added.

Classes (mixins, so the same rules serve the greedy executor, the ALNS decoder and the ALNS executor):
  GreedyPlus    Fleet('splitmerge', score='lam') with fill / wait
  PlusDecoder   ALNS decoder whose base policy and options follow the same rules
  ALNSPlus      ALNSFleet whose options include the wait options and whose decoder is PlusDecoder
fill=False, wait=0 reproduce the plain classes exactly.
"""

import math

from forge.exec.fleet import Fleet
from forge.plan.alns import ALNSFleet, Decoder, rigid
from forge.plan.auction import restrict


class _Union:
    def __init__(self, *tracks):
        self.tracks = [x for x in tracks if x is not None]

    def read(self):
        out = set()
        for x in self.tracks:
            out |= x.read()
        return out


class _Fixed:
    def __init__(self, bodies):
        self.bodies = set(bodies)

    def read(self):
        return set(self.bodies)


class PlusOptions:
    wait = 0.0

    def options(self, task, idle, t):
        if self._track:
            self._read = None
        out = super().options(task, idle, t)
        if self.wait > 0 and (rigid(task) or task.kind in ('tow', 'drag')):
            soon = sorted((b for b, s in self.bodies.items() if t < s.free <= t + self.wait),
                          key=lambda b: self.bodies[b].free)
            if soon:
                r0 = self._read if self._read is not None else _Fixed(idle)   # (a memo hit read no candidates)
                ext = restrict(self, Fleet.options(self, task, list(idle) + soon, t))
                if self._track:                       # incremental cache: the list depends on both candidate reads
                    self._read = _Union(r0, self._read)
                ss = set(soon)
                out = list(out) + [o for o in ext if ss.intersection(o.members)]
        return out


class PlusChoose:
    fill = False

    def choose(self, opts, t):
        best = super().choose(opts, t)
        if best is None and self.fill:
            pos = [o for o in opts if o.value > 0]
            if pos:
                best = max(pos, key=lambda o: self.score_of(o, t))
        return best


class GreedyPlus(PlusOptions, PlusChoose, Fleet):
    def __init__(self, world, fill=True, wait=0.0, **kw):
        kw.setdefault('score', 'lam')
        super().__init__(world, 'splitmerge', **kw)
        self.fill, self.wait = bool(fill), float(wait)


class PlusDecoder(PlusOptions, PlusChoose, Decoder):
    """Decoder.options memoises on the idle bodies only; the wait options also depend on busy bodies, so they are
    computed outside that memo (PlusOptions wraps Decoder.options)."""


class ALNSPlus(PlusOptions, ALNSFleet):
    def __init__(self, world, fill=True, wait=0.0, **kw):
        super().__init__(world, **kw)
        self.fill, self.wait = bool(fill), float(wait)

    def _base(self):
        c = self.clone()
        c.__class__ = PlusDecoder
        c.trace = []
        return c

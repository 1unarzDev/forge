"""Morphology graph: inventory units and port matings. This graph, not the compiled model, is the source of truth
for topology; every attach / detach / break edits it and the model is recompiled (forge.sim.topology)."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import numpy as np


@dataclass(frozen=True)
class Mate:
    a: str
    pa: str
    b: str
    pb: str
    roll: int = 0

    def key(self):
        return tuple(sorted([(self.a, self.pa), (self.b, self.pb)]))


def mate_transform(port_a, port_b, roll=0):
    """Pose (R, t) of module b's frame in module a's frame when port_b is latched onto port_a at roll*90 deg."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][roll % 4]
    flip = np.diag([-1.0, 1.0, -1.0])
    rollm = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    R = port_a.R @ flip @ rollm @ port_b.R.T
    return R, np.array(port_a.pos, float) - R @ np.array(port_b.pos, float)


@dataclass
class Morph:
    units: dict = field(default_factory=dict)      # uid -> module type name
    mates: list = field(default_factory=list)

    def add(self, uid, type_, to=None, roll=0):
        """add('b1', 'B300', to=('core', 'x+', 'x-')) : latch new unit's port 'x-' onto core's port 'x+'."""
        assert uid not in self.units, uid
        self.units[uid] = type_
        if to is not None:
            self.attach(to[0], to[1], uid, to[2], roll)
        return self

    def attach(self, a, pa, b, pb, roll=0):
        used = self.used_ports()
        assert (a, pa) not in used and (b, pb) not in used, f'port in use: {(a, pa)} / {(b, pb)}'
        self.mates.append(Mate(a, pa, b, pb, roll))
        return self

    def detach(self, a, b):
        n = len(self.mates)
        self.mates = [m for m in self.mates if {m.a, m.b} != {a, b}]
        assert len(self.mates) < n, f'no mate between {a} and {b}'
        return self

    def used_ports(self):
        return {(m.a, m.pa) for m in self.mates} | {(m.b, m.pb) for m in self.mates}

    def components(self):
        adj = {u: [] for u in self.units}
        for m in self.mates:
            adj[m.a].append(m.b); adj[m.b].append(m.a)
        seen, out = set(), []
        for u in self.units:
            if u in seen:
                continue
            comp, stack = [], [u]
            seen.add(u)
            while stack:
                x = stack.pop(); comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y); stack.append(y)
            out.append(comp)
        return out

    def copy(self):
        return Morph(dict(self.units), list(self.mates))

    def signature(self):
        s = repr((sorted(self.units.items()), sorted(m.key() + (m.roll,) for m in self.mates)))
        return hashlib.sha1(s.encode()).hexdigest()[:12]

    def merged(self, other):
        return Morph({**self.units, **other.units}, self.mates + other.mates)


def chain(prefix, types, root=None, root_port='x+', m=None, first_port='x-', rolls=None):
    """Serial chain helper: each unit's 'x-' latches on the previous unit's 'x+'. Returns (morph, last uid)."""
    m = m or Morph()
    prev, pp = root, root_port
    for i, t in enumerate(types):
        uid = f'{prefix}{i}'
        m.add(uid, t, to=(prev, pp, first_port if i == 0 else 'x-') if prev else None, roll=(rolls or {}).get(i, 0))
        prev, pp = uid, 'x+'
    return m, prev

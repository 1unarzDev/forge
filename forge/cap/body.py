"""Bodies in catalogue v2: a polyomino of base modules (side-by-side merges) with top-face attachments, payload
items, and optional stacked bodies carried on lifters. Mechanics only; no scores."""

from dataclasses import dataclass, field

import numpy as np

from forge.spec.catalog_v2 import ATTACH, BASES, SIDE_MOUNT, SLOTS_BARE_BASE



def _face_mass_delta():
    """kg per face of the active connector class (forge.cap.mech.CONNECTOR) over the catalogue's FACE_M."""
    import sys
    from forge.spec.catalog_v2 import CONNECTORS, FACE_M
    m = sys.modules.get('forge.cap.mech')
    c = CONNECTORS.get(getattr(m, 'CONNECTOR', 'f100_assumed'))
    return 0.0 if c is None else c.face_mass - FACE_M


@dataclass

class Item:
    mass: float                        # kg
    cell: tuple = (0, 0)               # grid cell it rests on (None = centred on the footprint)
    z: float = 0.10                    # CoM height above the deck [m]
    length: float = 0.30               # footprint [m]
    width: float = 0.20
    pos: tuple = None                  # continuous (x, y) in the body frame; overrides `cell` (e.g. a plank end)


@dataclass
class Body:
    """cells: {(i, j): base key}. attach: {(i, j): [attachment keys]}. items: payload. stack: {(i, j): (Body, lift)}
    = a body carried on the lifter at that cell, raised by `lift` metres."""
    cells: dict
    attach: dict = field(default_factory=dict)
    items: list = field(default_factory=list)
    stack: dict = field(default_factory=dict)

    @classmethod
    def row(cls, n, base='Bm312', axis=0):
        return cls({((k, 0) if axis == 0 else (0, k)): base for k in range(n)})

    @classmethod
    def block(cls, nx, ny, base='Bm312'):
        return cls({(i, j): base for i in range(nx) for j in range(ny)})

    # ---- composition
    @property
    def n_bases(self):
        return len(self.cells) + sum(b.n_bases for b, _ in self.stack.values())

    @property
    def n_cores(self):                 # every base is a core
        return self.n_bases

    def base(self, c):
        return BASES[self.cells[c]]

    @property
    def pitch(self):
        return max(BASES[k].pitch for k in self.cells.values())

    def wheel_contacts(self):
        """(x, y) of every ground wheel in the body frame, and its base."""
        out = []
        for (i, j), k in self.cells.items():
            b = BASES[k]
            cx, cy = i * b.pitch, j * b.pitch
            out += [(cx + wx, cy + wy, k) for wx, wy in b.wheels_xy]
        return out

    def masses(self):
        """Point masses (m, x, y, z) of everything the ground wheels carry, stacked bodies included."""
        pts = []
        dm = _face_mass_delta()
        for (i, j), k in self.cells.items():
            b = BASES[k]
            cx, cy = i * b.pitch, j * b.pitch
            pts.append((b.mass + b.n_faces * dm, cx, cy, b.com_z))
            z = b.height
            for a in self.attach.get((i, j), []):
                A = ATTACH[a]
                pts.append((A.mass, cx, cy, z + A.com_z))
                z += A.height
        for it in self.items:
            x, y, zd = self.item_xyz(it)
            pts.append((it.mass, x, y, zd + it.z))
        for c, (sb, lift) in self.stack.items():
            b = BASES[self.cells[c]]
            ox, oy, oz = c[0] * b.pitch, c[1] * b.pitch, self.deck_z(c) + lift
            sc = np.mean([[ci * b.pitch, cj * b.pitch] for ci, cj in sb.cells], axis=0)
            for m, x, y, z in sb.masses():
                pts.append((m, ox + x - sc[0], oy + y - sc[1], oz + z))
        return np.array(pts)

    def centroid(self):
        p = self.pitch
        return np.mean([[i * p, j * p] for i, j in self.cells], axis=0)

    def item_xyz(self, it):
        if it.pos is not None:
            return it.pos[0], it.pos[1], max(self.deck_z(c) for c in self.cells)
        if it.cell is None:
            x, y = self.centroid()
            return x, y, max(self.deck_z(c) for c in self.cells)
        b = BASES[self.cells[it.cell]]
        return it.cell[0] * b.pitch, it.cell[1] * b.pitch, self.deck_z(it.cell)

    def item_pieces(self, it):
        """Split an item resting on several decks into per-cell pieces at the cell centres whose combined CoM is the
        item's (min-norm shares with lift-off, as mech.normal_loads); one piece at the exact position, on the nearest
        cell, if the CoM lies outside the decks it covers. Returns [(cell, mass, x, y, z_deck)]."""
        x, y, zd = self.item_xyz(it)
        lx, ly, _ = self.extent()
        a, b = (it.length, it.width) if lx >= ly else (it.width, it.length)
        p = self.pitch
        cov = [c for c in self.cells if abs(c[0] * p - x) < (a + p) / 2 - 1e-9 and abs(c[1] * p - y) < (b + p) / 2 - 1e-9]
        near = lambda: min(self.cells, key=lambda c: (c[0] * p - x) ** 2 + (c[1] * p - y) ** 2)
        if not cov:
            cov = [near()]
        pts = np.array([[c[0] * p, c[1] * p] for c in cov], float)
        act = np.ones(len(cov), bool)
        w = None
        for _ in range(len(cov)):
            idx = np.flatnonzero(act)
            A = np.vstack([np.ones(len(idx)), pts[idx, 0], pts[idx, 1]])
            sol = A.T @ np.linalg.lstsq(A @ A.T, np.array([1.0, x, y]), rcond=None)[0]
            if np.allclose(A @ sol, [1.0, x, y], atol=1e-6) and (sol >= -1e-9).all():
                w = np.zeros(len(cov))
                w[idx] = np.maximum(sol, 0)
                break
            if len(idx) == 1:
                break
            act[idx[np.argmin(sol)]] = False
        if w is None:
            return [(near(), it.mass, x, y, zd)]
        return [(c, it.mass * wk, c[0] * p, c[1] * p, zd) for c, wk in zip(cov, w) if wk > 1e-6]

    def deck_z(self, c):
        z = BASES[self.cells[c]].height
        for a in self.attach.get(c, []):
            z += ATTACH[a].height
        return z

    @property
    def mass(self):
        return float(self.masses()[:, 0].sum())

    def com(self):
        p = self.masses()
        return (p[:, 1:] * p[:, :1]).sum(0) / p[:, 0].sum()

    def slots(self):
        n = 0
        for c in self.cells:
            atts = [a for a in self.attach.get(c, []) if a not in SIDE_MOUNT]
            if c in self.stack:
                continue
            n += sum(ATTACH[a].slots for a in atts) if atts else SLOTS_BARE_BASE
        return n

    def has(self, key):
        return any(key in v for v in self.attach.values()) or any(sb.has(key) for sb, _ in self.stack.values())

    def extent(self):
        """Bounding box (length along x, width along y, height) in metres."""
        p = self.pitch
        xs = [i for i, _ in self.cells]
        ys = [j for _, j in self.cells]
        h = max(self.deck_z(c) for c in self.cells)
        for c, (sb, lift) in self.stack.items():
            h = max(h, self.deck_z(c) + lift + sb.extent()[2])
        lx, ly = (max(xs) - min(xs) + 1) * p, (max(ys) - min(ys) + 1) * p
        for it in self.items:                       # long items lie along the body's long axis
            _, _, zd = self.item_xyz(it)
            h = max(h, zd + 2 * it.z)
            a, b = (it.length, it.width) if lx >= ly else (it.width, it.length)
            lx, ly = max(lx, a), max(ly, b)
        return (lx, ly, h)

    def connected(self):
        cells = set(self.cells)
        if not cells:
            return False
        seen, todo = set(), [next(iter(cells))]
        while todo:
            i, j = todo.pop()
            if (i, j) in seen:
                continue
            seen.add((i, j))
            todo += [n for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if n in cells]
        return seen == cells

    def n_mated(self):
        """Mated side-face pairs (load paths), stacked bodies' own pairs included."""
        cells = set(self.cells)
        side = sum(((i + 1, j) in cells) + ((i, j + 1) in cells) for i, j in cells)
        return side + sum(1 + sb.n_mated() for sb, _ in self.stack.values())

    def n_dock_ops(self):
        """Dock operations to build it from single bases: a spanning tree of the polyomino (a base docking into a
        corner mates two faces in one operation) plus one per stacked body."""
        return len(self.cells) - 1 + sum(1 + sb.n_dock_ops() for sb, _ in self.stack.values())

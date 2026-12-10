"""Depot: passive rack cradles, rail dock plates and the scene around one or more bodies.

A slot is a place where one part rests with one port presented: `pos` is the port centre, `n` the port's outward
normal (horizontal for a drive-dock or tip pick, +z for a part picked from above).  The cradle is plain fixed
geometry generated from the part's own collision primitives at that pose: a floor under its lowest primitives, two
guide rails with 2.5 mm clearance, and a backstop behind it (four walls for an upright cup).  It has no actuator,
no latch and no sensor.  A rail plate is a hub bolted to the world on a post (catalogue v1: plates on the 100 and
200 mm datum); a body parks on it with an ordinary latch."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import mujoco
from ..compile import Scene, build, SimOptions, T1
from ..morph import Morph
from ..spec import catalog
from .. import env

I4 = (1.0, 0.0, 0.0, 0.0)
DATUM_Z = 0.0998          # height of a datum port of a standing wheeled body in the simulator (catalogue: 0.100)
CLEAR = 0.0025            # lateral clearance of the guide rails [m]
HOODED = ('caster',)   # parts that cannot stand in an open cradle.  The hook is another (AS1 sequence 14), but the hood does not hold it
                       # either (AS2: it rolls over inside, 81 deg): its cradle is an open rack item
DROP = 0.0003             # the floor is this far below the part's nominal underside [m]


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def part_pose(spec, port, pos, n, up=None):
    """World (R, t) of a module whose `port` is at `pos` with outward normal `n`; the port's own up-vector points
    along world z (or along `up` when n is vertical)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    if up is None:
        up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    up = np.asarray(up, float)
    W = np.stack([n, up, np.cross(n, up)], 1)
    p = spec.port(port)
    R = W @ p.R.T
    return R, np.asarray(pos, float) - R @ np.array(p.pos, float)


@dataclass
class Slot:
    name: str
    type: str
    port: str
    pos: tuple
    n: tuple
    uid: str | None = None          # occupant
    up: tuple | None = None
    R: np.ndarray | None = None     # nominal module pose in the cradle
    t: np.ndarray | None = None
    depth: float = 0.1              # extent of the part along the approach axis [m]
    narrow: bool = False            # pedestal narrower than the part, no guide rails (a tracked body's nose flanks its front port)

    @property
    def upright(self):
        return abs(self.n[2]) > 0.9


def _boxes(spec, R, t, cat):
    """World corners (8 x 3) of the bounding box of every collision primitive of a part at pose (R, t), drives at zero."""
    mo = Morph(); mo.add('p', spec.type)
    c = build(Scene(mo, fixed={'p': (t, _quat(R))}, cat=cat, opts=SimOptions(sensors=False)))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    out = []
    for g in range(c.model.ngeom):
        cen, half = c.model.geom_aabb[g, :3], c.model.geom_aabb[g, 3:]
        Rg = d.geom_xmat[g].reshape(3, 3)
        cor = np.array([d.geom_xpos[g] + Rg @ (cen + half * (2 * np.array(s) - 1)) for s in np.ndindex(2, 2, 2)])
        out.append(cor)
    return out


def cradle_xml(slot: Slot, cat, mu=0.3):
    """Fixed cradle geometry (MJCF geoms) for the slot's part type."""
    spec = cat[slot.type]
    R, t = part_pose(spec, slot.port, slot.pos, slot.n, slot.up)
    slot.R, slot.t = R, t
    n = np.asarray(slot.n, float)
    if slot.upright:
        a = np.array([1.0, 0.0, 0.0]) if slot.up is None else np.asarray(slot.up, float)
    else:
        a = -np.array([n[0], n[1], 0.0]); a /= np.linalg.norm(a)        # into the rack
    lvec = np.array([-a[1], a[0], 0.0])
    F = np.stack([a, lvec, [0, 0, 1.0]], 1)                             # slot frame -> world
    origin = np.array([slot.pos[0], slot.pos[1], 0.0])
    loc = []                                                            # extent of every primitive in the slot frame
    for cor in _boxes(spec, R, t, cat):
        cs = (cor - origin) @ F
        loc.append((cs.min(0), cs.max(0)))
    zmin = min(l[0][2] for l in loc)
    slot.depth = float(max(l[1][0] for l in loc) - min(l[0][0] for l in loc))
    sup = [l for l in loc if l[0][2] < zmin + 0.01]                     # the primitives that rest on the floor
    a0, a1 = min(l[0][0] for l in sup), max(l[1][0] for l in sup)
    l0, l1 = min(l[0][1] for l in sup), max(l[1][1] for l in sup)
    ztop = zmin - DROP
    geoms = []
    if slot.narrow:
        l0, l1 = l0 + 0.008, l1 - 0.008

    def box(tag, cen, half, tilt=0.0):
        w = origin + F @ np.array(cen, float)
        q = _quat(F @ np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]]))
        geoms.append(f'<geom name="{slot.name}/{tag}" type="box" pos="{w[0]:.5f} {w[1]:.5f} {w[2]:.5f}" quat="{q[0]:.7f} {q[1]:.7f} {q[2]:.7f} {q[3]:.7f}" '
                     f'size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}" rgba=".3 .33 .38 1" friction="{mu} 0.005 0.0001"/>')
    th = 0.005
    if ztop > 0.004:
        box('floor', ((a0 + a1) / 2, (l0 + l1) / 2, ztop / 2), ((a1 - a0) / 2 + 0.002, (l1 - l0) / 2 + (0 if slot.narrow else CLEAR + 2 * th), ztop / 2))
        if not slot.upright:        # lead-in: a 12 mm ramp that ends flush with the floor and starts 1.5 mm lower
            box('ramp', (a0 - 0.002 - 0.006, (l0 + l1) / 2, ztop - 0.00075 - 0.002), (0.006, (l1 - l0) / 2 + (0 if slot.narrow else CLEAR + 2 * th), 0.002), tilt=-0.125)
    zb = max(ztop, 0.0)
    hr = 0.0125 if not slot.upright else 0.02
    if slot.type in HOODED and not slot.upright:
        # a part that cannot stand on its own (a caster rests on a ball): walls to its full height and a roof
        zmax = max(l[1][2] for l in loc)
        l0, l1 = min(l[0][1] for l in loc), max(l[1][1] for l in loc)
        a0, a1 = min(l[0][0] for l in loc), max(l[1][0] for l in loc)
        hr = (zmax - zb) / 2
        box('roof', ((a0 + a1) / 2 + 0.004, (l0 + l1) / 2, zmax + 0.001 + th), ((a1 - a0) / 2 - 0.004, (l1 - l0) / 2 + CLEAR + 2 * th, th))
    for tag, lc in (('r0', l0 - CLEAR - th), ('r1', l1 + CLEAR + th)):
        if not slot.narrow:
            box(tag, ((a0 + a1) / 2, lc, zb + hr), ((a1 - a0) / 2, th, hr))
    if slot.upright:
        for tag, ac in (('w0', a0 - CLEAR - th), ('w1', a1 + CLEAR + th)):
            box(tag, (ac, (l0 + l1) / 2, zb + hr), (th, (l1 - l0) / 2 + (0 if slot.narrow else CLEAR + 2 * th), hr))
    else:
        a_far = max(l[1][0] for l in loc)                 # behind the whole part, not only its footprint (gripper fingers)
        box('stop', (a_far + 0.001 + th, (l0 + l1) / 2, zb + max(hr, 0.025)), (th, (l1 - l0) / 2 + (0 if slot.narrow else CLEAR + 2 * th), max(hr, 0.025)))
    return ''.join(geoms)


@dataclass
class Depot:
    cat: dict = field(default_factory=catalog)
    opts: SimOptions = T1
    morph: Morph = field(default_factory=Morph)
    poses: dict = field(default_factory=dict)
    fixed: dict = field(default_factory=dict)
    slots: dict = field(default_factory=dict)
    plates: dict = field(default_factory=dict)     # rail plate uid -> (port, pos, n)
    extra: list = field(default_factory=list)
    mount: dict = field(default_factory=dict)      # fixed uid -> True: held by a weld (Scene.mount), so its mate wrenches are real
    ground_mu: float | None = None

    def body(self, morph: Morph, root, pos, yaw=0.0):
        self.morph = self.morph.merged(morph)
        self.poses[root] = (tuple(pos), (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)))
        return self

    def slot(self, name, type_, port, pos, n, uid=None, up=None, narrow=False):
        """A cradle for `type_` presenting `port`; uid = the unit resting in it now (None: empty, for parking)."""
        s = Slot(name, type_, port, tuple(pos), tuple(n), uid, up, narrow=narrow)
        self.slots[name] = s
        if uid is not None:
            self.morph.add(uid, type_)
        return s

    def plate(self, uid, pos, n, port='x-', mount=False):
        """Rail dock plate: a hub bolted to the world with `port` at `pos` facing `n`.  mount=True holds it by a weld
        (Scene.mount) instead of making it part of the world, so that a body parked on it has defined contact forces
        and its plate face is read by the ordinary force/torque sensor.  Off by default: the mount weld of
        forge.sim.compile is anchored at the world origin, and a plate 0.9 m from it droops 16 mm / 1 deg under its
        own weight, outside the latch zone (AS2 core request 1).  Unmounted, Sim.util reads the plate face by statics."""
        R, t = part_pose(self.cat['hubH'], port, pos, n)
        self.morph.add(uid, 'hubH')
        self.fixed[uid] = (tuple(t), tuple(_quat(R)))
        if mount:
            self.mount[uid] = True
        back = np.asarray(pos, float) - 0.16 * np.asarray(n, float)
        self.extra.append(f'<geom name="{uid}/post" type="box" pos="{back[0]:.4f} {back[1]:.4f} {max(pos[2], 0.1) / 2 + 0.03:.4f}" '
                          f'size="0.05 0.05 {max(pos[2], 0.1) / 2 + 0.03:.4f}" rgba=".5 .45 .2 1" contype="0" conaffinity="0"/>')
        # the post is drawn, not simulated: it overlaps the plate hub it carries, and a mounted plate would be pushed
        # off its datum by that overlap (the weld of the mount is what holds the plate)
        self.plates[uid] = (port, tuple(pos), tuple(n))
        return self

    def scene(self):
        world = ''.join(self.extra)
        for s in self.slots.values():
            world += cradle_xml(s, self.cat)
            if s.uid is not None:
                t = s.t + np.array([0, 0, 0.0002])
                self.poses[s.uid] = (tuple(t), tuple(_quat(s.R)))
        return Scene(self.morph, poses=dict(self.poses), fixed=dict(self.fixed), mount=dict(self.mount),
                     env=[env.Ground(mu=self.ground_mu), env.Raw(world=world)], opts=self.opts, cat=self.cat)


def port_height(morph, root='core', port='x+', cat=None, T=1.0):
    """Height at which a standing body carries a horizontal port of its core: the datum the cradles are set to."""
    c = build(Scene(morph, poses={root: ((0, 0, 0.1005), I4)}, env=[env.Ground()], cat=cat))
    from ..episode import Episode
    ep = Episode(c, mujoco.MjData(c.model))
    ep.step(int(T / c.model.opt.timestep))
    return float(ep.d.site_xpos[ep.c.model.site(f'{root}:{port}').id][2])


def ring(k, n_slots, radius=0.9, phase=0.0, centre=(0.0, 0.0)):
    """Port position and inward normal of slot k of n on a circle around `centre` (the body's home)."""
    a = phase + 2 * np.pi * k / n_slots
    return (centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)), (-np.cos(a), -np.sin(a), 0.0)

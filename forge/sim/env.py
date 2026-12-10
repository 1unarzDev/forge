"""Environment and task objects. Each returns MJCF fragments keyed by section; names are prefixed by `name`."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import mujoco
from . import friction as _fr


# Coulomb joints: MuJoCo's frictionloss is a soft constraint and creeps below threshold (60 deg/s at half the
# threshold for a light valve at default impedance, S0 b). This impedance cuts the creep by ~1e4 at no solver cost;
# what was left (2.1 deg/min on a 35 N m valve at 0.9x, V0-3) is cut to 0.43 deg/min by the 4 ms friction reference (S2).
STICK = 'solimpfriction="0.9999 0.9999 0.001" solreffriction="0.004 1"'


def _mu(mu):
    """Declared friction of a surface: the lower of two declared values governs a contact (forge.sim.friction)."""
    return _fr.attr(mu)


@dataclass
class Ground:
    mu: float | None = None
    z: float = 0.0

    def xml(self, o):
        return dict(world=f'<geom name="ground" type="plane" pos="0 0 {self.z}" size="20 20 .1" material="grid"{_mu(self.mu)}/>')


@dataclass
class Step:
    """Box whose near face is at x0 and top at height h (F5)."""
    h: float
    x0: float = 0.6
    length: float = 2.4
    mu: float | None = None

    def xml(self, o):
        return dict(world=f'<geom name="step" type="box" pos="{self.x0 + self.length / 2} 0 {self.h / 2}" '
                          f'size="{self.length / 2} 1 {self.h / 2}" rgba=".6 .55 .5 1"{_mu(self.mu)}/>')


@dataclass
class Slope:
    deg: float
    x0: float = 0.5
    length: float = 3.0
    mu: float | None = None

    def xml(self, o):
        a = math.radians(self.deg)
        cx = self.x0 + (self.length / 2) * math.cos(a) + 0.05 * math.sin(a)
        cz = (self.length / 2) * math.sin(a) - 0.05 * math.cos(a)
        return dict(world=f'<geom name="slope" type="box" pos="{cx} 0 {cz}" euler="0 {-a} 0" '
                          f'size="{self.length / 2} 1 0.05" rgba=".6 .55 .5 1"{_mu(self.mu)}/>')


@dataclass
class Gap:
    """Two platforms with tops at z=0 and a pit of width g starting at x0 (use instead of Ground)."""
    g: float
    x0: float = 0.6
    depth: float = 0.3
    mu: float | None = None

    def xml(self, o):
        d = self.depth
        return dict(world=(f'<geom name="plat0" type="box" pos="{self.x0 - 2} 0 {-d / 2}" size="2 1 {d / 2}" material="grid"{_mu(self.mu)}/>'
                           f'<geom name="plat1" type="box" pos="{self.x0 + self.g + 2} 0 {-d / 2}" size="2 1 {d / 2}" material="grid"{_mu(self.mu)}/>'
                           f'<geom name="pit" type="plane" pos="0 0 {-d}" size="20 20 .1" rgba=".3 .3 .3 1"/>'))


@dataclass
class Box:
    """Free rigid box (payload, debris). `mu` None = declares no friction (the other surface's value applies).
    `crush` [N] marks a fragile object: the largest contact force any one body may put on it; it does not change the
    physics, forge.sim.grasp.GraspMonitor raises the failure flag (checked every physics step)."""
    name: str
    size: tuple
    pos: tuple
    mass: float
    mu: float | None = 0.6
    rgba: str = '.85 .6 .15 1'
    crush: float | None = None
    quat: tuple = (1.0, 0.0, 0.0, 0.0)

    def xml(self, o):
        return dict(world=f'<body name="{self.name}" pos="{" ".join(map(str, self.pos))}" quat="{" ".join(map(str, self.quat))}"><freejoint name="{self.name}/free"/>'
                          f'<geom name="{self.name}/g" type="box" size="{" ".join(str(s / 2) for s in self.size)}" '
                          f'mass="{self.mass}" rgba="{self.rgba}"{_mu(self.mu)}/></body>')


# EN 1154 closer sizes 1-4 (docs/experiments/T0/task_catalog_draft.md F6, [R2]): closing moment at 0-4 deg and the
# largest opening moment between 0 and 60 deg [N m].
EN1154 = {1: (9.0, 26.0), 2: (13.0, 36.0), 3: (18.0, 47.0), 4: (26.0, 62.0)}
ADA_CLOSE_RATE = math.radians(90.0 - 12.0) / 5.0     # rad/s: 90 deg -> 12 deg may not take less than 5 s (ADA 404.2.8.1)


DOOR_POST_R = 0.03
DOOR_POST_OFF = 0.055       # hinge axis to post axis [m]: leaf half thickness 0.02 + post radius + 5 mm


@dataclass
class Door:
    """Hinged door about a vertical axis at `pos`; the leaf extends +y, opens by being pushed towards +x.
    Resistance: Coulomb hinge friction `torque` [N m], viscous `damping` [N m s/rad], and an optional closer:
    closing moment `closer_moment` [N m] at 0 deg rising by `closer` [N m/rad].  Hard stops at 0 and `open_deg`.
    `mass` None = 8 kg per m2 of leaf (a hollow-core leaf).  Door.en1154() builds a door with a standard closer.
    The post stands DOOR_POST_OFF behind the hinge line: the hinge-side edge of the 40 mm leaf sweeps a 20 mm circle
    about the hinge, so the 30 mm post must start beyond it (5 mm clear).  Up to S3E it stood at 40 mm and the leaf's
    own corner ran into it at 43.4 deg, whatever pushed the door."""
    name: str
    pos: tuple
    width: float = 0.8
    height: float = 1.0
    torque: float = 2.0
    closer: float = 0.0
    open_deg: float = 100.0
    damping: float = 0.5
    closer_moment: float = 0.0
    mass: float | None = None
    leaf_mu: float | None = 0.5

    @classmethod
    def en1154(cls, name, pos, size=1, **kw):
        """Door with an EN 1154 closer of the given size: closing moment at 0 deg, rising linearly to 0.9 x the opening
        maximum at 60 deg (shape assumed, T0 F6), viscous damping c = closing moment / ADA closing rate (37 / 66 /
        95 N m s/rad for 10 / 18 / 26 N m)."""
        m0, m60 = EN1154[size]
        kw.setdefault('closer_moment', m0)
        kw.setdefault('closer', (0.9 * m60 - m0) / math.radians(60.0))
        kw.setdefault('damping', m0 / ADA_CLOSE_RATE)
        return cls(name, pos, **kw)

    def closer_torque(self, q):
        """Closing moment of the closer at opening angle q [rad]."""
        return self.closer_moment + self.closer * q

    def xml(self, o):
        w, h = self.width, self.height
        x, y, z = self.pos
        mass = 8 * w * h if self.mass is None else self.mass
        assert self.closer_moment == 0 or self.closer > 0, 'a closer preload needs a closer stiffness'
        ref = f' springref="{-self.closer_moment / self.closer}"' if self.closer_moment else ''
        return dict(world=(f'<body name="{self.name}" pos="{x} {y} {z}">'
                           f'<joint name="{self.name}/hinge" type="hinge" axis="0 0 -1" range="0 {math.radians(self.open_deg)}" '
                           f'frictionloss="{self.torque}" {STICK} stiffness="{self.closer}"{ref} damping="{self.damping}" armature="0.05"/>'
                           f'<geom name="{self.name}/leaf" type="box" pos="0 {w / 2} {h / 2}" size="0.02 {w / 2} {h / 2}" mass="{mass}" rgba=".55 .4 .3 1"{_mu(self.leaf_mu)}/>'
                           f'<geom name="{self.name}/handle" type="capsule" fromto="-0.07 {w - 0.08} {min(0.9, h) * 0.5} -0.07 {w - 0.20} {min(0.9, h) * 0.5}" size="0.012" mass="0.2" rgba=".8 .8 .8 1"/>'
                           f'</body><geom name="{self.name}/post" type="cylinder" pos="{x} {y - DOOR_POST_OFF} {h / 2}" size="{DOOR_POST_R} {h / 2}" rgba=".3 .3 .3 1"/>'),
                    sensor=f'<jointpos name="{self.name}/angle" joint="{self.name}/hinge"/>')


@dataclass
class Valve:
    """Hand wheel with a T-bar handle. Turning needs `torque` [N m] (Coulomb, frictionloss); axis 'z' or 'x'.
    `damping` [N m s/rad] is viscous (T0 F6: 0.05-0.5, assumed) and `inertia` [kg m2] the whole rotating inertia about
    the stem (T0 F6: about 0.01): with both, a 0.5 N m valve hit at 1 rad/s stops within 5 deg."""
    name: str
    pos: tuple
    torque: float = 5.0
    axis: str = 'x'
    bar: float = 0.20
    damping: float = 0.2
    turns: float = 2.0
    inertia: float = 0.01

    def xml(self, o):
        x, y, z = self.pos
        quat = {'x': '0.7071068 0 0.7071068 0', 'z': '1 0 0 0'}[self.axis]     # body z = valve axis
        b = self.bar / 2
        i_geom = 0.5 * 0.2 * 0.02 ** 2 + 0.2 * (self.bar + 0.024) ** 2 / 12          # hub + bar about the stem
        arm = max(self.inertia - i_geom, 1e-3)
        return dict(world=(f'<body name="{self.name}" pos="{x} {y} {z}" quat="{quat}">'
                           f'<joint name="{self.name}/stem" type="hinge" axis="0 0 1" frictionloss="{self.torque}" {STICK} '
                           f'damping="{self.damping}" armature="{arm:.6g}" range="{-self.turns * 2 * math.pi} {self.turns * 2 * math.pi}"/>'
                           f'<geom name="{self.name}/hub" type="cylinder" size="0.02 0.015" mass="0.2" rgba=".7 .1 .1 1"/>'
                           f'<geom name="{self.name}/bar" type="capsule" fromto="0 {-b} 0 0 {b} 0" size="0.012" mass="0.2" rgba=".7 .1 .1 1"{_mu(0.6)}/>'
                           f'</body>'),
                    sensor=f'<jointpos name="{self.name}/angle" joint="{self.name}/stem"/>')


@dataclass
class Drawer:
    """Drawer sliding along -x out of a fixed carcass at `pos` (front face at pos). Pull force = `force` [N] Coulomb,
    plus viscous `damping` [N s/m] (T0 F6: 5-20, assumed).  No added inertia: the moving mass is `mass` + the pull."""
    name: str
    pos: tuple
    force: float = 10.0
    travel: float = 0.3
    mass: float = 1.0
    damping: float = 10.0
    pull_mu: float = 0.8        # friction of the pull handle (0: a pusher gets no vertical load from it)

    def xml(self, o):
        x, y, z = self.pos
        return dict(world=(f'<geom name="{self.name}/carcass" type="box" pos="{x + 0.22} {y} {z + 0.09}" size="0.2 0.2 0.01" rgba=".4 .3 .25 1"/>'
                           f'<body name="{self.name}" pos="{x} {y} {z}">'
                           f'<joint name="{self.name}/slide" type="slide" axis="-1 0 0" range="0 {self.travel}" frictionloss="{self.force}" {STICK} damping="{self.damping}"/>'
                           f'<geom name="{self.name}/front" type="box" pos="0 0 0" size="0.01 0.18 0.07" mass="{self.mass * 0.4}" rgba=".6 .45 .3 1"/>'
                           f'<geom name="{self.name}/tray" type="box" pos="0.2 0 -0.06" size="0.19 0.17 0.006" mass="{self.mass * 0.6}" rgba=".6 .45 .3 1"/>'
                           f'<geom name="{self.name}/pull" type="capsule" fromto="-0.06 -0.06 0 -0.06 0.06 0" size="0.01" mass="0.05" rgba=".8 .8 .8 1"{_mu(self.pull_mu)}/>'
                           f'<geom type="capsule" fromto="-0.06 -0.06 0 0 -0.06 0" size="0.006" mass="0.01" rgba=".8 .8 .8 1"/>'
                           f'<geom type="capsule" fromto="-0.06 0.06 0 0 0.06 0" size="0.006" mass="0.01" rgba=".8 .8 .8 1"/>'
                           f'</body>'),
                    sensor=f'<jointpos name="{self.name}/pos" joint="{self.name}/slide"/>')


@dataclass
class Rack:
    """Passive parts rack: a shelf at height z_top with shallow cradle rails; parts rest on it under gravity."""
    name: str
    pos: tuple
    size: tuple = (0.5, 0.2)
    z_top: float = 0.10
    sockets: tuple = ()          # (x, y) of upright cups for beams (4 posts, 1 mm clearance on a 37 mm tube)
    rails: bool = True

    def xml(self, o):
        x, y, _ = self.pos
        lx, ly = self.size
        shelf = f'<geom name="{self.name}/shelf" type="box" pos="{x} {y} {self.z_top / 2}" size="{lx / 2} {ly / 2} {self.z_top / 2}" rgba=".35 .4 .45 1"{_mu(0.8)}/>'
        w = shelf
        for i, (sx, sy) in enumerate(self.sockets):
            for k, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
                w += (f'<geom name="{self.name}/cup{i}_{k}" type="box" pos="{sx + 0.0245 * dx} {sy + 0.0245 * dy} {self.z_top + 0.075}" '
                      f'size="0.005 0.005 0.075" rgba=".3 .3 .3 1"{_mu(0.2)}/>')
        if not self.rails:
            return dict(world=w)
        return dict(world=(shelf
                           + f'<geom name="{self.name}/r0" type="box" pos="{x} {y - 0.035} {self.z_top + 0.006}" size="{lx / 2} 0.006 0.006" rgba=".3 .3 .3 1"/>'
                           f'<geom name="{self.name}/r1" type="box" pos="{x} {y + 0.035} {self.z_top + 0.006}" size="{lx / 2} 0.006 0.006" rgba=".3 .3 .3 1"/>'))


@dataclass
class Wall:
    name: str
    pos: tuple
    size: tuple

    def xml(self, o):
        return dict(world=f'<geom name="{self.name}" type="box" pos="{" ".join(map(str, self.pos))}" '
                          f'size="{" ".join(str(s / 2) for s in self.size)}" rgba=".5 .5 .55 1"/>')


@dataclass
class Raw:
    world: str = ''
    sensor: str = ''
    equality: str = ''
    actuator: str = ''

    def xml(self, o):
        return {k: v for k, v in self.__dict__.items() if v}

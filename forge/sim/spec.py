"""Module specifications: the single geometric/physical source for every tier.

Numbers come from forge.analytic.params (P3 catalogue); this file adds only what a 3D tier needs and the analytic
tier does not have: port poses, collision primitives, joint axes, part mass splits.

Conventions (P3 s1): SI units. Module frame at the geometric centre, +x proximal->distal, z up at rest.
A port frame has x pointing OUT of the module; `up` fixes roll 0. Two ports mate with x axes opposed and a
relative roll of k*90 deg. A module is a set of rigid parts; part 0 is the proximal part, drive i moves part i+1
relative to part 0. All part frames coincide with the module frame at zero drive position."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
import numpy as np
from forge.analytic.params import P3, MASS, Params, PARAMS_V0, PARAMS_V1, CATALOG_VERSION

DEFAULT = None         # 'v0' | 'v1' overrides FORGE_CATALOG for catalog() / latch / break defaults (tests pin it)


def default_version():
    """Catalogue version the simulator uses when none is passed: forge.sim.spec.DEFAULT, else FORGE_CATALOG."""
    return DEFAULT or CATALOG_VERSION

# Unpowered W-wheel: friction of the gear train and cogging of the motor, felt at the output shaft (S3, AS1 request 6).
# ASSUMED: 2 % of stall torque (7.3 N m -> 0.146 N m).  The XM540-W150 data sheet gives no back-drive torque; its
# 152.3:1 spur train is back-drivable by hand with a perceptible drag, and 1-3 % of stall is the usual range for
# gear trains of this ratio.  It is a Coulomb torque on the axle at all times (driven or not): a carried wheel no
# longer spins freely about its axle, and a driven wheel loses 2 % of its torque.
# In the default catalogue (v0 and v1) since sim-v1.0 (S3E, D0030): every W-wheel drive carries it as joint
# frictionloss.  `with_wheel_backdrive(cat, frac)` returns a catalogue with another value (frac=0: the free axle of
# S2 and before).
WHEEL_BACKDRIVE = 0.02


def with_wheel_backdrive(cat=None, frac=WHEEL_BACKDRIVE):
    """Copy of catalogue `cat` (default: the default catalogue) whose W-wheel drives carry the back-drive friction
    frac x stall torque as joint frictionloss."""
    from dataclasses import replace
    cat = dict(catalog() if cat is None else cat)
    for k, sp in cat.items():
        if getattr(sp, 'family', None) == 'W-wheel':
            cat[k] = replace(sp, drives=tuple(replace(dr, frictionloss=frac * dr.peak) for dr in sp.drives))
    return cat


SHRINK = 0.0015        # collision primitives are this much smaller than the envelope, so lattice neighbours do not touch
V_BUS = 24.0


@dataclass(frozen=True)
class Port:
    name: str
    pos: tuple
    out: tuple                 # outward unit normal
    part: int = 0
    bend: float | None = None  # bending rating override [N m] (K-wrist, J-L twist); None -> Params.CONN_M
    kind: str = 'F100'         # 'F100' active face | 'blank' passive handling face (no latch, no bus; v1)

    @property
    def up(self):
        return (1.0, 0.0, 0.0) if abs(self.out[2]) > 0.9 else (0.0, 0.0, 1.0)

    @property
    def R(self):
        n, u = np.array(self.out, float), np.array(self.up, float)
        return np.stack([n, u, np.cross(n, u)], 1)


@dataclass(frozen=True)
class Shape:
    kind: str                  # box | cylinder | capsule | sphere
    size: tuple                # MuJoCo half-sizes
    pos: tuple = (0.0, 0.0, 0.0)
    axis: str = 'z'            # long axis of cylinder / capsule
    part: int = 0
    mass: float = 0.0          # this shape's share of the module mass [kg]
    mu: float | None = None    # sliding friction override
    tag: str = ''              # 'roller' -> excluded from robot-internal collision; 'skid' -> its friction wins


@dataclass(frozen=True)
class Drive:
    kind: str                  # hinge | slide
    axis: tuple
    lo: float
    hi: float
    peak: float                # stall torque [N m] or force [N]
    w0: float                  # no-load speed [rad/s] or [m/s]
    cont: float = 0.0          # continuous rating (thermal state trips above it); 0 = not modelled
    mode: str = 'pos'          # pos | vel | force   (control input of the actuator)
    anchor: tuple = (0.0, 0.0, 0.0)
    armature: float = 0.0
    frictionloss: float = 0.0
    mirror: int = -1           # index of a drive this one is slaved to (gripper fingers)
    # ---- catalogue v1 additions (defaults reproduce the v0 behaviour exactly)
    radius: float = 0.0        # rolling radius of a wheel / track roller [m]
    ratio: float = 1.0         # q_this = ratio * q_mirror (rollers of different radius share one belt speed)
    tau_th: float = 0.0        # winding thermal time constant [s]; 0 -> SimOptions.thermal_tc
    duty20: float = 0.0        # short-duty (20 s from cold) rating; 0 -> peak
    spring: float = 0.0        # series-elastic stiffness [N m/rad], lumped into the position loop (J-H)
    sat: float = 0.0           # actuator force clamp [N or N m]; 0 -> none (the voltage limit only)
    kp: float = 0.0            # position gain override; 0 -> SimOptions.kp_per_peak * peak
    stiffness: float = 0.0     # passive joint spring
    damping: float = 0.0       # passive joint damping (added to the mode's own)
    lock: bool = False         # frictionloss is a self-locking screw: stick impedance on the joint
    bearing: tuple | None = None   # site on the moving part where the joint reaction is sensed (L-lin rod bearing)
    # ---- electrical data of the catalogue actuation (S2; read by forge.sim.power). They describe the MODULE and sit
    # on its master drive; a slaved drive (mirror >= 0: second finger, track rollers) carries peak_w 0.
    peak_w: float = 0.0        # peak electrical power [W]; 0 = not given (or a slaved / passive drive)
    native_v: float = 0.0      # motor voltage [V]; 0 = not given
    backdrivable: bool = True  # False = self-locking: holds with power off


@dataclass(frozen=True)
class ModuleSpec:
    type: str
    mass: float
    shapes: tuple
    ports: tuple
    drives: tuple = ()
    family: str = ''
    camera: bool = False
    v: int = 0                 # catalogue version the spec was built from (1 -> v1 dock rules apply to its mates)
    inertial: tuple = ()       # ((part, mass, com, diaginertia), ...): explicit inertia; parts not listed use geoms
    envelope: tuple = ()
    limits: tuple = ()         # ((name, value), ...) module limits checked by forge.sim.limits

    def port(self, name):
        return next(p for p in self.ports if p.name == name)

    def part_mass(self, k):
        return sum(s.mass for s in self.shapes if s.part == k)

    @property
    def nparts(self):
        return 1 + len(self.drives)


@dataclass(frozen=True)
class LatchSpec:
    """F-100 latch behaviour. Capture zone is P3 s2.1 (SINGO figures); the draw-in numbers are ASSUMED design values
    (M0 review: capture-then-draw-in at 30-40 N) and are swept in the readiness tests."""
    cap_lat: float = 0.005      # m, lateral acceptance
    cap_gap: float = 0.006      # m, axial gap acceptance
    cap_ang: float = math.radians(5.0)
    cap_speed: float = 0.05     # m/s, max relative speed at capture
    draw_force: float = 40.0    # N, hook draw-in force cap
    draw_torque: float = 1.5    # N m, alignment torque cap from the tapers
    draw_hz: float = 8.0        # tracking bandwidth of the draw-in stage while it is not force-limited
    t_draw: float = 0.8         # s, cam closure time from capture to faces together
    draw_ti: float = 0.1        # s, integral time of the draw-in stage (carries gravity and servo load)
    draw_zeta: float = 1.0
    seat_lat: float = 0.0005    # m, residual at which the hooks lock and the connection becomes rigid
    seat_ang: float = math.radians(0.3)
    seat_speed: float = 0.005   # m/s
    t_latch: float = 2.0        # s, time budget; no seat by then = failed latch
    release_util: float = 0.25  # a face may be released only below this utilisation (load-limited release)
    break_tau: float = 0.02     # low-pass on the wrench the break rule judges [s]


@dataclass(frozen=True)
class DockLatch:
    """F-100 latch of catalogue v1 (forge.spec.catalog_v1.DockSpec): capture, then a force-limited spring-damper
    draw-in, rigid only when seated.  Every number is read from the catalogue by dock_latch(); the two values the
    catalogue does not give are marked."""
    cap_lat: float = 0.005
    cap_gap: float = 0.006
    cap_ang: float = math.radians(5.0)
    cap_speed: float = 0.05     # m/s relative speed at capture (carried over from v0; not in DockSpec)
    draw_force: float = 35.0    # N, cap of the saturating spring-damper
    stroke: float = 0.006       # m
    k: float = 35000.0          # N/m before saturation
    zeta: float = 1.0
    hook_arm: float = 0.028     # m, half the hook square: aligning torque <= draw_force * hook_arm (derived)
    seat_lat: float = 0.0005
    seat_ang: float = math.radians(0.5)
    seat_speed: float = 0.005   # m/s (carried over from v0; not in DockSpec)
    t_capture: float = 0.5
    t_draw: float = 1.5
    work_max: float = 0.21      # J = draw_force * stroke: all the cam can deliver
    release_util: float = 0.5
    break_tau: float = 0.030

    @property
    def t_latch(self):
        return self.t_capture + self.t_draw


def dock_latch():
    from forge.spec.catalog_v1 import CATALOG
    d = CATALOG.dock
    return DockLatch(d.tol_lateral, d.tol_axial, math.radians(d.tol_angle_deg), 0.05, d.drawin_force, d.drawin_stroke,
                     d.drawin_k, d.drawin_damping, d.hook_square / 2, d.seated_tol, math.radians(d.seated_tol_deg),
                     0.005, d.t_capture, d.t_drawin, d.drawin_work, d.release_max_util, d.break_filter_s)


def latch_spec(v=None):
    """Latch / release / break parameters of a catalogue version (None -> default_version())."""
    v = default_version() if v is None else ('v1' if v in (1, 'v1') else 'v0')
    return dock_latch() if v == 'v1' else LatchSpec()


H = 0.05                       # half lattice pitch
_FACES = {'x+': (1, 0, 0), 'x-': (-1, 0, 0), 'y+': (0, 1, 0), 'y-': (0, -1, 0), 'z+': (0, 0, 1), 'z-': (0, 0, -1)}


def _cube_ports(names, part_of=None, bend=None):
    part_of = part_of or {}
    return tuple(Port(n, tuple(H * np.array(_FACES[n], float)), tuple(map(float, _FACES[n])), part_of.get(n, 0), bend)
                 for n in names)


def _cube(mass, part=0, x0=-H, x1=H):
    hx = (x1 - x0) / 2 - SHRINK
    return Shape('box', (hx, H - SHRINK, H - SHRINK), ((x0 + x1) / 2, 0, 0), part=part, mass=mass)


def joint_module(type_, mass, axis, peak, w0, cont, lo, hi, family):
    return ModuleSpec(type_, mass, (_cube(mass / 2, 0, -H, 0), _cube(mass / 2, 1, 0, H)),
                      _cube_ports(('x-', 'x+'), {'x+': 1}),
                      (Drive('hinge', axis, lo, hi, peak, w0, cont, armature=0.002 * peak),), family)


def beam(L, P: Params = None, type_=None):
    P = _params(P)
    if getattr(P, 'VERSION', 'v0') == 'v1':
        return _beam_v1(L, P, type_)
    r = 0.02
    return ModuleSpec(type_ or f'B{round(L * 1000)}', P.beam_m(L),
                      (Shape('capsule', (r - SHRINK, max(L / 2 - r, 1e-3)), axis='x', mass=P.beam_m(L)),),
                      (Port('x-', (-L / 2, 0, 0), (-1.0, 0, 0)), Port('x+', (L / 2, 0, 0), (1.0, 0, 0))), family='S-beam')


def _params(P):
    return (PARAMS_V1 if default_version() == 'v1' else PARAMS_V0) if P is None else P


def catalog(P: Params = None, mass: dict | None = None, track_model='rollers', n_rollers=5) -> dict:
    """All module types as ModuleSpec, keyed by the names of forge.analytic.params.TYPES (plus JH3).
    `P` is any object with the attribute names of forge.analytic.params.Params and `mass` a type->kg dict.
    P is None -> the default catalogue version (FORGE_CATALOG, or forge.sim.spec.DEFAULT).  A P whose VERSION is
    'v1' compiles catalogue v1: geometry, ports, CoM and inertia from forge.spec.catalog_v1.CATALOG, scalar limits
    from P, masses from `mass` (default P.mass_table + the v1 types the analytic tier does not enumerate)."""
    if P is None and mass is None:
        return dict(_default_catalog(default_version(), track_model, n_rollers))
    P = _params(P)
    if getattr(P, 'VERSION', 'v0') == 'v1':
        return _catalog_v1(P, mass, track_model, n_rollers)
    M = dict((P.mass_table if hasattr(P, 'mass_table') else MASS) if mass is None else mass)
    C = {}
    six = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')
    C['core'] = ModuleSpec('core', M['core'], (_cube(M['core']),), _cube_ports(six), family='X-core', camera=True)
    for k in ('packE', 'packP'):
        C[k] = ModuleSpec(k, M[k], (_cube(M[k]),), _cube_ports(('x-', 'x+', 'z+')), family='P-pack')
    for k, m in (('hubH', M['hubH']), ('hubB', M['hubB'])):
        C[k] = ModuleSpec(k, m, (_cube(m),), _cube_ports(six), family='S-hub')
    rng = math.radians(100)
    for r in (16, 9, 3):
        pk, ct, w0 = P.jh(r)
        C[f'JH{r}'] = joint_module(f'JH{r}', M['JH16'], (0, 1, 0), pk, w0, ct, -rng, rng, 'J-H')
    C['JLb'] = joint_module('JLb', M['JLb'], (0, 1, 0), P.JL_PK, P.JL_W0, P.JL_CT, -rng, rng, 'J-L')
    C['JLt'] = joint_module('JLt', M['JLt'], (1, 0, 0), P.JL_PK, P.JL_W0, P.JL_CT, -math.pi, math.pi, 'J-L')
    # linear actuator: 60x60 body, 200 mm port to port retracted, rod 0.35 kg
    C['lin'] = ModuleSpec('lin', M['lin'],
                          (Shape('box', (0.085, 0.03 - SHRINK, 0.03 - SHRINK), (-0.015, 0, 0), mass=M['lin'] - 0.35),
                           Shape('cylinder', (0.012, 0.09), (0.01, 0, 0), 'x', part=1, mass=0.35)),
                          (Port('x-', (-0.10, 0, 0), (-1.0, 0, 0)), Port('x+', (0.10, 0, 0), (1.0, 0, 0), part=1)),
                          (Drive('slide', (1, 0, 0), 0.0, P.LIN_STROKE, P.LIN_F, P.LIN_V0, armature=2.0),), 'L-lin')
    for L in (0.1, 0.2, 0.3, 0.4):
        b = beam(L, P)
        C[b.type] = b
    # wheel: axle along module x, port inboard (x-)
    C['wheel'] = ModuleSpec('wheel', M['wheel'],
                            (Shape('box', (0.008, 0.02, 0.02), (-0.022, 0, 0), mass=0.15),
                             Shape('cylinder', (P.WHEEL_R, 0.03 - SHRINK), (0.0, 0, 0), 'x', part=1, mass=M['wheel'] - 0.15,
                                   mu=P.MU_TRACTION)),
                            (Port('x-', (-0.03, 0, 0), (-1.0, 0, 0)),),
                            (Drive('hinge', (1, 0, 0), 0, 0, P.WHEEL_PK, P.WHEEL_W0, mode='vel', armature=0.002,
                                   frictionloss=WHEEL_BACKDRIVE * P.WHEEL_PK, radius=P.WHEEL_R),), 'W-wheel')
    C['track'] = track(P, track_model, n_rollers, M)
    # gripper: base + two mirrored fingers sliding along y; control = grip force [N]
    jaw = 0.053
    pad = dict(kind='box', size=(0.045, 0.006, 0.02))
    C['grip'] = ModuleSpec('grip', M['grip'],
                           (Shape('box', (0.03 - SHRINK, H - SHRINK, H - SHRINK), (-0.045, 0, 0), mass=M['grip'] - 0.12),
                            Shape(pos=(0.03, jaw + 0.006, 0), part=1, mass=0.06, mu=0.5, **pad),
                            Shape(pos=(0.03, -jaw - 0.006, 0), part=2, mass=0.06, mu=0.5, **pad)),
                           (Port('x-', (-0.075, 0, 0), (-1.0, 0, 0)),),
                           (Drive('slide', (0, -1, 0), 0.0, jaw, P.GRIP_F, 0.0375, mode='force', armature=0.5),
                            Drive('slide', (0, 1, 0), 0.0, jaw, P.GRIP_F, 0.0375, mode='force', armature=0.5, mirror=0)),
                           'G-grip')
    g = C['grip']
    C['gripS'] = ModuleSpec('gripS', M['gripS'], tuple(Shape(s.kind, s.size, s.pos, s.axis, s.part, s.mass,
                            1.2 if s.part else None) for s in g.shapes), g.ports,
                            tuple(Drive(d.kind, d.axis, d.lo, d.hi, 25.0, d.w0, mode='force', armature=0.5, mirror=d.mirror)
                                  for d in g.drives), 'G-grip')
    C['wrist'] = ModuleSpec('wrist', M['wrist'], (_cube(M['wrist']),),
                            _cube_ports(('x-', 'x+'), bend=P.WRIST_M), family='K-wrist')
    C['cam'] = ModuleSpec('cam', M['cam'], (Shape('box', (0.03 - SHRINK, H - SHRINK, H - SHRINK), mass=M['cam']),),
                          (Port('x-', (-0.03, 0, 0), (-1.0, 0, 0)),), family='V-sense', camera=True)
    C['foot'] = ModuleSpec('foot', M['foot'], (Shape('cylinder', (0.04, 0.025 - SHRINK), axis='x', mass=M['foot'],
                           mu=P.MU_FOOT),), (Port('x-', (-0.025, 0, 0), (-1.0, 0, 0)),), family='E-term')
    C['hook'] = ModuleSpec('hook', M['hook'], (Shape('box', (0.03, 0.01, 0.01), mass=0.07),
                           Shape('box', (0.008, 0.01, 0.03), (0.022, 0, -0.03), mass=0.05)),
                           (Port('x-', (-0.03, 0, 0), (-1.0, 0, 0)),), family='E-term')
    C['fork'] = ModuleSpec('fork', M['fork'], (Shape('box', (0.01, 0.07, 0.02), (-0.115, 0, 0), mass=0.11),
                           Shape('box', (0.125, 0.008, 0.006), (0.0, 0.06, -0.012), mass=0.12),
                           Shape('box', (0.125, 0.008, 0.006), (0.0, -0.06, -0.012), mass=0.12)),
                           (Port('x-', (-0.125, 0, 0), (-1.0, 0, 0)),), family='E-term')
    C['blade'] = ModuleSpec('blade', M['blade'], (Shape('box', (0.004, 0.15, 0.075), mass=M['blade']),),
                            (Port('x-', (-0.004, 0, 0), (-1.0, 0, 0)),), family='E-term')
    return C


@lru_cache(maxsize=16)
def _default_catalog(version, track_model, n_rollers):
    P = PARAMS_V1 if version == 'v1' else PARAMS_V0
    return catalog(P, dict(P.mass_table) if version == 'v0' else None, track_model, n_rollers)


def track(P: Params = P3, model='rollers', n=5, M=MASS):
    """T-track 300 x 80 x 100, ports: inboard side (y-) and top (z+).
    'rollers': n driven rollers of radius 50 mm, sharing the 150 N / 0.25 m/s force-speed line.
    'skid': one rounded skid, no drive in the model (thrust is applied by forge.sim.env.SkidDrive)."""
    ports = (Port('y-', (0, -0.04, 0), (0, -1.0, 0)), Port('z+', (0, 0, 0.05), (0, 0, 1.0)))
    r, hw = 0.05, 0.04 - SHRINK
    if model == 'skid':
        shapes = (Shape('capsule', (r, 0.10), axis='x', mass=M['track'] / 2, mu=0.02, pos=(0, 0.02, 0), tag='skid'),
                  Shape('capsule', (r, 0.10), axis='x', mass=M['track'] / 2, mu=0.02, pos=(0, -0.02, 0), tag='skid'))
        return ModuleSpec('track', M['track'], shapes, ports, family='T-track')
    xs = np.linspace(-0.10, 0.10, n)
    m_roll = 0.6 / n
    shapes = [Shape('box', (0.10, hw, 0.03), mass=M['track'] - 0.6)]
    drives = []
    for i, x in enumerate(xs):
        shapes.append(Shape('cylinder', (r, hw), (float(x), 0, 0), 'y', part=i + 1, mass=m_roll, mu=P.MU_TRACK, tag='roller'))
        drives.append(Drive('hinge', (0, 1, 0), 0, 0, P.TRACK_F * r / n, P.TRACK_V / r, mode='vel',
                            anchor=(float(x), 0, 0), armature=0.001, mirror=0 if i else -1, radius=r))
    return ModuleSpec('track', M['track'], tuple(shapes), ports, tuple(drives), 'T-track')


def weight(m, half=0.03, type_=None):
    """Test weight with one port: a point-like payload for acceptance tests (not an inventory item)."""
    return ModuleSpec(type_ or f'W{m:g}', m, (Shape('box', (half, half, half), mass=m),),
                      (Port('x-', (-half, 0, 0), (-1.0, 0, 0)),), family='test')


# ================================================================================================ catalogue v1
# Geometry, ports, CoM and inertia come from forge.spec.catalog_v1.CATALOG.variant(type); scalar limits from the
# Params object (so the analytic sensitivity objects compile too); what a 3D tier needs and the catalogue does not
# give (collision primitives, the split of a module into rigid parts) is defined here and nowhere else.
LIN_LOCK_FRAC = 1.0     # self-locking screw: Coulomb force on the slide = static_hold x this
LIN_ARMATURE = 500.0    # kg reflected screw + rotor inertia (assumed; also keeps the clamped drive from chattering at 2 ms)


def _box_i(m, e):
    x, y, z = e
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def _v1_ports(var, bend=None):
    return tuple(Port(p.name, tuple(map(float, p.pos)), tuple(map(float, p.out)), p.part, bend, p.kind) for p in var.ports)


def _plate(x, part=0, axis='x', pos=None):
    """Thin collision plate of a 100 mm F-100 face (the face stands proud of a slender module)."""
    t, hh = 0.004, H - SHRINK
    size = {'x': (t, hh, hh), 'y': (hh, t, hh), 'z': (hh, hh, t)}[axis]
    return Shape('box', size, pos if pos is not None else (x, 0.0, 0.0), part=part)


def _masses(shapes, part_mass):
    """Give the first shape of every part that part's mass (informative when the part has an explicit inertial)."""
    out, seen = [], set()
    for s_ in shapes:
        m = 0.0 if s_.part in seen else part_mass[s_.part]
        seen.add(s_.part)
        out.append(replace(s_, mass=m))
    return tuple(out)


def _single(var, m, shapes, family=None, bend=None, **kw):
    k = m / var.mass
    return ModuleSpec(var.key, m, _masses(shapes, {0: m}), _v1_ports(var, bend), (), family or var.family, v=1,
                      inertial=((0, m, tuple(var.com), tuple(k * i for i in var.inertia)),), envelope=tuple(var.envelope),
                      **kw)


def _beam_v1(L, P, type_=None):
    from forge.spec import catalog_v1 as C1
    r, m = 0.02, P.beam_m(L)
    shapes = (Shape('capsule', (r - SHRINK, max(L / 2 - r, 1e-3)), axis='x', mass=m),
              _plate(-(L / 2 - 0.004 - SHRINK)), _plate(L / 2 - 0.004 - SHRINK))
    return ModuleSpec(type_ or f'B{round(L * 1000)}', m, shapes,
                      (Port('x-', (-L / 2, 0.0, 0.0), (-1.0, 0.0, 0.0)), Port('x+', (L / 2, 0.0, 0.0), (1.0, 0.0, 0.0))),
                      family='S-beam', v=1, inertial=((0, m, (0.0, 0.0, 0.0), _box_i(m, (L, 0.06, 0.06))),),
                      envelope=(L, 0.04, 0.04))


def _joint_v1(var, m, axis, peak, w0, cont, duty20, tau, lo, hi, spring=0.0, bend=None, free=False):
    """Two half bodies about the joint axis at the module centre.  The halves' box inertias sum to the catalogue's
    uniform-solid tensor exactly."""
    hx = var.envelope[0] / 2
    half = lambda part, x0, x1: Shape('box', ((x1 - x0) / 2 - SHRINK, H - SHRINK, H - SHRINK), ((x0 + x1) / 2, 0, 0),
                                      part=part, mass=m / 2)
    ib = _box_i(m / 2, (hx, var.envelope[1], var.envelope[2]))
    if free:
        drv = Drive('hinge', axis, lo, hi, 0.0, 0.0, mode='free', armature=0.001)
    else:
        drv = Drive('hinge', axis, lo, hi, peak, w0, cont, armature=0.002 * peak, tau_th=tau, duty20=duty20,
                    spring=spring)
    return ModuleSpec(var.key, m, (half(0, -hx, 0.0), half(1, 0.0, hx)), _v1_ports(var, bend), (drv,), var.family, v=1,
                      inertial=((0, m / 2, (-hx / 2, 0.0, 0.0), ib), (1, m / 2, (hx / 2, 0.0, 0.0), ib)),
                      envelope=tuple(var.envelope), limits=tuple((n, v_) for n, v_, *_ in var.limits))


def _track_v1(var, m, P, model, n_road, mirrored=False):
    """T-track v1: 300 x 80 x 150, raised nose (front idler axle on the 100 mm datum), 50 mm belly clearance.
    Roller-array belt: n_road road rollers (r 30 mm) on the ground run, one intermediate and one nose idler on the
    rising run; all share one belt speed and the 150 N / 0.25 m/s line.  `mirrored` builds the right-hand unit
    (inboard port on y+), which the catalogue does not have (see S1 REPORT)."""
    sy = -1.0 if mirrored else 1.0
    ports = tuple(Port(p.name if not mirrored else {'y-': 'y+'}.get(p.name, p.name),
                       (p.pos[0], sy * p.pos[1], p.pos[2]), (p.out[0], sy * p.out[1], p.out[2]), p.part, None, p.kind)
                  for p in var.ports)
    hw, z0 = 0.04 - SHRINK, -var.envelope[2] / 2            # ground plane in the module frame
    key = var.key + ('R' if mirrored else '')
    com = np.array(var.com, float)
    if model == 'skid':
        shapes = tuple(Shape('capsule', (0.03, 0.12), axis='x', mass=m / 2, mu=0.02, pos=(0, y, z0 + 0.03), tag='skid')
                       for y in (0.02, -0.02))
        return ModuleSpec(key, m, shapes, ports, family='T-track', v=1, envelope=tuple(var.envelope))
    rr = 0.03
    xs = np.linspace(-0.12, 0.04, n_road)
    rol = [(float(x), z0 + rr, rr) for x in xs]
    nose = (0.11, z0 + P.TRACK_NOSE, 0.04)
    rol += [((rol[-1][0] + nose[0]) / 2, (rol[-1][1] + nose[1]) / 2, (rr + nose[2]) / 2), nose]
    n = len(rol)
    m_roll = 0.6 / n
    shapes = [Shape('box', (0.115, hw, 0.04), (-0.01, 0, 0.02), mass=m - 0.6)]
    drives = []
    for i, (x, z, r) in enumerate(rol):
        shapes.append(Shape('cylinder', (r, hw), (x, 0, z), 'y', part=i + 1, mass=m_roll, mu=P.MU_TRACK, tag='roller'))
        # thermal: the unit's continuous force shared by its rollers; the catalogue gives the track no time constant,
        # so the winding constant of the other drives (TAU_TH) is assumed (S2, critic F1)
        drives.append(Drive('hinge', (0, 1, 0), 0, 0, P.TRACK_F * r / n, P.TRACK_V / r, P.TRACK_CT * r / n, mode='vel',
                            anchor=(x, 0, z), armature=0.001, mirror=0 if i else -1, radius=r, ratio=rol[0][2] / r,
                            tau_th=P.TAU_TH))
    m_h = m - 0.6
    c_h = (m * com - m_roll * np.array([[x, 0, z] for x, z, r in rol]).sum(0)) / m_h
    return ModuleSpec(key, m, tuple(shapes), ports, tuple(drives), 'T-track', v=1,
                      inertial=((0, m_h, tuple(c_h), tuple(m_h / var.mass * i for i in var.inertia)),),
                      envelope=tuple(var.envelope))


def _catalog_v1(P, mass=None, track_model='rollers', n_rollers=5):
    from forge.spec import catalog_v1 as C1
    CAT = C1.CATALOG
    M = C1.masses(P.FACE_M)
    M.update(P.mass_table if hasattr(P, 'mass_table') else {})
    M.update(mass or {})
    V = CAT.variant
    C = {}
    cube = lambda: Shape('box', (H - SHRINK, H - SHRINK, H - SHRINK))
    C['core'] = _single(V('core'), M['core'], (cube(),), camera=True, limits=tuple((n, v_) for n, v_, *_ in V('core').limits))
    for k in ('packE', 'packP', 'hubH', 'hubB'):
        C[k] = _single(V(k), M[k], (cube(),), limits=tuple((n, v_) for n, v_, *_ in V(k).limits))
    C['wrist'] = _single(V('wrist'), M['wrist'], (cube(),), bend=P.WRIST_M)
    for r in (16, 9, 3):
        var = V(f'JH{r}'); a = var.act[0]
        pk, ct, w0 = P.jh(r)
        C[var.key] = _joint_v1(var, M.get(var.key, M['JH16']), (0, 1, 0), pk, w0, ct, min(pk, ct * P.duty(20.0)),
                               P.TAU_TH, a.lo, a.hi, spring=a.spring)
    a = V('JLb').act[0]
    C['JLb'] = _joint_v1(V('JLb'), M['JLb'], (0, 1, 0), P.JL_PK, P.JL_W0, P.JL_CT, P.JL_DUTY, P.TAU_TH, a.lo, a.hi)
    C['JLt'] = _joint_v1(V('JLt'), M['JLt'], (1, 0, 0), P.JL_PK, P.JL_W0, P.JL_CT, P.JL_DUTY, P.TAU_TH, 0.0, 0.0,
                         bend=P.JLT_M)
    a = V('pivot').act[0]
    C['pivot'] = _joint_v1(V('pivot'), M['pivot'], (0, 1, 0), 0, 0, 0, 0, 0, a.lo, a.hi, free=True)
    # L-lin: body (root face, motor, screw housing) + rod (rod, nut, distal face).  Part masses and the body CoM are
    # the analytic tier's (LIN_BODY_M at LIN_BODY_COM, rod CoM 50 mm beyond the bearing when retracted).
    var = V('lin'); Lh = var.envelope[0] / 2
    m_rod = P.LIN_ROD_M * M['lin'] / var.mass; m_body = M['lin'] - m_rod
    xb = P.LIN_BEARING - Lh                                  # rod bearing = distal end of the body
    hold = var.limit('static_hold') * LIN_LOCK_FRAC
    slope = P.LIN_F / (P.LIN_V0 - P.LIN_V)                   # N per m/s of the catalogue force-speed line
    shapes = (Shape('box', ((xb + Lh) / 2 - SHRINK, 0.03 - SHRINK, 0.03 - SHRINK), ((xb - Lh) / 2, 0, 0)),
              _plate(-(Lh - 0.004 - SHRINK)),
              Shape('cylinder', (0.012, (Lh - 0.008 - xb + 0.10) / 2), ((Lh - 0.008 + xb - 0.10) / 2, 0, 0), 'x', part=1),
              _plate(Lh - 0.004 - SHRINK, part=1))
    C['lin'] = ModuleSpec('lin', M['lin'], _masses(shapes, {0: m_body, 1: m_rod}), _v1_ports(var),
                          (Drive('slide', (1, 0, 0), 0.0, P.LIN_STROKE, hold + slope * P.LIN_V0,
                                 (hold + slope * P.LIN_V0) / slope, armature=LIN_ARMATURE, frictionloss=hold, lock=True,
                                 sat=hold + P.LIN_F, kp=(hold + P.LIN_F) / 0.0002, bearing=(xb, 0.0, 0.0)),),
                          'L-lin', v=1,
                          inertial=((0, m_body, (P.LIN_BODY_COM - Lh, 0.0, 0.0), _box_i(m_body, (xb + Lh, 0.06, 0.06))),
                                    (1, m_rod, (xb + 0.05, 0.0, 0.0), _box_i(m_rod, (0.20, 0.024, 0.024)))),
                          envelope=tuple(var.envelope),
                          limits=(('rod_side_moment', P.LIN_SIDE_M), ('static_hold', var.limit('static_hold')),
                                  ('rated_force', P.LIN_F)))
    for L in (0.1, 0.2, 0.3, 0.4):
        b = _beam_v1(L, P)
        C[b.type] = b if b.type not in (mass or {}) else replace(b, mass=M[b.type])
    # W-wheel: bracket carrying the F-100 face (25 mm above the axle) + wheel; axle along module y
    for key in ('wheel', 'wheelO'):
        var = V(key); r = P.WHEEL_R if key == 'wheel' else var.limit('radius')
        mu = P.MU_TRACTION if key == 'wheel' else var.limit('mu')
        m = M.get(key, var.mass); m_w = 0.35 * m / var.mass; m_b = m - m_w
        pz = var.ports[0].pos[2]
        shapes = (Shape('box', (0.045, 0.008, 0.045), (0.0, -0.042, pz), mass=m_b),
                  Shape('cylinder', (r, 0.03 - SHRINK), (0.0, 0.0, 0.0), 'y', part=1, mass=m_w, mu=mu))
        a = var.act[0]
        C[key] = ModuleSpec(key, m, shapes, _v1_ports(var),
                            (Drive('hinge', (0, 1, 0), 0, 0, P.WHEEL_PK, P.WHEEL_W0, P.WHEEL_CT, mode='vel', armature=0.002,
                                   frictionloss=WHEEL_BACKDRIVE * P.WHEEL_PK, radius=r, tau_th=P.TAU_TH, duty20=min(P.WHEEL_PK, P.WHEEL_CT * P.duty(20.0))),),
                            'W-wheel', v=1, inertial=((0, m_b, tuple(var.com), _box_i(m_b, (0.09, 0.02, 0.09))),),
                            envelope=tuple(var.envelope), limits=(('radius', r), ('mu', mu)))
    C['track'] = _track_v1(V('track'), M['track'], P, track_model, n_rollers)
    C['trackR'] = _track_v1(V('track'), M['track'], P, track_model, n_rollers, mirrored=True)   # NOT in the catalogue
    # G-grip: base + two mirrored fingers along y; control = grip force [N]; force-speed 170 N / 75 mm/s closing
    jaw = 0.053
    pad = dict(kind='box', size=(0.045, 0.006, 0.02))
    for key in ('grip', 'gripS'):
        var = V(key); m = M[key]; a = var.act[0]
        fmax = P.GRIP_F if key == 'grip' else var.limit('grip_max')
        mu = var.limit('pad_mu')
        m_b = m - 0.12
        c_b = (m * np.array(var.com) - 0.12 * np.array([0.03, 0, 0])) / m_b
        C[key] = ModuleSpec(key, m,
                            (Shape('box', (0.03 - SHRINK, H - SHRINK, H - SHRINK), (-0.045, 0, 0), mass=m_b),
                             Shape(pos=(0.03, jaw + 0.006, 0), part=1, mass=0.06, mu=mu, **pad),
                             Shape(pos=(0.03, -jaw - 0.006, 0), part=2, mass=0.06, mu=mu, **pad)), _v1_ports(var),
                            (Drive('slide', (0, -1, 0), 0.0, jaw, fmax, a.w0 / 2, mode='force', armature=0.5),
                             Drive('slide', (0, 1, 0), 0.0, jaw, fmax, a.w0 / 2, mode='force', armature=0.5, mirror=0)),
                            'G-grip', v=1, inertial=((0, m_b, tuple(c_b), _box_i(m_b, (0.06, 0.1, 0.1))),),
                            envelope=tuple(var.envelope), limits=tuple((n, v_) for n, v_, *_ in var.limits))
    for key in ('cam', 'lidar'):
        C[key] = _single(V(key), M.get(key, V(key).mass), (Shape('box', (0.03 - SHRINK, H - SHRINK, H - SHRINK)),),
                         camera=key == 'cam', limits=tuple((n, v_) for n, v_, *_ in V(key).limits))
    # E-term.  Foot and caster: block at the port, contact 100 mm below the port axis.
    blk = Shape('box', (0.04 - SHRINK, 0.04 - SHRINK, 0.04), (0.0, 0.0, 0.01))
    var = V('foot'); m = M['foot']; m_pad = 0.08; zc = -var.limit('contact_below_port')
    c_b = (m * np.array(var.com) - m_pad * np.array([0, 0, zc + 0.01])) / (m - m_pad)
    C['foot'] = ModuleSpec('foot', m,
                           (replace(blk, mass=m - m_pad), Shape('cylinder', (0.008, 0.025), (0, 0, -0.055)),
                            Shape('cylinder', (0.04, 0.01), (0, 0, zc + 0.01), part=1, mass=m_pad, mu=P.MU_FOOT)),
                           _v1_ports(var),
                           (Drive('ball', (0, 0, 1), 0.0, math.radians(var.limit('ball_joint_deg')), 0.0, 0.0, mode='free',
                                  anchor=(0.0, 0.0, zc + 0.02), armature=0.0005, stiffness=2.0, damping=0.05),),
                           'E-term', v=1, inertial=((0, m - m_pad, tuple(c_b), _box_i(m - m_pad, (0.08, 0.08, 0.10))),),
                           envelope=tuple(var.envelope), limits=(('mu', P.MU_FOOT),))
    var = V('caster'); rc = P.CASTER_R
    C['caster'] = _single(var, M['caster'], (blk, Shape('cylinder', (0.008, 0.02), (0, 0, -0.045)),
                                             Shape('sphere', (rc,), (0, 0, -var.limit('contact_below_port') + rc),
                                                   mu=var.limit('mu_roll'), tag='skid')),
                          limits=(('mu_roll', var.limit('mu_roll')), ('wheel_radius', rc)))
    C['hook'] = _single(V('hook'), M['hook'], (Shape('box', (0.03, 0.01, 0.01)), Shape('box', (0.008, 0.01, 0.03), (0.022, 0, -0.03)),
                                               _plate(-0.026)))
    C['fork'] = _single(V('fork'), M['fork'], (_plate(-0.121), Shape('box', (0.125, 0.008, 0.006), (0.0, 0.06, -0.012)),
                                               Shape('box', (0.125, 0.008, 0.006), (0.0, -0.06, -0.012))))
    C['blade'] = _single(V('blade'), M['blade'], (Shape('box', (0.004, 0.15, 0.075)),))
    # C-winch: cube with a fairlead on x+; the line is a spatial tendon to a free bob that carries a blank
    var = V('winch'); m = M.get('winch', var.mass); a = var.act[0]; m_bob = 0.05
    C['winch'] = ModuleSpec('winch', m, (replace(cube(), mass=m - m_bob), Shape('sphere', (0.02,), part=1, mass=m_bob)),
                            _v1_ports(var) + (Port('line', (0.02, 0.0, 0.0), (1.0, 0.0, 0.0), 1, None, 'blank'),),
                            # Armature: the reflected inertia of the servo, on the DRUM coordinate (forge.sim.compile
                            # drum_xml), never on the line: there it would also act on a slack line (critic F2).  The
                            # winch is the wheel's servo (XM540-W150) on a drum, so it is the wheel's value at the drum
                            # radius: 0.002 kg m^2 / (0.020 m)^2 = 5.0 kg along the line.  With WINCH_DRUM_MODEL off the
                            # compiler puts no armature on the line, as before.
                            # Thermal: the same motor as the wheel, so the same winding constant.
                            (Drive('tendon', (1, 0, 0), a.lo, a.hi, a.peak, a.w0, a.cont, mode='pos', anchor=(H, 0.0, 0.0),
                                   armature=C['wheel'].drives[0].armature / var.limit('drum_radius') ** 2,
                                   kp=a.peak / 0.02, duty20=a.duty20, radius=var.limit('drum_radius'), tau_th=P.TAU_TH),),
                            'C-winch', v=1,
                            inertial=((0, m - m_bob, tuple(var.com), tuple((m - m_bob) / var.mass * i for i in var.inertia)),),
                            envelope=tuple(var.envelope), limits=tuple((n, v_) for n, v_, *_ in var.limits))
    for key in FIT_BASE:
        C[key] = _fit_base(C[key], V('track' if key == 'trackR' else key))
    for key, sp in list(C.items()):            # electrical data of the actuation onto the master drive
        try:
            act = V('track' if key == 'trackR' else key).act
        except Exception:
            continue
        if act and sp.drives:
            a = act[0]
            C[key] = replace(sp, drives=tuple(
                replace(d, peak_w=float(a.peak_w) if d.mirror < 0 else 0.0, native_v=float(a.native_v),
                        backdrivable=bool(a.backdrivable)) for d in sp.drives))
    return C


FIT_BASE = ('wheel', 'wheelO', 'track', 'trackR', 'grip', 'gripS', 'foot', 'winch')


def _fit_base(sp, var):
    """Inertial of part 0 such that the whole module, at zero joint positions, has the catalogue mass, centre of mass
    and inertia tensor (about the centre of mass), whatever the moving parts are made of.  The moving parts keep the
    inertia of their collision shapes; part 0 takes the remainder.  Diagonal only: the product of inertia a
    non-symmetric part layout leaves (track rollers) is not removed.  L-lin is not fitted: its catalogue centre of
    mass and its own part budget disagree by 47 mm and the remainder is not a physical body (S1/S2 REPORT)."""
    import mujoco
    from .compile import build, Scene
    from .morph import Morph
    c = build(Scene(Morph().add('u', sp.type), fixed={'u': ((0, 0, 0), (1, 0, 0, 0))}, line0={'u': 0.0}, cat={sp.type: sp}))
    M = c.model
    d = mujoco.MjData(M)
    mujoco.mj_forward(M, d)
    k = sp.mass / var.mass
    com = np.array(var.com, float)
    pa = lambda m, r: m * ((r @ r) * np.eye(3) - np.outer(r, r))
    I, m0, r0 = np.diag(np.array(var.inertia, float) * k), sp.mass, sp.mass * com
    for b in range(2, M.nbody):
        R, r = d.ximat[b].reshape(3, 3), d.xipos[b]
        I = I - R @ np.diag(M.body_inertia[b]) @ R.T - pa(M.body_mass[b], r - com)
        m0 -= M.body_mass[b]
        r0 = r0 - M.body_mass[b] * r
    r0 = r0 / m0
    I0 = np.diag(I - pa(m0, r0 - com))
    ev = np.sort(I0)
    assert ev[0] > 0 and ev[0] + ev[1] >= ev[2], f'{sp.type}: no physical base part gives the catalogue inertia'
    rest = tuple(x for x in sp.inertial if x[0] != 0)
    return replace(sp, inertial=((0, float(m0), tuple(float(x) for x in r0), tuple(float(x) for x in I0)),) + rest)

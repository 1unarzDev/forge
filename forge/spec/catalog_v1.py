"""forge module catalogue v1 -- the single machine-readable source of truth (study 14, phase 2).

v1 = P3 (docs/planning/P3_module_ecosystem.md) with the M0 review applied (docs/reviews/M0_module_review.md);
the change log, rejected points and prose are in docs/module_catalog.md.  Pure data: stdlib only, no imports
from the rest of forge.  Both tiers read it:
    analytic tier : forge.analytic.params builds its v1 parameter object from analytic_fields() / masses()
    simulator     : CATALOG.variants[type] (geometry, ports, actuation), CATALOG.dock, masses()
Conventions (unchanged from P3 s1): SI units; module frame at the geometric centre, +x proximal -> distal, z up at
rest; a port frame has x pointing out of the module; faces mate with x opposed and a roll of k*90 deg.
Provenance: every Family carries `prov`, a tuple of (quantity, 'sourced' | 'assumed' | 'derived', reference).
Evidence status: datasheet values and analytic derivations only.  Nothing here is simulated or hardware-tested.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

VERSION = 'v1'
RPM = 2 * math.pi / 60
G = 9.81
PITCH = 0.100            # lattice pitch [m]
DATUM = 0.100            # ground datum: height of every horizontal port of a ground-contact module, rack and rail [m]
FACE_M = 0.130           # kg per active F-100 face (derived: 25 N m at the ATI QC-11 / HOTDOCK strength-to-mass ratios)
BLANK_M = 0.030          # kg per passive handling blank (assumed, M0 s3)
H = PITCH / 2


# ------------------------------------------------------------------------------------------------ data classes
@dataclass(frozen=True)
class Port:
    name: str
    pos: tuple                # in the module frame [m]
    out: tuple                # outward unit normal
    kind: str = 'F100'        # 'F100' active genderless face | 'blank' passive handling face (no latch, no bus)
    part: int = 0             # rigid part it belongs to (0 = proximal)


@dataclass(frozen=True)
class Actuation:
    kind: str                 # hinge | slide | wheel | track | grip | drum; peak == 0 marks a passive (free) joint
    axis: tuple
    peak: float               # stall torque [N m] / force [N]: end of the linear torque-speed line
    cont: float               # continuous (thermal) rating
    duty20: float             # largest load the thermal model allows for 20 s from cold (limit used for short lifts)
    w0: float                 # no-load speed [rad/s or m/s] at the native voltage
    rated_speed: float = 0.0  # speed at `rated` load when the curve is not a line through (peak, 0)
    rated: float = 0.0
    lo: float = 0.0           # travel limits [rad or m]; lo == hi == 0 -> continuous rotation
    hi: float = 0.0
    native_v: float = 24.0    # motor voltage; 12 V modules carry a DC-DC converter (20 g, eff 0.92, assumed)
    peak_w: float = 0.0       # peak electrical power [W]
    backdrivable: bool = True # False = self-locking (holds with power off)
    spring: float = 0.0       # series elastic stiffness [N m/rad], 0 = rigid

    def speed(self, load):
        """Speed at a load on the catalogue curve (0 beyond the limit)."""
        if self.peak == 0:                           # passive degree of freedom (free pivot)
            return 0.0
        if self.rated:                               # line through (0, w0) and (rated, rated_speed), cut at `peak`
            return 0.0 if load > self.peak else self.w0 - (self.w0 - self.rated_speed) * load / self.rated
        return max(0.0, self.w0 * (1 - load / self.peak))


@dataclass(frozen=True)
class Range:
    param: str
    lo: float
    hi: float
    unit: str
    note: str = ''


@dataclass(frozen=True)
class Variant:
    key: str                  # type name, shared with forge.analytic.params.TYPES where enumerated
    family: str
    envelope: tuple           # bounding box (x, y, z) [m]
    mass: float               # kg, = content + faces * FACE_M + blanks * BLANK_M
    content: float            # kg without faces and blanks (the parts budget)
    com: tuple                # [m] in the module frame
    inertia: tuple            # principal moments about the CoM (uniform-solid approximation) [kg m^2]
    ports: tuple
    act: tuple = ()           # Actuation objects
    limits: tuple = ()        # ((name, value, unit, status), ...) beyond the common face limits
    analytic: bool = True     # enumerated by the analytic body grammar
    note: str = ''

    @property
    def n_faces(self):
        return sum(p.kind == 'F100' for p in self.ports)

    @property
    def n_blanks(self):
        return sum(p.kind == 'blank' for p in self.ports)

    def limit(self, name):
        return next(v for n, v, *_ in self.limits if n == name)


@dataclass(frozen=True)
class Family:
    key: str
    name: str
    purpose: str
    wins: str
    trap: str
    variants: tuple           # variant keys
    ranges: tuple = ()
    prov: tuple = ()          # (quantity, status, reference)


@dataclass(frozen=True)
class DockSpec:
    name: str = 'F-100'
    pad: float = 0.080                 # contact pad side [m]
    depth: float = 0.008
    hook_square: float = 0.056
    rolls: int = 4
    genderless: bool = True
    single_sided: bool = True          # either powered side latches or releases alone
    face_mass: float = FACE_M
    blank_mass: float = BLANK_M
    # break loads (overload deletes the constraint)
    axial: float = 720.0
    compression: float = 3000.0
    shear: float = 400.0
    bending: float = 25.0
    torsion: float = 15.0
    stiffness: float = 1500.0          # N m/rad bending per mated pair
    current: float = 20.0              # A through one face (480 W at 24 V)
    bus_v: float = 24.0
    work_fraction: float = 0.8         # planner's working limit as a share of the break load (assumed)
    strength_spread: float = 0.0       # no hidden per-unit hook variance (M0 s5)
    break_filter_s: float = 0.030      # failure judged on a low-passed load (assumed 20-50 ms)
    moment_ref: str = 'pad centre, face frame; bending = vector sum of the two in-plane axes; torsion about the normal'
    # acceptance zone before capture (SINGO published figures)
    tol_lateral: float = 0.005
    tol_axial: float = 0.006
    tol_angle_deg: float = 5.0
    # capture then force-limited draw-in; the rigid weld exists only once seated
    seat_force: float = 5.0            # N the handler must press with for the hooks to capture (assumed)
    drawin_force: float = 35.0         # N saturating spring-damper pulling the faces together (assumed 30-40)
    drawin_stroke: float = 0.006
    drawin_k: float = 35000.0          # N/m before saturation
    drawin_damping: float = 1.0        # critical-damping ratio
    seated_tol: float = 0.0005         # m and (deg) residual below which the weld may close
    seated_tol_deg: float = 0.5
    t_capture: float = 0.5
    t_drawin: float = 1.5              # latch time = capture + draw-in = 2 s
    t_release: float = 2.0
    t_verify: float = 2.0              # bus handshake + pull test
    e_actuation: float = 1.0           # J per latch or release
    release_max_util: float = 0.5      # a face releases only below this share of its combined rating
    mated_contact: str = 'excluded between mated modules; collision geometry recessed 1.5 mm behind the face plane'
    fiducial: bool = True              # on every face and blank; read by the core camera or a V-sense
    datum: float = DATUM
    rack_heights: tuple = (DATUM, 2 * DATUM)

    @property
    def drawin_work(self):
        return self.drawin_force * self.drawin_stroke

    def combined_ok(self, tension, bending, torsion, shear=0.0):
        return (max(tension, 0.0) / self.axial + abs(bending) / self.bending + abs(torsion) / self.torsion <= 1.0
                and abs(shear) <= self.shear)


@dataclass(frozen=True)
class AssemblyOps:
    """Operation times: nominal motion time (P3 s4.2), plus fiducial servoing, divided by the per-attempt success
    probability (expected time with retries, M0 s3)."""
    t_pick_nom: float = 13.0
    t_place_nom: float = 18.0
    t_drive_nom: float = 10.0
    t_detach: float = 5.0
    t_stow_nom: float = 14.0
    servo_arm: float = 8.0             # s of visual servoing per arm dock (assumed)
    servo_drive: float = 4.0           # s per drive dock (assumed)
    p_dock: float = 0.9                # per-attempt success (SMORES-EP improved strategies ~0.9; 0.25 early hardware)
    t_station: float = 12.0            # fixed-station gantry time per operation: labelled upper bound only
    rail_plates: tuple = (DATUM, 2 * DATUM)   # powered depot service rail: dock-plate heights [m]
    rail_max_moment: float = 25.0      # a parked body hangs by one face: m g x_cm must stay below the face rating

    @property
    def t_pick(self):
        return (self.t_pick_nom + self.servo_arm) / self.p_dock

    @property
    def t_place(self):
        return (self.t_place_nom + self.servo_arm) / self.p_dock

    @property
    def t_arm_attach(self):
        return self.t_pick + self.t_place

    @property
    def t_drive_dock(self):
        return (self.t_drive_nom + self.servo_drive) / self.p_dock

    @property
    def t_stow(self):
        return (self.t_stow_nom + self.servo_arm) / self.p_dock

    @property
    def t_rail_park(self):
        return self.t_drive_dock           # parking on, or leaving, the service rail is a drive-dock

    def table(self):
        return dict(arm_pick=self.t_pick, arm_place=self.t_place, arm_attach=self.t_arm_attach,
                    drive_dock=self.t_drive_dock, detach=self.t_detach, stow=self.t_stow,
                    helper_arm_dock=self.t_arm_attach, rail_park=self.t_rail_park, self_fold=self.t_drive_dock,
                    station_upper_bound=self.t_station)


@dataclass(frozen=True)
class UnitVariance:
    """Drawn once per physical unit at inventory generation.  Every varied quantity is one a robot can measure by
    self-test; break strength is not varied (M0 s5)."""
    mass: float = 0.03                 # +- relative, uniform
    com_offset: float = 0.003          # m, uniform in a ball
    actuator_peak: float = 0.08        # +- relative on peak torque / force (and the continuous rating with it)
    friction: float = 0.20             # +- relative on joint friction and gear efficiency loss
    wheel_mu: float = 0.10             # +- absolute on tyre / belt / pad friction
    tread_wear_max: float = 0.25       # mu lost over tread life (0.9 -> 0.65)
    pack_capacity: float = 0.03        # +- relative
    pack_resistance: tuple = (0.030, 0.060)   # ohm, rises with age
    pack_fade: tuple = (0.80, 500)     # capacity floor, cycles
    worn_share: float = 0.10           # share of actuator units that are visibly worn (assumed)
    worn_derate: float = 0.25          # their peak and continuous derating (assumed 20-30 %)
    latch_wear: float = 0.0            # dropped: 20 cycles per mission cost 0.4 % under the P3 rule
    face_strength: float = 0.0
    selftest_s: float = 5.0            # time for a unit to measure its own torque / friction / mass (assumed)


@dataclass(frozen=True)
class Assumed:
    name: str
    nominal: float
    lo: float
    hi: float
    unit: str
    moves: str                # which decisions it moves
    field: str = ''           # forge.analytic.params field it maps to ('' = not in the analytic tier)


@dataclass(frozen=True)
class Catalog:
    version: str
    dock: DockSpec
    assembly: AssemblyOps
    variance: UnitVariance
    families: tuple
    variants: tuple
    inventories: tuple        # ((name, ((type, count), ...)), ...)
    scarce: tuple             # ((type, reason), ...)
    assumed: tuple

    def variant(self, key):
        return next(v for v in self.variants if v.key == key)

    def family(self, key):
        return next(f for f in self.families if f.key == key)

    def inventory(self, name):
        return dict(dict(self.inventories)[name])


# ------------------------------------------------------------------------------------------------ helpers
def _box(m, e):
    x, y, z = e
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def _cyl(m, r, w, axis):
    a = m * r * r / 2
    t = m * (3 * r * r + w * w) / 12
    return tuple(a if i == axis else t for i in range(3))


_N = {'x-': (-1.0, 0.0, 0.0), 'x+': (1.0, 0.0, 0.0), 'y-': (0.0, -1.0, 0.0), 'y+': (0.0, 1.0, 0.0),
      'z-': (0.0, 0.0, -1.0), 'z+': (0.0, 0.0, 1.0)}


def _ports(names, half=(H, H, H), kind='F100', part_of=None):
    part_of = part_of or {}
    return tuple(Port(n, tuple(a * b for a, b in zip(_N[n], half)), _N[n], kind, part_of.get(n, 0)) for n in names)


def _v(key, family, env, content, ports, com=(0.0, 0.0, 0.0), inertia=None, **kw):
    nf = sum(p.kind == 'F100' for p in ports)
    nb = sum(p.kind == 'blank' for p in ports)
    m = round(content + nf * FACE_M + nb * BLANK_M, 4)
    return Variant(key, family, env, m, content, com, inertia or _box(m, env), ports, **kw)


def thermal_duty(cont, t, tau):
    """Largest load a first-order winding model allows for t seconds from cold: cont / sqrt(1 - exp(-t / tau))."""
    return cont / math.sqrt(1 - math.exp(-t / tau))


TAU_TH = 200.0           # s winding thermal time constant (assumed, 100-300)
SIX = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')

# ------------------------------------------------------------------------------------------------ actuators
def jh_act(r):
    """HEBI X8 family: one motor, gear ratio r (3, 9, 16 published).  tau_peak = 2.375 r, w0 = 240 / r rpm."""
    pk, ct = 38.0 * r / 16, 16.0 * r / 16
    return Actuation('hinge', (0, 1, 0), pk, ct, min(pk, thermal_duty(ct, 20, TAU_TH)), 15 * RPM * 16 / r,
                     lo=-math.radians(100), hi=math.radians(100), native_v=24.0, peak_w=108.0, spring=170.0)


JL_STALL, JL_CONT = 10.6, 2.12       # XM540-W270: stall (12 V); vendor 'estimated rated torque' = 20 % of stall
JL_DUTY20 = round(thermal_duty(JL_CONT, 20, TAU_TH), 2)      # 6.87 N m
_JLB = Actuation('hinge', (0, 1, 0), JL_STALL, JL_CONT, JL_DUTY20, 30 * RPM, lo=-math.radians(90),
                 hi=math.radians(90), native_v=12.0, peak_w=53.0)
_FREE = Actuation('hinge', (0, 1, 0), 0.0, 0.0, 0.0, 0.0, lo=-math.radians(90), hi=math.radians(90), native_v=0.0)
_JLT = Actuation('hinge', (1, 0, 0), JL_STALL, JL_CONT, JL_DUTY20, 30 * RPM, native_v=12.0, peak_w=53.0)
# PA-14 150 lb: 9.4 mm/s no load (vendor page, 0.37 in/s); 7.0 mm/s at the rated 667 N is assumed (25 % droop)
_LIN = Actuation('slide', (1, 0, 0), 667.0, 667.0 * 0.25, 667.0, 0.0094, rated_speed=0.0070, rated=667.0, lo=0.0,
                 hi=0.100, native_v=12.0, peak_w=60.0, backdrivable=False)
WHEEL_STALL, WHEEL_CONT = 7.3, 1.46  # XM540-W150 at 12 V; rated = 20 % of stall
_WHEEL = Actuation('wheel', (0, 1, 0), WHEEL_STALL, WHEEL_CONT, round(thermal_duty(WHEEL_CONT, 20, TAU_TH), 2),
                   53 * RPM, native_v=12.0, peak_w=53.0)
_TRACK = Actuation('track', (1, 0, 0), 150.0, 50.0, 150.0, 0.25, native_v=24.0, peak_w=60.0)
_GRIP = Actuation('grip', (0, 1, 0), 170.0, 170.0, 170.0, 0.075, lo=0.0, hi=0.106, native_v=24.0, peak_w=10.0,
                  backdrivable=False)
WINCH_DRUM = 0.020
_WINCH = Actuation('drum', (0, 1, 0), WHEEL_STALL / WINCH_DRUM, WHEEL_CONT / WINCH_DRUM,
                   round(thermal_duty(WHEEL_CONT, 20, TAU_TH), 2) / WINCH_DRUM, 53 * RPM * WINCH_DRUM, lo=0.0, hi=3.0,
                   native_v=12.0, peak_w=53.0)

# ------------------------------------------------------------------------------------------------ variants
def _build_variants():
    V = []
    add = V.append
    cube = (PITCH, PITCH, PITCH)
    # X-core: compute 0.08, 20 Wh cell 0.10, camera 0.03, IMU + radio 0.02, frame 0.15
    add(_v('core', 'X-core', cube, 0.38, _ports(SIX), limits=(('buffer_wh', 20.0, 'Wh', 'assumed'),
                                                             ('camera_fov_deg', 87.0, 'deg', 'assumed'))))
    # P-pack 6S2P: 12 cells + 0.15 kg case, BMS and bus bars.  Ports: through pair + one side
    add(_v('packE', 'P-pack', cube, 12 * 0.050 + 0.15, _ports(('x-', 'x+', 'z+')),
           limits=(('energy_wh', 146.0, 'Wh', 'sourced'), ('power_w', 384.0, 'W', 'sourced'))))
    add(_v('packP', 'P-pack', cube, 12 * 0.045 + 0.15, _ports(('x-', 'x+', 'z+')),
           limits=(('energy_wh', 108.0, 'Wh', 'sourced'), ('power_w', 960.0, 'W', 'sourced'),
                   ('faces_for_rated_power', 2, '-', 'derived'))))
    # J-H: X8 body is 110 x 73 x 45 mm and does not fit a 100 mm cube; yoke layout on two lattice cells
    jh_env = (2 * PITCH, PITCH, PITCH)
    for r in (16, 9, 3):
        add(_v(f'JH{r}', 'J-H', jh_env, 0.49 + 0.30, _ports(('x-', 'x+'), (PITCH, H, H), part_of={'x+': 1}),
               act=(jh_act(r),), analytic=r != 3, note='axis through the module centre, perpendicular to the port line'))
    # J-L: XM540 0.165 kg + yoke with its own bearing 0.105 kg (the bare servo bearing carries 40 N at 10 mm)
    add(_v('JLb', 'J-L', cube, 0.165 + 0.105, _ports(('x-', 'x+'), part_of={'x+': 1}), act=(_JLB,),
           note='bend; +-90 deg next to a cube'))
    add(_v('JLt', 'J-L', cube, 0.165 + 0.105, _ports(('x-', 'x+'), part_of={'x+': 1}), act=(_JLT,),
           limits=(('off_axis_bending', 20.0, 'N m', 'assumed'),), note='twist; slew ring; continuous rotation'))
    add(_v('pivot', 'J-L', cube, 0.105, _ports(('x-', 'x+'), part_of={'x+': 1}), act=(_FREE,),
           limits=(('pin_shear', 1000.0, 'N', 'assumed'), ('range_deg', 90.0, 'deg', 'derived')),
           note='free hinge: the J-L yoke without the servo'))
    # L-lin: PA-14 4 in stroke, 207 mm pin to pin + faces -> 300 mm retracted, 400 mm extended
    add(_v('lin', 'L-lin', (0.300, 0.060, 0.060), 0.98, _ports(('x-', 'x+'), (0.150, H, H), part_of={'x+': 1}),
           com=(-0.02, 0.0, 0.0), act=(_LIN,),
           limits=(('rod_side_moment', 8.0, 'N m', 'assumed'), ('static_hold', 1330.0, 'N', 'sourced'),
                   ('duty', 0.25, '-', 'sourced'), ('body_part_mass', 0.82, 'kg', 'derived'),
                   ('rod_part_mass', 0.42, 'kg', 'derived'), ('rod_bearing_from_root', 0.22, 'm', 'assumed'))))
    for L in (0.1, 0.2, 0.3, 0.4):
        m = 0.30 * L
        add(_v(f'B{round(L * 1000)}', 'S-beam', (L, 0.040, 0.040), m, _ports(('x-', 'x+'), (L / 2, H, H)),
               inertia=_box(m + 2 * FACE_M, (L, 0.06, 0.06)), analytic=L != 0.1))
    add(_v('hubH', 'S-hub', cube, 0.20, _ports(SIX), limits=(('body_moment', 25.0, 'N m', 'assumed'),)))
    add(_v('hubB', 'S-hub', cube, 2.20, _ports(SIX), limits=(('body_moment', 25.0, 'N m', 'assumed'),)))
    # W-wheel: r = 75 mm default; the port sits (DATUM - r) above the axle so it is always on the datum
    wr = 0.075
    wports = (Port('y-', (0.0, -0.050, DATUM - wr), _N['y-']), Port('cap', (0.0, 0.030, 0.0), _N['y+'], 'blank', 1))
    for key, mu, load in (('wheel', 0.9, 0.0), ('wheelO', 0.6, 8.0)):
        add(_v(key, 'W-wheel', (2 * wr, 0.080, 2 * wr), 0.49, wports, inertia=_cyl(0.65, wr, 0.06, 1), act=(_WHEEL,),
               limits=(('radius', wr, 'm', 'assumed'), ('mu', mu, '-', 'assumed'),
                       ('axle_below_port', DATUM - wr, 'm', 'derived')) + ((('static_load', load, 'kg', 'assumed'),)
                                                                           if load else ()),
               analytic=key == 'wheel'))
    # T-track: raised nose (front idler axle on the datum), inboard and top ports
    add(_v('track', 'T-track', (0.300, 0.080, 0.150), 1.54,
           (Port('y-', (0.0, -0.040, DATUM - 0.075), _N['y-']), Port('z+', (0.0, 0.0, 0.075), _N['z+'])),
           com=(0.0, 0.0, -0.015), act=(_TRACK,),
           limits=(('mu', 1.0, '-', 'assumed'), ('nose_axle_height', DATUM, 'm', 'assumed'),
                   ('belly_clearance', 0.050, 'm', 'derived'))))
    gports = (Port('x-', (-0.075, 0.0, 0.0), _N['x-']), Port('back', (-0.045, 0.0, 0.050), _N['z+'], 'blank'))
    for key, lim in (('grip', (('pad_mu', 0.5, '-', 'assumed'), ('grip_max', 170.0, 'N', 'sourced'),
                               ('grip_min', 15.0, 'N', 'assumed'), ('grip_err', 8.0, 'N', 'assumed'))),
                     ('gripS', (('pad_mu', 1.2, '-', 'assumed'), ('grip_max', 25.0, 'N', 'assumed'),
                                ('grip_min', 2.0, 'N', 'assumed'), ('grip_err', 1.0, 'N', 'assumed')))):
        add(_v(key, 'G-grip', (0.150, PITCH, PITCH), 0.56, gports, com=(-0.015, 0.0, 0.0), act=(_GRIP,),
               limits=lim + (('payload', 5.0, 'kg', 'sourced'), ('stroke', 0.106, 'm', 'sourced'),
                             ('encompass_min', 0.050, 'm', 'sourced'))))
    add(_v('wrist', 'K-wrist', cube, 0.13, _ports(('x-', 'x+')),
           limits=(('bending', 10.0, 'N m', 'sourced'), ('force_range', 290.0, 'N', 'sourced'),
                   ('stiffness_lo', 20.0, 'N m/rad', 'assumed'), ('stiffness_hi', 1500.0, 'N m/rad', 'assumed'))))
    sports = (Port('x-', (-0.030, 0.0, 0.0), _N['x-']), Port('top', (0.0, 0.0, 0.050), _N['z+'], 'blank'))
    add(_v('cam', 'V-sense', (0.060, PITCH, PITCH), 0.13, sports,
           limits=(('fov_h_deg', 87.0, 'deg', 'sourced'), ('fov_v_deg', 58.0, 'deg', 'sourced'),
                   ('range', 3.0, 'm', 'sourced'))))
    add(_v('lidar', 'V-sense', (0.060, PITCH, PITCH), 0.23, sports,
           limits=(('fov_h_deg', 360.0, 'deg', 'sourced'), ('fov_v_deg', 1.0, 'deg', 'sourced'),
                   ('range', 12.0, 'm', 'sourced')), analytic=False))
    # E-term: every ground-contact terminal touches the ground DATUM below its (horizontal) port axis
    tp = lambda x: (Port('x-', (-x, 0.0, 0.0), _N['x-']), Port('back', (0.0, 0.0, 0.050), _N['z+'], 'blank'))
    add(_v('foot', 'E-term', (0.080, 0.080, 0.150), 0.12, tp(0.040), com=(0.0, 0.0, -0.04),
           limits=(('mu', 1.0, '-', 'assumed'), ('contact_below_port', DATUM, 'm', 'derived'),
                   ('ball_joint_deg', 20.0, 'deg', 'assumed'))))
    add(_v('caster', 'E-term', (0.080, 0.080, 0.150), 0.10, tp(0.040), com=(0.0, 0.0, -0.04),
           limits=(('mu_roll', 0.03, '-', 'assumed'), ('wheel_radius', 0.040, 'm', 'assumed'),
                   ('contact_below_port', DATUM, 'm', 'derived'))))
    add(_v('hook', 'E-term', (0.060, 0.020, 0.080), 0.06, tp(0.030),
           limits=(('throat', 0.060, 'm', 'assumed'), ('load', 720.0, 'N', 'derived'))))
    add(_v('fork', 'E-term', (0.250, 0.140, 0.040), 0.29, tp(0.125),
           limits=(('tine_length', 0.250, 'm', 'assumed'), ('tine_gap', 0.120, 'm', 'assumed'))))
    add(_v('blade', 'E-term', (0.008, 0.300, 0.150), 0.24, tp(0.004),
           limits=(('deck_span', 0.200, 'm', 'derived'), ('deck_lip', 0.008, 'm', 'assumed'))))
    # C-winch: XM540-W150 on a 20 mm drum, 3 m line ending in a passive blank that any terminal latches to
    add(_v('winch', 'C-winch', cube, 0.165 + 0.20 + 0.05,
           (Port('x-', (-H, 0.0, 0.0), _N['x-']), Port('back', (0.0, 0.0, H), _N['z+'], 'blank'),), act=(_WINCH,),
           limits=(('drum_radius', WINCH_DRUM, 'm', 'assumed'), ('line_length', 3.0, 'm', 'assumed'),
                   ('line_break', 1000.0, 'N', 'assumed')), analytic=False,
           note='MuJoCo spatial tendon; the line end carries one more blank (in the 0.05 kg bob)'))
    return tuple(V)


FAMILIES = (
    Family('X-core', 'core', 'controller, IMU, radio, 20 Wh buffer, fixed front camera; one per independent robot',
           'branching root of a base; the number of cores is the number of robots', 'on an arm: 1.16 kg of dead mass',
           ('core',), (),
           (('mass budget', 'assumed', 'parts budget in catalog_v1._build_variants'),)),
    Family('P-pack', 'battery pack', 'energy and peak power; a counterweight when behind the tipping edge',
           'E for long missions, P for several actuators at peak', 'a second pack dragged up a slope; reach-side mounting',
           ('packE', 'packP'), (Range('capacity', 0.97, 1.03, 'x nominal'), Range('resistance', 0.030, 0.060, 'ohm')),
           (('cell energy and current', 'sourced', 'Samsung 35E / 25R'), ('case 0.15 kg', 'assumed', 'M0 s1'))),
    Family('J-H', 'heavy bend joint', 'series-elastic shoulder-class torque (HEBI X8)',
           'shoulders, flippers, anything near the root', 'distal on a short forearm (E1); r=16 below 19 N m (E2)',
           ('JH16', 'JH9', 'JH3'), (Range('ratio', 3, 16, '-', 'peak 2.375 r N m, 240/r rpm'),),
           (('torque, speed, 0.49 kg, 170 N m/rad', 'sourced', 'HEBI X-series datasheet'),
            ('envelope 100x100x200', 'derived', 'X8 body 110x73x45 mm, M0 s1'),
            ('speed at the 24 V bus', 'assumed', 'datasheet voltage not confirmed'))),
    Family('J-L', 'light joint and free pivot', 'wrist-class torque (XM540); the same yoke without a servo is a hinge',
           'wrists, short-forearm elbows, pan-tilt, base yaw; pivot for booms and braces',
           'shoulder beyond 0.35 m with payload; twist joint at the root of a long arm',
           ('JLb', 'JLt', 'pivot'), (Range('stall torque', 4.1, 10.6, 'N m', 'XM430 to XM540'),),
           (('stall 10.6 N m, 30 rpm, 165 g', 'sourced', 'ROBOTIS XM540-W270'),
            ('continuous 2.12 N m', 'sourced', 'ROBOTIS store estimated rated torque, 20 % of stall'),
            ('20 s duty 6.87 N m', 'derived', 'first-order thermal model, tau 200 s assumed'),
            ('twist off-axis bending 20 N m', 'assumed', ''), ('yoke + bearing 0.105 kg', 'assumed', 'M0 s1'))),
    Family('L-lin', 'linear actuator', 'self-locking lead screw: force, not speed',
           'jacking, bracing, masts, and as the strut of a boom on a pivot (E17)',
           'horizontal telescoping forearm with payload (E7); jack with no anchor (E5)',
           ('lin',), (Range('lead', 160, 667, 'N', 'PA-14 35/50/150 lb'), Range('stroke', 0.10, 0.20, 'm')),
           (('667 N, 25 % duty, static 2x, 9.4 mm/s no load', 'sourced', 'Progressive Automations PA-14'),
            ('7.0 mm/s at 667 N', 'assumed', '25 % droop'), ('rod side moment 8 N m', 'assumed', 'P3'),
            ('300 mm retracted', 'derived', '207 mm pin to pin + faces, M0 s1'))),
    Family('S-beam', 'beam', 'reach and spacing: 40 mm tube between two faces',
           'reach, outriggers, masts, ladders, spacing a counterweight', 'length on an arm whose shoulder is at its limit',
           ('B100', 'B200', 'B300', 'B400'), (Range('length', 0.10, 0.40, 'm'), Range('wall', 0.30, 0.60, 'kg/m')),
           (('0.30 kg/m, EI 3000 N m^2', 'assumed', 'P3'),)),
    Family('S-hub', 'hub', 'six-port branching node; ballast when filled',
           'ladders, wheel axles, outrigger roots, boom strut anchor', 'in-line spacer; ballast that moves against gravity',
           ('hubH', 'hubB'), (Range('fill', 0.0, 2.0, 'kg'),),
           (('frame 0.20 kg, body moment 25 N m', 'assumed', 'M0 s4'),)),
    Family('W-wheel', 'wheel', 'fast flat transit', 'flat floors; omni for lateral alignment',
           'steps above the statics limit (E9); omni on a slope or pushing',
           ('wheel', 'wheelO'), (Range('radius', 0.050, 0.100, 'm', 'axle offset keeps the port on the datum'),
                                 Range('mu', 0.65, 1.0, '-')),
           (('7.3 N m, 53 rpm', 'sourced', 'ROBOTIS XM540-W150'), ('continuous 1.46 N m', 'sourced', '20 % of stall'),
            ('mu 0.9 / 0.6', 'assumed', 'P3'))),
    Family('T-track', 'track unit', 'traction and step climbing with a raised nose',
           'steps between the wheel limit and the CoM-over-edge limit, soft ground, pushing',
           'flat transit; carried by an arm', ('track',), (Range('length', 0.25, 0.35, 'm'), Range('mu', 0.8, 1.1, '-')),
           (('150 N, 0.25 m/s, mu 1.0', 'assumed', 'P3'), ('continuous 50 N', 'assumed', ''),
            ('raised nose on the datum', 'assumed', 'M0 change 2'))),
    Family('G-grip', 'gripper', 'grasp and carry up to 5 kg', 'pick and place, handles, clamp anchor (170 N)',
           'fragile objects with rigid pads; loads above 5 kg',
           ('grip', 'gripS'), (Range('grip cap', 25, 170, 'N'), Range('pad mu', 0.5, 1.2, '-')),
           (('500 g, 170 N, 106 mm, 5 kg, 50-100 mm encompassing', 'sourced', 'ROBOTIS RH-P12-RN'),
            ('pad numbers', 'assumed', 'P3'))),
    Family('K-wrist', 'sensing wrist', '6-axis F/T in series with a tunable elastomer stage',
           'last link before a tool: guarded contact, insertion, payload weighing', 'anywhere proximal (10 N m)',
           ('wrist',), (Range('stiffness', 20, 1500, 'N m/rad'),),
           (('92 g, 290 N, 10 N m', 'sourced', 'ATI Mini45'),)),
    Family('V-sense', 'sensor', 'depth camera or planar lidar, one family with a field-of-view parameter',
           'on a wrist or mast to look over and into things; reads dock fiducials', 'tall mast on a narrow base on a slope',
           ('cam', 'lidar'), (Range('fov_h', 87, 360, 'deg'),),
           (('72 g / 170 g, fields of view, range', 'sourced', 'RealSense D435, RPLIDAR A1'),)),
    Family('E-term', 'passive terminal', 'pad foot, caster, hook, fork, blade: function without power',
           'outrigger tips, third contact (caster), hanging, forking, decks and ramps (blade)',
           'pad foot as the third contact of a 2-wheel base (stalls above 47 % load share); fork on a slope',
           ('foot', 'caster', 'hook', 'fork', 'blade'), (Range('pad mu', 0.9, 1.1, '-'),),
           (('masses, sizes', 'assumed', 'P3'), ('caster rolling 0.03', 'assumed', 'M0 r3'))),
    Family('C-winch', 'winch', 'line force independent of link length',
           'hoisting to any height under a jib, dragging while anchored (E18)', 'loads above 73 N for long; no anchor',
           ('winch',), (Range('drum radius', 0.015, 0.030, 'm'),),
           (('drive', 'sourced', 'ROBOTIS XM540-W150'), ('drum, line', 'assumed', 'M0 r7'))),
)

INVENTORIES = (
    ('small', (('core', 1), ('packE', 1), ('JH16', 1), ('JLb', 1), ('JLt', 1), ('lin', 1), ('B300', 2), ('wheel', 2),
               ('grip', 1), ('foot', 1), ('caster', 1))),
    ('medium', (('core', 2), ('packE', 2), ('packP', 1), ('JH16', 1), ('JH9', 1), ('JLb', 3), ('JLt', 1), ('pivot', 3),
                ('lin', 2), ('B200', 1), ('B300', 2), ('B400', 1), ('hubH', 1), ('hubB', 1), ('wheel', 4), ('track', 2),
                ('grip', 1), ('wrist', 1), ('cam', 1), ('foot', 2), ('caster', 2), ('hook', 1), ('blade', 2),
                ('winch', 1))),
    ('large', (('core', 6), ('packE', 5), ('packP', 3), ('JH16', 2), ('JH9', 1), ('JH3', 1), ('JLb', 8), ('JLt', 4),
               ('pivot', 6), ('lin', 4), ('B200', 3), ('B300', 4), ('B400', 3), ('hubH', 4), ('hubB', 2), ('wheel', 8),
               ('wheelO', 4), ('track', 4), ('grip', 2), ('gripS', 1), ('wrist', 2), ('cam', 2), ('lidar', 1),
               ('foot', 3), ('caster', 4), ('hook', 1), ('fork', 1), ('blade', 3), ('winch', 2))),
)

SCARCE = (
    ('JH16', 'fastest route to joint torque above 6.9 N m; shoulders, flippers, twin lifts and heavy-part assembly'),
    ('JH9', 'same family, lower ratio'),
    ('grip', 'most manipulation tasks need a grasp; one unit forces sequencing, transfer or a fork / hook'),
    ('gripS', 'the only soft-pad unit: fragile handling is contested'),
    ('lin', 'only source of force above ~100 N; jack, brace, mast and boom strut compete for it'),
    ('wrist', 'force-controlled contact for whichever arm holds it'),
    ('packP', 'only pack that feeds two heavy joints and a drive at peak'),
    ('hubB', 'only compact stabiliser for corridors'),
)
CORE_REASON = 'X-core bounds parallelism: splitting a robot costs a core'

ASSUMED = (
    Assumed('face mass', FACE_M, 0.100, 0.150, 'kg', 'arm reach, tipping, placeable parts', 'FACE_M'),
    Assumed('face bending break load', 25.0, 17.5, 32.5, 'N m', 'peak lifts, undriven axes', 'CONN_M'),
    Assumed('J-L continuous torque', JL_CONT, 1.48, 3.5, 'N m', 'light shoulders, assembler arm', 'JL_CT'),
    Assumed('winding time constant', TAU_TH, 100.0, 300.0, 's', 'J-L 20 s rating 4.98-8.35 N m', 'JL_DUTY'),
    Assumed('rod side moment', 8.0, 5.6, 10.4, 'N m', 'telescoping forearm, jack tilt', 'LIN_SIDE_M'),
    Assumed('L-lin speed at rated load', 0.0070, 0.0056, 0.0094, 'm/s', 'jack and boom time', 'LIN_V'),
    Assumed('boom strut force cap', 400.0, 400.0, 667.0, 'N', 'boom torque 40-67 N m', 'BOOM_F'),
    Assumed('J-H no-load speed at the bus', 15 * RPM, 7.5 * RPM, 15 * RPM, 'rad/s', 'lift times', 'JH_W016'),
    Assumed('dock success per attempt', 0.9, 0.75, 1.0, '-', 'arm attach 63 / 52 / 47 s', 'T_ARM_ATTACH'),
    Assumed('seat force', 5.0, 2.0, 20.0, 'N', 'which arm can dock a part', 'SEAT_F'),
    Assumed('draw-in force', 35.0, 30.0, 40.0, 'N', 'dock closure in the simulator', ''),
    Assumed('twist joint off-axis bending', 20.0, 15.0, 25.0, 'N m', 'yaw joints under long arms', 'JLT_M'),
    Assumed('track continuous force', 50.0, 30.0, 75.0, 'N', 'long pushes on tracks', 'TRACK_CT'),
    Assumed('working-limit fraction', 0.8, 0.7, 1.0, '-', 'planner margin only', ''),
)

CATALOG = Catalog(VERSION, DockSpec(), AssemblyOps(), UnitVariance(), FAMILIES, _build_variants(), INVENTORIES, SCARCE,
                  ASSUMED)

# boom on a pivot (E17): geometry fixed by the lattice (hub side port 50 mm + pivot 50 mm from the boom centre line)
# Designed nesting (D0069): the mates through which two modules overlap BY DESIGN, with the depth the catalogue geometry
# gives.  (type, port) -> (depth [m], what the catalogue says).  A mate through a port listed here may leave the two
# modules up to that deep inside each other at the zero pose; every other overlap of two modules of one body deeper
# than 1 mm is a geometry error and the simulator refuses the body (forge.sim.compile.zero_pose_overlaps).
# The depth is not free: it must equal what the variant's own port and envelope give (tests/sim/test_simf.py).
NESTING = {
    ('blade', 'back'): (0.025, "catalog_v1 E-term 'blade': the 'back' blank is at z = +0.050 m on a plate 0.150 m high "
                               "(envelope half height 0.075 m), so the module mated there sits 25 mm inside the plate outline"),
}


def nesting(key, port):
    """(depth [m], catalogue reference) of the designed nesting at `port` of type `key`, or None."""
    return NESTING.get((key, port))


BOOM = dict(lever=0.100, force_cap=400.0, parts=(('lin', 1), ('pivot', 3), ('hubH', 1)), length=0.200,
            sweep=_LIN.hi / 0.100)


# ------------------------------------------------------------------------------------------------ exports
def masses(face_m=FACE_M):
    """type -> kg for every variant, optionally at another face mass (the FACE_M sensitivity)."""
    return {v.key: round(v.content + v.n_faces * face_m + v.n_blanks * BLANK_M, 4) for v in CATALOG.variants}


def n_faces():
    return {v.key: v.n_faces for v in CATALOG.variants}


def analytic_types():
    return tuple(v.key for v in CATALOG.variants if v.analytic)


def analytic_fields():
    """Scalar values for forge.analytic.params.Params (field name -> value)."""
    d, a = CATALOG.dock, CATALOG.assembly
    jh = CATALOG.variant('JH16').act[0]
    lin = CATALOG.variant('lin')
    return dict(
        VERSION=VERSION, FACE_M=d.face_mass, CONN_M=d.bending, CONN_T=d.torsion, CONN_AX=d.axial, CONN_SH=d.shear,
        CONN_C=d.compression, FACE_K=d.stiffness, PITCH=PITCH, DOCK_TOL=d.tol_lateral,
        JH_PK16=jh.peak, JH_CT16=jh.cont, JH_W016=jh.w0, JH_HALF=CATALOG.variant('JH16').envelope[0] / 2,
        JL_PK=_JLB.peak, JL_CT=_JLB.cont, JL_DUTY=_JLB.duty20, JL_W0=_JLB.w0, JLT_M=CATALOG.variant('JLt').limit('off_axis_bending'),
        TAU_TH=TAU_TH, THERMAL=True,
        LIN_F=_LIN.peak, LIN_V0=_LIN.w0, LIN_V=_LIN.rated_speed, LIN_STROKE=_LIN.hi, LIN_SIDE_M=lin.limit('rod_side_moment'),
        LIN_LEN=lin.envelope[0], LIN_BEARING=lin.limit('rod_bearing_from_root'), LIN_BODY_COM=0.13,
        LIN_BODY_M=lin.limit('body_part_mass'), LIN_ROD_M=lin.limit('rod_part_mass'),
        WRIST_M=CATALOG.variant('wrist').limit('bending'),
        WHEEL_R=CATALOG.variant('wheel').limit('radius'), WHEEL_PK=_WHEEL.peak, WHEEL_CT=_WHEEL.cont, WHEEL_W0=_WHEEL.w0,
        MU_TRACTION=CATALOG.variant('wheel').limit('mu'), MU_TRACK=CATALOG.variant('track').limit('mu'),
        MU_FOOT=CATALOG.variant('foot').limit('mu'), TRACK_V=_TRACK.w0, TRACK_F=_TRACK.peak, TRACK_CT=_TRACK.cont,
        TRACK_NOSE=CATALOG.variant('track').limit('nose_axle_height'), TRACK_Z=0.075,
        CASTER_R=CATALOG.variant('caster').limit('wheel_radius'),
        GRIP_F=_GRIP.peak, GRIP_PAYLOAD=CATALOG.variant('grip').limit('payload'), CLAMP_MU=CATALOG.variant('grip').limit('pad_mu'),
        PACK_E_W=CATALOG.variant('packE').limit('power_w'), PACK_P_W=CATALOG.variant('packP').limit('power_w'),
        CORE_Z=DATUM, RACK_Z=d.rack_heights, BEAM_M0=2 * d.face_mass,
        T_ARM_ATTACH=a.t_arm_attach, T_DRIVE_DOCK=a.t_drive_dock, T_DETACH=a.t_detach, T_PICK=a.t_pick, T_STOW=a.t_stow,
        T_HELP=a.t_arm_attach, T_RAIL=a.t_rail_park, DOCK_SERVO=a.servo_arm, DOCK_SERVO_DRIVE=a.servo_drive,
        DOCK_P=a.p_dock, SEAT_F=d.seat_force, FIDUCIALS=d.fiducial,
        BOOM_A=BOOM['lever'], BOOM_F=BOOM['force_cap'], STEP_MODEL='statics', AXLE_SLOT=1, W4_BASE=0.20,
        CASTER=True, RAMP_PART='blade',
    )

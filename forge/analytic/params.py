"""Module catalogue as one parameter object for the analytic tier. SI units.

Two catalogue versions live side by side:
  v0 = P3 (docs/planning/P3_module_ecosystem.md), the values G0.5 was first run on;
  v1 = forge/spec/catalog_v1.py (P3 + the M0 review), built by params_v1().
The version switch is the environment variable FORGE_CATALOG ('v0' default, or 'v1'), read once at import.  It
selects what the module-level names P3, MASS, TYPES, TI, INV, BASE_PARTS mean; PARAMS_V0 and
PARAMS_V1 are always both available as objects.  (The name P3 is kept because every evaluator signature and the
simulator import it; under FORGE_CATALOG=v1 it is the v1 object.)
The assumed design values are fields so that the sensitivity runs only swap this object (scaled())."""
from dataclasses import dataclass, replace, fields
from functools import lru_cache
import math
import os

RPM = 2 * math.pi / 60


@lru_cache(maxsize=64)
def _mdict(pairs):
    return dict(pairs)


_V0_MASS = dict(core=0.70, packE=0.85, packP=0.81, JH16=0.85, JH9=0.85, JLb=0.40, JLt=0.40, lin=1.10,
                hubH=0.45, hubB=2.45, wheel=0.55, track=1.60, grip=0.62, gripS=0.62, wrist=0.25, cam=0.19,
                foot=0.15, hook=0.12, fork=0.35, blade=0.30, B200=0.18, B300=0.21, B400=0.24)
_V0_FACES = dict(core=6, packE=3, packP=3, JH16=2, JH9=2, JLb=2, JLt=2, lin=2, hubH=6, hubB=6, wheel=1, track=2, grip=1,
                 gripS=1, wrist=2, cam=1, foot=1, hook=1, fork=1, blade=1, B200=2, B300=2, B400=2)


@dataclass(frozen=True)
class Params:
    VERSION: str = 'v0'
    g: float = 9.81
    # F-100 face
    FACE_M: float = 0.06        # kg per face
    CONN_M: float = 25.0        # N m bending (ASSUMED design value)
    CONN_T: float = 15.0        # N m torsion
    CONN_AX: float = 720.0      # N tension
    CONN_SH: float = 400.0      # N shear
    CONN_C: float = 3000.0      # N compression
    FACE_K: float = 1500.0      # N m/rad per face
    PITCH: float = 0.10
    DOCK_TOL: float = 0.005     # m lateral acceptance
    # actuators
    JH_PK16: float = 38.0
    JH_CT16: float = 16.0
    JH_W016: float = 15 * RPM
    JH_HALF: float = 0.05       # port to axis [m] (v1: 0.10, the X8 needs two lattice cells)
    JL_PK: float = 10.6         # stall: end of the torque-speed line
    JL_CT: float = 3.5          # v0 ASSUMED (one third of stall); v1 vendor rating 2.12
    JL_DUTY: float = 10.6       # short-duty limit used by the 'pk' rating (v1: 20 s thermal rating)
    JL_W0: float = 30 * RPM
    JLT_M: float = 1e9          # off-axis bending rating of the twist joint (v1: 20 N m)
    TAU_TH: float = 200.0       # winding thermal time constant [s]
    THERMAL: bool = False       # v1: time-limited loads above the continuous rating follow the thermal model
    LIN_F: float = 667.0
    LIN_V0: float = 0.020       # no-load; 15 mm/s at 667 N is P3's quoted working point
    LIN_V: float = 0.015
    LIN_STROKE: float = 0.10
    LIN_SIDE_M: float = 8.0     # ASSUMED design value
    LIN_LEN: float = 0.20       # retracted port to port
    LIN_BEARING: float = 0.14   # rod bearing from the root port
    LIN_BODY_COM: float = 0.10
    LIN_BODY_M: float = 0.75
    LIN_ROD_M: float = 0.35
    WRIST_M: float = 10.0
    WHEEL_R: float = 0.075
    WHEEL_PK: float = 7.0
    WHEEL_CT: float = 7.0       # continuous wheel torque (v1: 1.46)
    WHEEL_W0: float = 60 * RPM
    MU_TRACTION: float = 0.9
    MU_TRACK: float = 1.0
    MU_FOOT: float = 1.0
    TRACK_V: float = 0.25
    TRACK_F: float = 150.0
    TRACK_CT: float = 150.0
    TRACK_NOSE: float = 0.09
    TRACK_Z: float = 0.05       # track unit CoM height
    CASTER_R: float = 0.04
    GRIP_F: float = 170.0
    GRIP_PAYLOAD: float = 5.0
    CLAMP_MU: float = 1.0       # friction of the gripper used as a clamp anchor (P3 E5 used 1.0; rigid pads are 0.5)
    PACK_E_W: float = 384.0
    PACK_P_W: float = 960.0
    # geometry of the base
    CORE_Z: float = 0.15        # height of the core centre = of the front port (v1: the 100 mm ground datum)
    RACK_Z: tuple = (0.05, 0.15)
    BEAM_M0: float = 0.12       # beam mass at zero length (two faces)
    AXLE_SLOT: int = 0          # position of the 4-wheel axle hub in the rear stack (v1: behind the first pack)
    W4_BASE: float = 0.10       # wheelbase of the 4-wheel base
    CASTER: bool = False        # v1: a 2-wheel base carries a caster as its third contact
    STEP_MODEL: str = 'p3'      # 'p3' = P3 E9 formulas; 'statics' = 4WD statics / CoM-over-edge (v1)
    RAMP_PART: str = 'B300'     # part a drivable ramp or bridge is laid from (v1: blade)
    # assembly (P3 s4.2; v1: fiducial servoing and a per-dock success probability)
    T_ARM_ATTACH: float = 31.0
    T_DRIVE_DOCK: float = 10.0
    T_DETACH: float = 5.0
    T_PICK: float = 13.0
    T_STOW: float = 14.0
    T_HELP: float = 31.0
    T_RAIL: float = 0.0         # park on / leave the powered depot rail
    DOCK_SERVO: float = 0.0
    DOCK_SERVO_DRIVE: float = 0.0
    DOCK_P: float = 1.0
    SEAT_F: float = 0.0         # N the handler must push with while the latch captures
    FIDUCIALS: bool = False     # faces carry fiducials the core camera reads
    # boom: linear actuator on a pivot
    BOOM_A: float = 0.10        # lever arm of the strut about the hinge
    BOOM_F: float = 400.0       # usable strut force (face shear cap)
    # winch (catalogue v1 C-winch; zeros = the catalogue has none).  Line force at the drum, line speed at the drum
    WINCH_PK: float = 0.0       # N stall: end of the force-speed line
    WINCH_CT: float = 0.0       # N continuous (thermal model above it: duty())
    WINCH_V0: float = 0.0       # m/s no-load line speed
    WINCH_LINE: float = 0.0     # m of line on the drum
    WINCH_BREAK: float = 0.0    # N line break load
    WINCH_CONE: float = 105.0   # deg, largest angle between the line and the fairlead (+x) axis: 90 over the lip plus
                                # the 15 deg swing guard of F12 (ASSUMED; the catalogue gives no fairlead limit)
    # typed-dock ablation (M0 review s6 alternative B): active masters on powered structural modules, passive plates
    # elsewhere; a passive-passive mate is illegal.  False = the genderless F-100 of the catalogue.
    TYPED_DOCK: bool = False
    DOCK_ACTIVE: tuple = ('core', 'packE', 'packP', 'JH16', 'JH9', 'JH3', 'JLb', 'JLt', 'lin')
    FACE_A: float = 0.0         # kg per active master / passive plate, set by typed()
    FACE_P: float = 0.0
    # A2 recalibration against the S1 simulator (D0022 / D0023).  All off = the rules G0.5 v1 and A1 ran on; v1 turns
    # them on in params_v1(); uncalibrated() turns them off again.
    FACE_AT_PAD: bool = False   # root face of a pitch-joint module checked at its pad centre, not at the joint axis
    JH_SPRING: float = 0.0      # N m/rad series spring of a J-H (0 = rigid): the loaded arm sags, reach grows (tipping)
    TRI_SUPPORT: bool = False   # 2 wheels + caster stand on a triangle: side tipping edge from tyre rim to caster
    LIN_SIDE_AT_BEARING: bool = False   # jack misalignment lever taken from the rod bearing, not from the root
    BOOM_LOOP: bool = False     # boom on a pivot: loop kinematics of the perpendicular strut (one-sided sweep)
    STEP_K_W: float = 1.0       # point factor on the static wheel step rule = crawl capability (band: mech.STEP_CRAWL)
    STEP_K_T: float = 1.0       # same for tracks
    # A3: assembly rules brought to the AS1 simulator (docs/experiments/AS1/REPORT.md requests 4, 5, 9).  Off = the
    # rules of A2; v1 turns them on in params_v1(); pre_a3() turns them off again.
    AXLE_EDGE: bool = False     # fore-aft tipping edges at the ground contacts: wheels at the axle (x = 0), rear at the
                                # caster / second axle; tracks at the end road rollers.  False = P3's 0.10 / 0.15 m
    TRACK_XF: float = 0.04      # m front road roller of a track ahead of the core centre (S1 track geometry)
    TRACK_XR: float = 0.12      # m rear road roller behind it
    CASTER_LIFO: bool = False   # a 2-wheel base that gives up its caster (any rear-stack change) is not self-realizable
    PARK_PROP: bool = False     # the depot has a prop that carries the rear of a 2-wheel base while its caster is off
    LATCH_DRAWIN: bool = False  # R3'': the latch draw-in seats a face brought into its capture zone (no arm push)
    DRAW_F: float = 0.0         # N draw-in force of the latch
    DRAW_STROKE: float = 0.0    # m draw-in stroke = axial depth of the capture zone
    PEDESTAL: bool = False      # tracked bodies use a pedestal cradle without rails (AS1): a tip face between the
                                # track noses reaches the dock datum, so the reach test starts at the core front port
    CRADLE_MU: float = 0.5      # friction of a part in its rack cradle (ASSUMED): the draw-in drags the part
    # A4: rules-v2 CANDIDATE (docs/experiments/A4/REPORT.md; D0045 queue, D0048 item 2).  All off / zero = rules-v1,
    # the A3 rules every result up to A4 ran on.  Nothing here is adopted: a correction enters rules-v2 only after the
    # held-out check HV1 (docs/experiments/HV1/PREREG.md).  Switched on by Params.rules(name) or FORGE_RULES.
    RULES: str = ''             # name of the rule set this object is ('' = the catalogue default, i.e. v0 or v1)
    BASE_STEP_STAB: str = ''    # '' off | 'best' | 'straight': a transition also needs the body to stand, appendage on,
                                # at its start and through every rear-stack (base-only) step; 'best' = in its best
                                # holdable pose, 'straight' = arm straight and level (the AS1 / AS2 docking pose)
    FOOT_SUPPORT: bool = False  # a pad foot at the arm tip that reaches the ground is a support (no forward tipping)
    FOOT_DROP: float = 0.0      # m the pad foot's contact lies below its port axis (catalogue: contact_below_port)
    SIDE_RIM: bool = False      # side tipping edge of a 4-wheel base at the outer tyre rim (0.1185 m), not 0.10 m
    T_TRANSIT: float = 0.0      # s transit of an arm attach / helper operation, INCLUDED in T_ARM_ATTACH and T_HELP
    T_PARK: float = 0.0         # s detach + carry to the cradle + back off, as measured; T_DETACH is set to it
    MASSES: tuple = tuple(sorted(_V0_MASS.items()))
    NFACES: tuple = tuple(sorted(_V0_FACES.items()))

    def jh(self, r):
        """HEBI X8 family: (peak, continuous, no-load speed) at gear ratio r."""
        return self.JH_PK16 * r / 16, self.JH_CT16 * r / 16, self.JH_W016 * 16 / r

    def beam_m(self, L):
        return self.BEAM_M0 + 0.30 * L

    def mass(self, k):
        return _mdict(self.MASSES)[k]

    @property
    def mass_table(self):
        return dict(self.MASSES)

    def duty(self, t):
        """Thermal model: factor on the continuous rating allowed for t seconds from cold."""
        t = max(float(t), 1e-3)
        return 1.0 / math.sqrt(1 - math.exp(-t / self.TAU_TH))

    def boom(self):
        """(holding torque, speed-line intercept torque, no-load speed, half sweep) of a boom on a pivot.
        BOOM_LOOP (A2, S1 calibration): the strut stands perpendicular to the boom, so its lever is
        a (cos th + sin th) and the rod pays a (sin th + 1 - cos th) for a rise th.  The torque keeps the smallest
        lever (a, at th = 0); the speed uses the sweep-average lever; the sweep is boom_range()."""
        a = self.BOOM_A
        if self.BOOM_LOOP:
            lo, hi = self.boom_range()
            k = (self.LIN_STROKE / a) / (hi - lo)
            return (self.BOOM_F * a, self.LIN_F * a / (1 - self.LIN_V / self.LIN_V0), self.LIN_V0 / (a * k), (hi - lo) / 2)
        return (self.BOOM_F * a, self.LIN_F * a / (1 - self.LIN_V / self.LIN_V0), self.LIN_V0 / a,
                self.LIN_STROKE / (2 * a))

    def boom_range(self):
        """(lowest, highest) boom angle from the horizontal [rad]."""
        a = self.BOOM_A
        if not self.BOOM_LOOP:
            h = self.LIN_STROKE / (2 * a)
            return -h, h
        lo, hi = 0.0, math.pi / 2                 # a (sin th + 1 - cos th) = stroke, monotone on [0, pi/2]
        for _ in range(60):
            mid = (lo + hi) / 2
            if a * (math.sin(mid) + 1 - math.cos(mid)) < self.LIN_STROKE: lo = mid
            else: hi = mid
        return 0.0, lo

    def uncalibrated(self):
        """The same catalogue with the A2 recalibration switched off (the rules of G0.5 v1 and A1)."""
        return replace(self, FACE_AT_PAD=False, JH_SPRING=0.0, TRI_SUPPORT=False, LIN_SIDE_AT_BEARING=False,
                       BOOM_LOOP=False, STEP_K_W=1.0, STEP_K_T=1.0).pre_a3()

    def pre_a3(self):
        """The same catalogue with the A3 assembly / tipping-edge rules switched off (the rules of A2)."""
        return replace(self, AXLE_EDGE=False, CASTER_LIFO=False, LATCH_DRAWIN=False, PEDESTAL=False)

    def a3(self, prop=False):
        """The A3 rules switched on (v1 only: needs the latch draw-in figures)."""
        return replace(self, AXLE_EDGE=True, CASTER_LIFO=True, LATCH_DRAWIN=self.DRAW_F > 0, PEDESTAL=True, PARK_PROP=prop)

    def rules(self, name):
        """This catalogue under a named rule set.  'v1' = the A3 rules (the v1 default, every A4 switch off);
        'v2c' = v1 plus every A4 candidate correction; 'v1+<c>+<c>...' = v1 plus the named corrections, one of
        base_stab, base_stab_straight, foot, rim, park, transit (see RULE_CORRECTIONS).  v1 catalogue only."""
        if self.VERSION != 'v1':
            raise ValueError('rule sets are defined on catalogue v1')
        base = replace(self, RULES='v1', **{k: v for k, v in _V1_RULE_DEFAULTS.items()})
        if name == 'v1':
            return base
        want = list(V2C) if name == 'v2c' else name.split('+')[1:]
        if name != 'v2c' and (not name.startswith('v1+') or not want):
            raise ValueError(f'unknown rule set {name!r}')
        kw = {}
        for c in want:
            if c not in RULE_CORRECTIONS:
                raise ValueError(f'unknown correction {c!r} in rule set {name!r}')
            kw.update(RULE_CORRECTIONS[c](base))
        return replace(base, RULES=name, **kw)

    def rules_sha(self):
        """12 hex digits over every field: two parameter objects with the same value give the same rule identity."""
        import hashlib
        return hashlib.sha256(repr(tuple((f.name, getattr(self, f.name)) for f in fields(self))).encode()).hexdigest()[:12]

    def with_face_mass(self, fm):
        d = fm - self.FACE_M
        nf = dict(self.NFACES)
        M = tuple(sorted((k, round(m + nf.get(k, 0) * d, 6)) for k, m in self.MASSES))
        return replace(self, FACE_M=fm, MASSES=M, BEAM_M0=self.BEAM_M0 + 2 * d, LIN_BODY_M=self.LIN_BODY_M + d,
                       LIN_ROD_M=self.LIN_ROD_M + d)

    def typed(self, active=None, k_active=201 / 151, k_passive=101 / 151):
        """The typed-dock ablation of this catalogue: TYPED_DOCK set and every face re-weighed (an active master is
        k_active x the genderless face, a passive plate k_passive x; defaults = the M0 review's QC-11 scaling,
        201 g / 101 g against 151 g).  `active` overrides the set of types that carry masters."""
        act = tuple(self.DOCK_ACTIVE if active is None else active)
        fa, fp = self.FACE_M * k_active, self.FACE_M * k_passive
        nf = dict(self.NFACES)
        M = tuple(sorted((k, round(m + nf.get(k, 0) * ((fa if k in act else fp) - self.FACE_M), 6)) for k, m in self.MASSES))
        dl = (fa if 'lin' in act else fp) - self.FACE_M
        return replace(self, TYPED_DOCK=True, DOCK_ACTIVE=act, FACE_A=fa, FACE_P=fp, MASSES=M, BEAM_M0=self.BEAM_M0 + 2 * (fp - self.FACE_M),
                       LIN_BODY_M=self.LIN_BODY_M + dl, LIN_ROD_M=self.LIN_ROD_M + dl)

    def scaled(self, **kw):
        kw = dict(kw)
        fm = kw.pop('FACE_M', None)
        if 'JL_CT' in kw and self.THERMAL and 'JL_DUTY' not in kw:
            kw['JL_DUTY'] = kw['JL_CT']                  # the 20 s rating is derived from the continuous one
        P = replace(self, **{k: getattr(self, k) * v for k, v in kw.items()})
        return P if fm is None else P.with_face_mass(self.FACE_M * fm)


_V0_TYPES = ['core', 'packE', 'packP', 'JH16', 'JH9', 'JLb', 'JLt', 'lin', 'B200', 'B300', 'B400', 'hubH', 'hubB',
             'wheel', 'track', 'grip', 'gripS', 'wrist', 'cam', 'foot', 'hook', 'fork', 'blade']
# P3 s6 default inventories. Large: JH r=3, omni wheels and lidar are outside the enumerated type set and dropped;
# its 10 "mixed" beams are taken as 3/4/3 of 200/300/400.
_V0_INV = dict(
    small=dict(core=1, packE=1, JH16=1, JLb=1, JLt=1, lin=1, B300=2, wheel=2, grip=1, foot=1),
    medium=dict(core=2, packE=2, packP=1, JH16=1, JH9=1, JLb=3, JLt=1, lin=2, B200=1, B300=2, B400=1, hubH=1,
                hubB=1, wheel=4, track=2, grip=1, wrist=1, cam=1, foot=2, hook=1),
    large=dict(core=6, packE=5, packP=3, JH16=2, JH9=1, JLb=8, JLt=4, lin=4, B200=3, B300=4, B400=3, hubH=4,
               hubB=2, wheel=8, track=4, grip=2, gripS=1, wrist=2, cam=2, foot=3, hook=1, fork=1, blade=1),
)
_V0_BASE_PARTS = {'core', 'packE', 'packP', 'hubH', 'hubB', 'wheel', 'track', 'foot', 'cam'}  # drive-dock class

PARAMS_V0 = Params()


STEP_POINT = dict(wheel=1.00, track=0.82)      # = mech.STEP_CRAWL[...][1] (asserted in tests; mech imports this module)


def mech_step(kind):
    return STEP_POINT[kind]


GRAMMAR_EXTRA = ('winch',)     # catalogue types the body grammar enumerates although the catalogue still flags them
                               # analytic=False (A1: winch as a line tool).  Appended last: older columns keep their index


def params_v1():
    """Build the v1 parameter object, type list and inventories from forge/spec/catalog_v1.py."""
    from forge.spec import catalog_v1 as C
    f = C.analytic_fields()
    types = _V0_TYPES + [t for t in C.analytic_types() if t not in _V0_TYPES]       # v0 columns keep their index
    types += [t for t in GRAMMAR_EXTRA if t not in types]
    w = C.CATALOG.variant('winch')
    f.update(WINCH_PK=w.act[0].peak, WINCH_CT=w.act[0].cont, WINCH_V0=w.act[0].w0, WINCH_LINE=w.limit('line_length'),
             WINCH_BREAK=w.limit('line_break'))
    # A2 recalibration (S1 calibration.csv, D0022 / D0023); the step point factors are the middle of the crawl band
    f.update(FACE_AT_PAD=True, JH_SPRING=C.CATALOG.variant('JH16').act[0].spring, TRI_SUPPORT=True,
             LIN_SIDE_AT_BEARING=True, BOOM_LOOP=True, STEP_K_W=mech_step('wheel'), STEP_K_T=mech_step('track'))
    # A3: the S1 latch (capture zone, force-limited draw-in)
    f.update(DRAW_F=C.CATALOG.dock.drawin_force, DRAW_STROKE=C.CATALOG.dock.drawin_stroke,
             AXLE_EDGE=True, CASTER_LIFO=True, LATCH_DRAWIN=True, PEDESTAL=True)
    m, nf = C.masses(), C.n_faces()
    names = {x.name for x in fields(Params)}
    assert set(f) <= names, set(f) - names
    f.update(RULES='v1', FOOT_DROP=C.CATALOG.variant('foot').limit('contact_below_port'))
    P = Params(MASSES=tuple(sorted((t, m[t]) for t in types)), NFACES=tuple(sorted((t, nf[t]) for t in types)), **f)
    inv = {name: {t: n for t, n in items if t in types} for name, items in C.INVENTORIES}
    return P, types, inv, _V0_BASE_PARTS | {'caster'}


# ---- A4: rule sets on catalogue v1 --------------------------------------------------------------------------------
# Measured in the simulator with the contact hooks on (docs/experiments/AS2/data, recomputed by
# docs/experiments/A4/charges.py; in-sample for these figures, so they are a candidate until HV1 has checked them):
T_PARK_SIM = 42.9       # s detach + park, home to done: median of 10 trials (27.1-52.7 s); catalogue charge 5 s
T_TRANSIT_SIM = 60.5    # s arm attach, total minus the local part: median of 13 gripper attaches (52.1-62.4 s)
_V1_RULE_DEFAULTS = dict(BASE_STEP_STAB='', FOOT_SUPPORT=False, SIDE_RIM=False, T_TRANSIT=0.0, T_PARK=0.0)
RULE_CORRECTIONS = dict(
    base_stab=lambda P: dict(BASE_STEP_STAB='best'),
    base_stab_straight=lambda P: dict(BASE_STEP_STAB='straight'),
    foot=lambda P: dict(FOOT_SUPPORT=True),
    rim=lambda P: dict(SIDE_RIM=True),
    park=lambda P: dict(T_DETACH=T_PARK_SIM, T_PARK=T_PARK_SIM),
    transit=lambda P: dict(T_ARM_ATTACH=P.T_ARM_ATTACH + T_TRANSIT_SIM, T_HELP=P.T_HELP + T_TRANSIT_SIM, T_TRANSIT=T_TRANSIT_SIM),
)
V2C = ('base_stab', 'foot', 'rim', 'park', 'transit')        # the rules-v2 candidate = v1 + these

PARAMS_V1, _V1_TYPES, _V1_INV, _V1_BASE_PARTS = params_v1()

CATALOG_VERSION = os.environ.get('FORGE_CATALOG', 'v0')
if CATALOG_VERSION not in ('v0', 'v1'):
    raise ValueError(f'FORGE_CATALOG must be v0 or v1, got {CATALOG_VERSION!r}')
# FORGE_RULES selects the rule set the module-level P3 stands for under FORGE_CATALOG=v1 ('v1' default; 'v2c' or
# 'v1+<correction>...' = the A4 candidates, see Params.rules).  Read once at import, like the catalogue.
RULES_VERSION = os.environ.get('FORGE_RULES', 'v1' if CATALOG_VERSION == 'v1' else 'v0')
if CATALOG_VERSION == 'v1':
    P3 = PARAMS_V1 if RULES_VERSION == 'v1' else PARAMS_V1.rules(RULES_VERSION)
    TYPES, INV, BASE_PARTS = list(_V1_TYPES), _V1_INV, _V1_BASE_PARTS
    assert RULES_VERSION != 'v1' or PARAMS_V1.rules('v1') == PARAMS_V1
elif RULES_VERSION != 'v0':
    raise ValueError('FORGE_RULES needs FORGE_CATALOG=v1')
else:
    P3, TYPES, INV, BASE_PARTS = PARAMS_V0, list(_V0_TYPES), _V0_INV, _V0_BASE_PARTS
ACTIVE = P3
MASS = P3.mass_table

# module types = columns of every bill-of-materials vector
TI = {t: i for i, t in enumerate(TYPES)}
# SCARCE / SCARCE_IDX (a fixed scarce-type list) and BODY_CAP (a per-robot part cap with core = 1, i.e. one core per
# body) were removed in the 2026-12 restart (docs/LESSONS.md, Quarantined).  Callers pass scarce types or caps.


def inv_vec(d):
    import numpy as np
    v = np.zeros(len(TYPES), dtype=np.int16)
    for k, n in d.items():
        v[TI[k]] = n
    return v


def pad_bill(bill):
    """Bring a stored bill table [n, k <= len(TYPES)] to the current number of type columns (new types are appended
    last, so a table written before a type was added is completed with zeros)."""
    import numpy as np
    bill = np.asarray(bill)
    if bill.shape[-1] == len(TYPES):
        return bill
    assert bill.shape[-1] < len(TYPES), 'bill table is wider than the type list'
    out = np.zeros(bill.shape[:-1] + (len(TYPES),), bill.dtype)
    out[..., :bill.shape[-1]] = bill
    return out

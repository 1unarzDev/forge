"""Catalogue v2: self-mobile mecanum base modules (each base is a core) on top of the v1 attachment families.

Every base drives itself, so bodies self-dock (owner decision 12-05). Bases merge side by side on a square grid of
pitch BASE_PITCH (4 side F-faces) and stack through a top and a bottom face. Attachments (lifter, arm chain,
gripper, deck, sensors, lights, packs) come from catalogue v1 (`catalog_v1.py`) and sit on top faces.

Sources per value in docs/SOURCES.md; (S) sourced, (R) retailer, (D) derived, (A) assumed and swept.
"""

import math
from dataclasses import dataclass, field, replace

from forge.spec import catalog_v1 as v1

G = 9.81
RPM = 2 * math.pi / 60
KGCM = G / 100.0                       # 1 kg·cm in N·m
FACE_M = v1.FACE_M                     # 130 g per F-face (D, see SOURCES)


@dataclass(frozen=True)
class Gearmotor:
    """A linear speed-torque line at nominal voltage: w = w_nl (1 - tau / tau_stall)."""
    key: str
    w_nl: float                        # rad/s at the output, no load
    tau_stall: float                   # N·m at the output
    i_stall: float                     # A
    i_nl: float                        # A
    volt: float                        # V nominal
    mass: float                        # kg
    cont_frac: float = 0.25            # continuous torque as a share of stall (A, swept 0.2-0.35)
    source: str = ''

    @property
    def tau_cont(self):
        return self.cont_frac * self.tau_stall

    @property
    def kt(self):                       # N·m/A at the output (gear losses folded in)
        return self.tau_stall / max(self.i_stall - self.i_nl, 1e-9)


# goBILDA 5203 Yellow Jacket ratio ladder at 12 V (S: goBILDA product pages, verified 2026-12-06,
# docs/scouting/lit_2026-12.md): (ratio, no-load rpm, stall kg·cm, mass g). All ratios: 0.25 A no load, 9.2 A stall.
_YJ = ((13.7, 435, 18.7, 438), (19.2, 312, 24.3, 437), (26.9, 223, 38.0, 437), (50.9, 117, 68.4, 481),
       (71.2, 84, 93.6, 486))
MOTORS = {f'yj{rpm}': Gearmotor(f'yj{rpm}', rpm * RPM, kgcm * KGCM, 9.2, 0.25, 12.0, g / 1000.0,
                                source='goBILDA 5203 product page (S)') for _, rpm, kgcm, g in _YJ}


@dataclass(frozen=True)
class Wheel:
    key: str
    radius: float                      # m
    mass: float                        # kg
    load_rating: float                 # kg per wheel (retailer)
    kind: str = 'mecanum'              # mecanum (45 deg rollers) | conventional | track
    roller_deg: float = 45.0
    mu: float = 0.6                    # roller on dry concrete (S range 0.31-0.75, swept)
    c_rr: float = 0.04                 # rolling resistance (A, swept 0.02-0.08; mecanum > conventional)
    eta_strafe: float = 0.8            # strafe vs forward efficiency (A: no source found, swept 0.6-1.0)
    source: str = ''
    mu_scale: float = 1.0              # per-unit tread factor on the surface mu (unit variance, wear, wheel faults;
                                       # forge/exec/faults.py); 1.0 = nominal


WHEELS = {
    # Nexus 14162L 100 mm aluminium mecanum: 400 g, 15 kg/wheel (R, retailer rating), 9 PP+PE rollers.
    # mu: PU roller kinetic COF on concrete 0.31-0.75 rising with load (Sonawane 2015, thesis quality); 0.6 nominal.
    'mec100': Wheel('mec100', 0.050, 0.40, 15.0, source='Nexus 14162L (R); mu Sonawane 2015 (S, range swept)'),
    'big200': Wheel('big200', 0.100, 0.55, 30.0, kind='conventional', roller_deg=0.0, mu=0.8, c_rr=0.03,
                    eta_strafe=0.0, source='PROVISIONAL large pneumatic wheel for rough ground'),
}


@dataclass(frozen=True)
class BaseVariant:
    """One self-mobile base module: 4 driven wheels at (+-wx, +-wy), controller (core), pack, 6 F-faces."""
    key: str
    motor: Gearmotor
    wheel: Wheel
    pitch: float = 0.30                # grid pitch = footprint side [m] (A)
    height: float = 0.12               # deck height above floor [m] (A)
    wx: float = 0.105                  # wheel contact half-spacing, x and y [m] (A)
    wy: float = 0.105
    m_frame: float = 1.20              # chassis plate and frame [kg] (A)
    m_ctrl: float = 0.30               # controller, IMU, radio, camera [kg] (A)
    pack_wh: float = 140.0             # 3S4P 35E: 10.8 V x 13.0 Ah at 1C (D from Samsung SDI spec v1.1: 3.6 V, 3250 mAh @1C)
    m_pack: float = 0.75               # 12 cells x <=50 g + case/BMS 0.15 kg (S/A)
    n_faces: int = 6
    p_idle: float = 6.0                # W controller + sensors idle (A, swept 3-12)
    eta_drive: float = 0.80            # gearbox already in the motor curve; this is wiring/driver/converter (A)
    com_z: float = 0.07                # chassis CoM height [m] (A)

    @property
    def mass(self):
        return (4 * (self.motor.mass + self.wheel.mass) + self.m_frame + self.m_ctrl + self.m_pack
                + self.n_faces * FACE_M)

    @property
    def wheels_xy(self):
        return ((self.wx, self.wy), (self.wx, -self.wy), (-self.wx, self.wy), (-self.wx, -self.wy))


BASES = {
    'Bm312': BaseVariant('Bm312', MOTORS['yj312'], WHEELS['mec100']),     # default: balanced
    'Bm435': BaseVariant('Bm435', MOTORS['yj435'], WHEELS['mec100']),     # fast, weak
    'Bm117': BaseVariant('Bm117', MOTORS['yj117'], WHEELS['mec100']),     # slow, strong
    'Bbig': BaseVariant('Bbig', MOTORS['yj117'], WHEELS['big200'], height=0.20, com_z=0.12),
}


@dataclass(frozen=True)
class Attachment:
    """A top-face attachment, summarised for the capability layer. Detailed chains use catalogue v1 statics."""
    key: str
    mass: float
    height: float                      # added height when stowed [m]
    com_z: float                       # CoM above the deck when stowed [m]
    slots: int = 0                     # payload slots it adds
    lift_force: float = 0.0            # N (lifter)
    lift_stroke: float = 0.0           # m
    lift_speed: float = 0.0            # m/s at rated load
    grip_payload: float = 0.0          # kg
    source: str = ''


ATTACH = {
    # lifter: PA-14 667 N, 100-200 mm stroke (v1 L-lin), in a scissor/guide frame (frame mass A)
    'lifter': Attachment('lifter', v1.CATALOG.variant('lin').mass + 0.6, 0.12, 0.06, slots=1, lift_force=667.0,
                         lift_stroke=0.30, lift_speed=0.007, source='PA-14 (S) + scissor frame (A)'),
    'deck': Attachment('deck', 0.5, 0.03, 0.015, slots=2, source='A'),
    'gripper': Attachment('gripper', v1.CATALOG.variant('grip').mass, 0.15, 0.07, grip_payload=5.0,
                          source='RH-P12-RN (S)'),
    'camera': Attachment('camera', v1.CATALOG.variant('cam').mass, 0.06, 0.03, source='D435 (S)'),
    # detachable arm (#17f): JLt yaw + JH16 shoulder + B300 + JH9 elbow + B200 + RH-P12-RN gripper, catalogue v1 masses
    # (4.02 kg); stowed folded flat over the deck: 0.30 m tall, CoM 0.20 m (A). Reach / payload / tip: forge/cap/arm.py
    'arm': Attachment('arm', sum(v1.CATALOG.variant(k).mass for k in ('JLt', 'JH16', 'B300', 'JH9', 'B200', 'grip')),
                      0.30, 0.20, grip_payload=5.0, source='HEBI X8-16 / X8-9, XM540, RH-P12-RN (S); stowed pose (A)'),
    'light': Attachment('light', 0.35, 0.05, 0.025, source='A (lumen arrangement layer)'),
    'pack': Attachment('pack', v1.CATALOG.variant('packE').mass, 0.10, 0.05, source='35E (S)'),
}

SLOTS_BARE_BASE = 1                    # a bare top face carries one tote (A)
SIDE_MOUNT = ('camera', 'light')       # mounted on a side mast: they leave the top face free (A)
TOTE_MAX_KG = 10.0                     # one slot's item limit (A)


@dataclass(frozen=True)
class Connector:
    """Break loads of one mated face pair, by connector class. The interaction is forge/sim/connector.py's (the
    CRANE-AC latch monitor uses the same): u = max(tension/T + bending/B + torsion/Q, shear/S, compression/C), with
    bending the vector sum of the two in-plane moments. Stiffnesses only split load between the faces of a loop
    (blocks); for trees (rows, L-shapes) the face loads do not depend on them."""
    key: str
    tension: float                     # N
    shear: float                       # N
    bending: float                     # N·m
    torsion: float                     # N·m
    compression: float                 # N
    source: str = ''
    k_bend: float = v1.DockSpec().stiffness         # N·m/rad per pair (catalogue v1 F-100, A)
    face_mass: float = FACE_M          # kg per face (half of a coupled pair); bases carry n_faces of these
    fail_mult: float = 1.0             # tested failure load / rated load (1.0 = rated value is the break value)
    hook_square: float = v1.DockSpec().hook_square  # m: 4 hooks on this square give the axial/shear/torsion ratios

    def utilisation(self, tension, shear, bending, torsion, compression=0.0):
        import numpy as _np
        return _np.maximum.reduce([_np.maximum(tension, 0.0) / self.tension + _np.abs(bending) / self.bending
                                   + _np.abs(torsion) / self.torsion, _np.abs(shear) / self.shear,
                                   _np.maximum(compression, 0.0) / self.compression])

    @property
    def stiffness(self):
        """(axial, shear, shear, torsion, bending, bending) per pair, face frame (normal first). 4 hooks at the corners
        of a square of side s: k_axial = 4 k_bend / s^2, k_torsion = k_axial s^2 / 2 = 2 k_bend (D); k_shear = k_axial
        (A, swept 0.1-1 x: only loops feel it)."""
        ka = 4 * self.k_bend / self.hook_square ** 2
        return (ka, ka, ka, 2 * self.k_bend, self.k_bend, self.k_bend)


_DS = v1.DockSpec()
CONNECTORS = {
    # catalogue nominal F-100 (4-hook model inside the hooked class): ASSUMED, docs/SOURCES.md "Catalogue nominal
    # face break loads" (tension 720, shear 400, bending 25, torsion 15; compression 3000 = catalogue v1 DockSpec)
    'f100_assumed': Connector('f100_assumed', _DS.axial, _DS.shear, _DS.bending, _DS.torsion, _DS.compression,
                              source='catalogue v1 DockSpec F-100 (A, SOURCES "Catalogue nominal face break loads")'),
    # HOTDOCK: 3.0 kN / 300 N·m tested (8 kN / 600 N·m design max), vendor page (S, SOURCES "Face strength").
    # The tested force is applied as tension and shear alike, the tested moment as bending and torsion alike (A: the
    # vendor gives one force and one moment; range down to half of each for the off-axis directions).
    'hotdock': Connector('hotdock', 3000.0, 3000.0, 300.0, 300.0, 3000.0, face_mass=1.36,
                         source='HOTDOCK vendor page 3.0 kN / 300 N·m tested (S); same in every direction (A)'),
    # SMORES-EP electro-permanent face: 88.4 N pull-off and 1.8 N·m per face (S: Tosun et al. IROS 2016, SOURCES
    # "Face strength"). Torsion = the sourced 1.8 N·m (A, 0.9-1.8); shear = friction of the clamped plates,
    # 0.5 x 88.4 N (A, friction 0.3-0.8); compression is plate bearing at the F-100 value (A, never binding here).
    'smores_ep': Connector('smores_ep', 88.4, 0.5 * 88.4, 1.8, 1.8, _DS.compression,
                           source='SMORES-EP EP-Face 88.4 N / 1.8 N·m (S, Tosun 2016); shear, torsion (A)'),
    # ATI QC-series tool changers (ATI Quick-Change catalogue, quick-view table and model pages, S): rated = locking
    # force (tension; shear taken equal, A) and static moment capacity X/Y (bending) and Z (torsion); face mass =
    # half the coupled weight; dynamic capacity 3x static, tested failure 10-12x the X/Y static moment (S) ->
    # fail_mult 10 (the planner still works to the rated value; only a real break uses fail_mult).
    # Pneumatic at 5.5 bar on the arm; an electrically actuated face of the same mass is ASSUMED equivalent.
    'qc11': Connector('qc11', 1100.0, 1100.0, 25.0, 34.0, _DS.compression, face_mass=0.105, fail_mult=10.0,
                      source='ATI QC-11: 1100 N, 25 / 34 N·m, 0.21 kg coupled (S); shear = lock force (A)'),
    'qc20': Connector('qc20', 2300.0, 2300.0, 56.0, 78.0, _DS.compression, face_mass=0.41, fail_mult=10.0,
                      source='ATI QC-20: 2300 N, 56 / 78 N·m, 0.82 kg coupled (S); shear = lock force (A)'),
    'qc40': Connector('qc40', 4500.0, 4500.0, 160.0, 220.0, 4500.0, face_mass=0.86, fail_mult=10.0,
                      source='ATI QC-40: 4500 N, 160 / 220 N·m, 1.72 kg coupled (S); shear = lock force (A)'),
}

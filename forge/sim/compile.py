"""Scene compiler: Morph + catalogue + environment -> MJCF -> MjModel (+ metadata keyed by unit id).

Each connected assembly becomes one kinematic tree ("fused" tier-1 form): a mated module is a jointless child body,
so the connection is exactly rigid and its wrench is read by a force/torque sensor pair at the child's port site,
directly in the connector frame (x = face normal). Mates that would close a loop become weld equalities."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import hashlib, math, os
import numpy as np
import mujoco
from .spec import catalog, V_BUS, ModuleSpec
from .morph import Morph, Mate, mate_transform
from . import friction as _fr

V1_LOOP_SOLREF = 0.004   # s, time constant of a v1 loop-closing weld (= 2 x the T1 timestep)
PAD_DAMPING_ONLY = True
PAD_TC_STEPS = 2.0      # pad contact time constant >= this many timesteps (MuJoCo's own floor, refsafe)
WINCH_HOUSING_STOP = True   # the end of a winch line collides with the housing of its own winch (see _Builder.module)
WINCH_LINE_MIN = 0.0185     # m, line length at which the bob (sphere, 20 mm) touches the fairlead face (shell at 48.5 mm)
WINCH_DRUM_MODEL = True     # the winch drive turns a drum; the line is a pull-only limit between drum and line end (see drive_xml)
WINCH_REEL_SLACK = 0.05     # m, length of the drum-side segment of the reel tendon when the whole line is paid out (geometry
                            # of the construction only: it keeps that segment from reaching zero length; no physical meaning)
WINCH_SWAY_ZETA = 0.005     # damping ratio of the swing of what hangs on a winch line: 0.1 % to 0.5 % of critical measured on
                            # ship-crane loads (Todd, Vohra, Leban, Oceans '97, 2:1230-1236, as reported by Masoud, PhD
                            # thesis, Virginia Tech 2000, ch. 2: 'combined joint friction and air resistance'); upper end
OVERLAP_LIMIT = 0.001       # m: two modules of one body deeper inside each other than this at the zero pose, without a
                            # nesting the catalogue declares, is a geometry error (D0069; see zero_pose_overlaps)
_WORLD = '\0world'       # union-find node of the world in the v1 spanning forest (Scene.fixed units hang from it)
MOUNT_SOLREF = 0.004     # s, time constant of the weld that holds a compliantly mounted fixed assembly (Scene.mount)
THERMAL_TRIP = 75.0   # K over ambient: the dcmotor thermal state (data.act) at which a drive is tripped
ASSETS = os.path.join(os.path.dirname(__file__), 'assets')
STICK = 'solimpfriction="0.9999 0.9999 0.001" solreffriction="0.004 1"'   # Coulomb joints that must not creep (S0 b, S2)
AX = {'x': '0.7071068 0 0.7071068 0', 'y': '0.7071068 -0.7071068 0 0', 'z': '1 0 0 0'}   # geom z-axis -> module axis
ROLLQ = ['1 0 0 0', '0.7071068 0.7071068 0 0', '0 1 0 0', '0.7071068 -0.7071068 0 0']
COL = {'J-H': '.85 .35 .2 1', 'J-L': '.95 .65 .2 1', 'S-beam': '.7 .72 .75 1', 'X-core': '.2 .35 .6 1',
       'P-pack': '.25 .6 .35 1', 'S-hub': '.5 .5 .55 1', 'W-wheel': '.15 .15 .15 1', 'T-track': '.2 .2 .2 1',
       'G-grip': '.6 .3 .6 1', 'L-lin': '.3 .6 .7 1', 'K-wrist': '.9 .85 .4 1', 'V-sense': '.1 .1 .1 1',
       'E-term': '.55 .4 .3 1'}


@dataclass(frozen=True)
class SimOptions:
    """Frozen solver settings; part of every result hash. T1 = batch tier, T2 = refined audit settings."""
    dt: float = 0.002
    integrator: str = 'implicitfast'
    cone: str = 'elliptic'
    impratio: float = 10.0
    noslip: int = 0              # hard Coulomb pass after the main solve. It removes friction creep (V0-3, V0-4) but under
                                 # driven wheels it corrupts the contact forces: drawbar pull 0.65 instead of 0.95 x mu m g
                                 # (S2, dev_drawbar.py). Off by default; only for scenes without driven wheels.
    iterations: int = 100
    tolerance: float = 1e-8
    env_mu: float = 0.3          # friction of two surfaces that declare none; a declared mu governs, the lower of two
                                 # declared ones wins (forge.sim.friction)
    kp_per_peak: float = 40.0    # position servo: peak torque reached at 1/40 rad of error
    kd_ratio: float = 0.05       # kd = kd_ratio * kp  [s]
    weld_solref: tuple = (0.01, 1.0)
    sensors: bool = True
    visual: bool = False         # attach CAD visual meshes from forge/sim/assets when present
    gravity: tuple = (0.0, 0.0, -9.81)   # set here, not on the compiled model: a recompile rebuilds from these options
    thermal_tc: float = 40.0     # winding thermal time constant [s]; holding the continuous rating settles at THERMAL_TRIP
    contact_tc: float = 0.008    # s, contact reference time constant (geom solref), the same at every tier. MuJoCo's
                                 # default 0.02 lets a gripped part lag an accelerating gripper (4 mm / 60 s carried);
                                 # below 3.5 x dt (2 ms) the jaws of a loaded gripper chatter (S2, dev_chatter.py)
    pad_tc: float | None = None  # s, DAMPING time constant of the gripper-pad contacts (finger pads of G-grip modules;
                                 # never below PAD_TC_STEPS x dt); their stiffness stays that of contact_tc.  None = the
                                 # global contact reference (default, D0056 R2).  It was 4 ms for a while (S3E) to cut
                                 # the drift of a carried part, a_c (1 / b - dt / 2) with b = 2 / (0.95 tc): that drift
                                 # is now removed at its source at any tc (forge.sim.grasp PadStiction.mid completes
                                 # the pad friction rows with the velocity-product term the engine leaves out), so no
                                 # pad constant is needed for it.  What a shorter pad damping still buys: half the
                                 # reversible lag of a part behind a moving wrist (docs/experiments/S3E/SIMC.md).
    friction_ref: tuple = ()     # rows (contact class, friction reference time constant [s]); () = the friction rows
                                 # keep the contact reference (contact_tc), as the engine sets them.  Classes
                                 # (forge.sim.episode.contact_classes): 'roll' wheel and track-roller cylinders, 'glide'
                                 # the caster ball, 'part' every other robot geom (also robot on robot), 'object'
                                 # movable environment bodies; gripper modules are never touched (their pads have
                                 # PadStiction).  Applied by the episode loop on the friction rows' reference, not
                                 # by explicit pairs (Episode._convective; D0079 / D0081, SIM-F ticket T14): a contact
                                 # sliding faster than v* = (1 + mu^2 / impratio) (1 - d) / d x g / (mu b),
                                 # b = 2 / (0.95 tc), cannot stay closed; v* grows with this constant, the creep of a
                                 # held load grows with it and falls with impratio (docs/experiments/S3E/SIMF.md).
    friction_sat: bool = False   # T14 / D0096, D0097, off by default; NOT adopted (D0100: fails SIMF 6.8 (b) and (e)), kept as an option.  The friction rows of a sliding contact get a
                                 # reference the cone can meet (Episode._friction_sat, between the two halves of the
                                 # step).  The engine's reference -b u asks that slip be removed within the contact
                                 # time constant; a sliding contact cannot, and what is left over (j_t, row
                                 # acceleration minus reference) enters the normal force through the elliptic cone:
                                 # N = D / (1 + mu^2 / impratio) (mu |j_t| - j_n).  Above v* (5 mm/s at mu 0.9) that
                                 # is more than the load and the contact chatters open.  With the option the reference
                                 # of a contact that slides is moved to where j_t sits just outside the stick
                                 # boundary D_t |j_t| = mu D_n (-j_n), so friction is mu N against the slip and the
                                 # normal force is that of the normal row (within FRICTION_SAT_TOL).  A contact that
                                 # sticks, or whose slip the engine's reference can remove, is not touched: creep,
                                 # parking and impratio are what they were (docs/experiments/S3E/SIMF.md 6.6, 6.7).
    term_skip: tuple = ()        # contact classes (as in friction_ref) whose friction rows do not get the loop's
                                 # velocity-product term (Episode._convective).  For 'roll' the term is only the
                                 # scrub of the rim points; once the friction reference is long it is of the size of
                                 # the reference itself and turns the friction force of a scrubbing wheel away from
                                 # the slip (D0082 arm C').  Empty: every non-pad row gets the term.
    joint_collide: bool = True   # catalogue v1: parts one joint apart collide like any other pair.  The engine's default
                                 # (filterparent) drops every pair of bodies whose rigid groups are parent and child, i.e.
                                 # everything on the two sides of ONE joint: a pack swung on a J-L passed 38 mm into the
                                 # track beside it, a gripper 66 mm into a pack, with no contact (SIM-D ticket T11).  At a
                                 # break the two became separate bodies, the contact came alive at that depth and threw
                                 # them apart (up to 15.9 J gained).  Parts of one module and mated modules keep their
                                 # explicit excludes; with those, none of 300 random bodies has a new contact at the
                                 # zero pose (two touch at 0.0 mm).  v0 has no mate excludes and keeps the engine default.
    face_k: float = 1500.0       # N m/rad, bending/torsion compliance of an F-100 face (Params.FACE_K). Applied only to the
                                 # faces of a closed loop with no joint in it (v1): a rigid tree closed by a weld puts no
                                 # load in the weld (S2 F3). A loop that runs through a joint keeps rigid faces.
    multi_contact: bool = True   # the engine's multi-contact pass for convex pairs (multiccd; engine default: on).  KNOWN
                                 # ENGINE DEFECT, MuJoCo 4.1.0: for a cylinder that touches a box near an edge (a track
                                 # roller or a wheel against a housing) the extra points of this pass are wrong: 0.07 mm
                                 # of true overlap came back as two contacts 61.7 mm deep with the normal along another
                                 # face of the box, 0.38 mm as 49.1 mm, 2.4 mm as 22.3 mm (canary bodies 190, 185, 179 of
                                 # 300; the engine's own distance query mj_geomDistance and the single-contact pass agree
                                 # on the small value; tests/sim/test_simf.py holds the poses in a two-geom model).
                                 # False switches the pass off for catalogue v1 scenes (one contact per convex pair, at
                                 # the geometric depth) and removes those readings, but it is NOT the default: the same
                                 # pass gives a wheel on a box its second contact point, and without it conv_gap changes
                                 # (T1 0.1270 -> 0.1255 m, T2 0.1333 -> 0.1286 m, 'ragged_edge' at 400 iterations: FAIL)
                                 # and conv_step moves (campaigns forge-simf-3, -4; docs/experiments/S3E/SIMF.md).

    roll_proxy: bool = True      # catalogue v1 (D0075): the cylinders of wheels and track rollers collide with the
                                 # ENVIRONMENT as cylinders (a wheel on a box edge keeps the engine's second contact
                                 # point: conv_gap, conv_step, traction untouched) and with ROBOT PARTS through capsules
                                 # drawn inside them (_roll_proxy), selected by contact bitmask.  Why: the engine's
                                 # cylinder-box routine reports false depths near a box edge (multi_contact above; 2 to 3
                                 # of 4000 random touching poses, up to 99 mm: docs/experiments/S3E/simf/proxy_scan.py),
                                 # the capsule-box routine is analytic and does not (0 of 4000).  A wheel or roller
                                 # against a robot part is an incidental contact, not a rolling one, so its rounded rim
                                 # costs nothing that is measured.  False = cylinders against everything, as before.

    friction_pair_ref: tuple = ()  # SIM-F reproducer option, off by default, NOT the simulator's route (that is
                                 # friction_ref above, applied by the loop; D0084 keeps the base).  It works without
                                 # Episode, under plain mj_step, and must not be combined with friction_ref.  Rows
                                 # (contact class, friction reference time constant [s]).  Each contact of a listed
                                 # class is emitted as an explicit pair with that solreffriction, everything else of
                                 # the pair as the engine would mix it (friction_pairs).  Classes, each against the
                                 # environment: 'roll' wheel and track-roller cylinders; 'glide' the caster ball;
                                 # 'part' every other robot geom except gripper modules; 'object' movable environment
                                 # geoms against fixed ones.  Why: with the friction rows on the contact reference
                                 # (8 ms) a contact that slides faster than v* = (1 + mu^2 / impratio) (1 - d) / d x
                                 # g / (mu b), b = 2 / (0.95 tc), about 5 mm/s at mu 0.9, cannot stay closed: it
                                 # leaves the ground and falls back, every few steps (a rover yawing in place: wheels
                                 # off the ground 87 % of steps).  v* grows with this time constant, friction creep
                                 # under a held load grows with it too and falls with impratio
                                 # (docs/experiments/S3E/SIMF.md, T14; simf/slide_normal.py, simf/t14_trace.py).

    merge_momentum: bool = True    # T16; ON by default from the candidate pin s3e-pin1 (D0100).  At a recompile the velocities of the new model are the
                                 # perfectly inelastic continuation of the old ones (topology.merge_velocity): the
                                 # new generalised velocity closest to the old body velocities in the kinetic-energy
                                 # norm.  A part that is mated keeps its momentum in the merged body instead of
                                 # being handed the velocity of the root; total linear and angular momentum of a
                                 # free assembly are kept, kinetic energy can only fall.  Off: a newly mated part's
                                 # relative velocity is discarded (transfer), which changes the momentum by the
                                 # part's mass x its relative speed at its centre of mass; LatchV1 bounds the
                                 # relative speed at the port (5 mm/s) but not the relative spin
                                 # (docs/experiments/S3E/SIMF.md, T16).

    winch_end_contact: bool = True    # T10b (D0092); ON by default from the candidate pin s3e-pin1 (D0093, D0100).  Two things for the end of a winch line:
                                 # (1) every contact of the line end is an explicit pair whose impedance gives it the
                                 # stiffness of a contact loaded by the drum (line_end_pairs, LINE_END_REF_MASS).  The
                                 # engine's soft contact has a stiffness in N/m proportional to the effective mass of
                                 # the pair, d / (1 - d) x m / tc^2; for the 50 g line end that is 16 N/mm, so the line
                                 # tension or a part resting on the end presses it 1.3 mm in at 20 N and 22.6 mm at
                                 # 350 N (canary v2 body 236), and holds it there.  (2) a line that runs through the
                                 # housing of its own winch is a blocked line (limits.line_blocked): the straight
                                 # tendon ignores the housing, so reeling in with the end behind the fairlead face
                                 # pulled the end into the back of the housing with the full drive force.
                                 # Blocked means: the end bears on the housing for limits.OWN_HELD (0.1 s) while the
                                 # line to it passes more than the end's radius inside the housing.  An end that
                                 # slides on the ground under its housing, or brushes it on a swing, is not blocked.

    xml_exact: bool = False      # SIM-FIX (gate p2b topo_attach_seq S4), off by default.  The builder writes the MJCF numbers
                                 # (part offsets, frames, the line end of a winch at its compiled line length) with 7
                                 # significant digits (_f).  A recompile rebuilds every non-free offset from those
                                 # strings, so it moves parts by up to ~1e-7 m: the release of a winch moved its line end
                                 # 1.85e-7 m (recompile line 1e-9 m).  True: 17 digits, the recompile is exact to ~1e-11 m
                                 # (docs/experiments/S3E/simfix/topo_s4_trace.py; tests/sim/test_simfix.py).

    def xml(self, v1=False):
        flags = (['filterparent="disable"'] if (self.joint_collide and v1) else []) + \
                (['multiccd="disable"'] if (not self.multi_contact and v1) else [])
        flag = f'<flag {" ".join(flags)}/>' if flags else ''
        return (f'<option timestep="{self.dt}" integrator="{self.integrator}" cone="{self.cone}" '
                f'impratio="{self.impratio}" gravity="{self.gravity[0]} {self.gravity[1]} {self.gravity[2]}" noslip_iterations="{self.noslip}" iterations="{self.iterations}" '
                f'tolerance="{self.tolerance}"' + (f'>{flag}</option>' if flag else '/>'))


T1 = SimOptions()
T2 = SimOptions(dt=0.0005, impratio=100.0, iterations=200, tolerance=1e-10)


@dataclass
class Scene:
    morph: Morph
    poses: dict = field(default_factory=dict)     # root uid -> (pos, quat wxyz); one entry per free assembly
    fixed: dict = field(default_factory=dict)     # root uid -> (pos, quat): assembly bolted to the world
    env: list = field(default_factory=list)       # forge.sim.env objects
    opts: SimOptions = T1
    pool: int = 0                                 # retargetable weld slots (forge.sim.topology.WeldPool)
    candidates: list = field(default_factory=list)  # pre-allocated inactive welds: Mate tuples
    cat: dict | None = None
    off: frozenset = frozenset()                  # unit ids whose drives are torque-off (compiled without actuator)
    line0: dict = field(default_factory=dict)     # winch uid -> line length paid out at compile time [m]
    heat: dict = field(default_factory=dict)      # (uid, drive) of a torque-off drive -> (winding rise [K], time [s]) when
                                                  # its power was cut; it cools from there (forge.sim.topology keeps it)
    mount: dict = field(default_factory=dict)     # fixed root uid -> True | weld time constant [s]: that assembly is held
    # by a weld to the world instead of being part of it.  A plain `fixed` tree has no degree of freedom at its root:
    # a contact between one of its jointed parts and static geometry (the wheels of a rail-parked body on the floor)
    # then has zero inverse inertia along its normal, the contact force is undefined (about 1e16 N) and so are the
    # mate wrenches (AS1 #3).  Mounted, the tree is dynamic: every mate sensor is valid, the contact shares load with
    # the mount, and the reaction of the world is read from the weld (forge.sim.limits.mount_wrench).  The mount
    # gives about 0.2 mm under 1 g at 4 ms; the load split between mount and contact follows the two numerical
    # compliances and is not a catalogue quantity.
    ghost: frozenset = frozenset()                # pairs (uid, uid) of units whose mate has gone while their geometry still
    # overlapped: they stay excluded from collision until they have separated (Episode keeps the set and records it).
    # A part mated on the blade's 'back' port sits 25 mm inside the blade by the catalogue's own geometry; without
    # this the contact came alive at that depth when the mate broke (SIM-D ticket T11).


@dataclass
class Compiled:
    model: mujoco.MjModel
    xml: str
    scene: Scene
    joints: dict        # (uid, drive idx) -> (joint name, sign)
    acts: dict          # (uid, drive idx) -> (actuator id | None when torque-off, sign, mode)
    mates: dict         # Mate.key() -> dict(site=child port site name, f=adr, t=adr, child=uid, bend=rating) for tree mates
    loops: dict         # Mate.key() -> equality name
    roots: list
    hash: str
    tendons: dict = field(default_factory=dict)   # (uid, drive idx) -> tendon name (winch line)
    dsens: dict = field(default_factory=dict)     # (uid, drive idx) -> dict(f=adr, t=adr, sign): joint reaction at the bearing
    cat: dict = field(default_factory=dict)       # the catalogue the scene was compiled with
    mounts: dict = field(default_factory=dict)    # fixed root uid -> name of the weld that holds it (Scene.mount)
    drums: dict = field(default_factory=dict)     # (uid, drive idx) -> name of the drum joint of a winch (WINCH_DRUM_MODEL)
    fitted: tuple = ()  # modules inside each other at the zero pose BY DESIGN: (uid, uid, depth [m], catalogue reference);
                        # every one is a mated pair (so excluded from collision) through a port the catalogue lists as nesting
    overlaps: tuple = ()  # modules inside each other deeper than OVERLAP_LIMIT with no such declaration: (uid, uid, depth
                          # [m]).  build() refuses such a body; not empty only when it was told to flag instead (a recompile)

    def ctrl(self, d, uid, value, k=0):
        aid, sign, _ = self.acts[(uid, k)]
        if aid is not None:
            d.ctrl[aid] = sign * value

    def q(self, d, uid, k=0):
        name, sign = self.joints[(uid, k)]
        return sign * d.qpos[self.model.joint(name).qposadr[0]]

    def set_q(self, d, uid, value, k=0):
        name, sign = self.joints[(uid, k)]
        d.qpos[self.model.joint(name).qposadr[0]] = sign * value

    def spec(self, uid):
        return self.cat[self.scene.morph.units[uid]]

    def line(self, d, uid, k=0):
        """Length of a winch line [m]: the straight distance from the fairlead to the line end."""
        return float(d.ten_length[self.model.tendon(self.tendons[(uid, k)]).id])

    def paid(self, d, uid, k=0):
        """Line the drum of a winch has paid out [m].  The line is taut when line() has reached it and slack below it.
        Without the drum model the two are the same thing."""
        if (uid, k) not in self.drums:
            return self.line(d, uid, k)
        return float(d.qpos[self.model.joint(self.drums[(uid, k)]).qposadr[0]])

    @property
    def v1(self):
        return any(self.cat[t].v for t in self.scene.morph.units.values())

    def heat(self, d):
        """(uid, drive) -> winding temperature rise [K] of every drive that has a thermal model, powered or not.
        A powered drive's state lives in the engine (data.act); a torque-off drive has no actuator, so its state is
        the value recorded when the power was cut (Scene.heat), cooled with the winding time constant since."""
        import math
        m, out = self.model, {}
        for key, (aid, sign, mode) in self.acts.items():
            if aid is not None:
                if m.actuator_actnum[aid] > 0:
                    out[key] = float(d.act[m.actuator_actadr[aid] + m.actuator_actnum[aid] - 1])
            elif key in self.scene.heat:
                T0, t0 = self.scene.heat[key]
                tc = thermal_tc(self.spec(key[0]).drives[key[1]], self.scene.opts)
                out[key] = float(T0 * math.exp(-max(d.time - t0, 0.0) / tc)) if tc > 0 else 0.0
        return out


def thermal_tc(d, opts):
    """Winding thermal time constant [s] of a drive; 0 = the drive has no thermal model (no continuous rating)."""
    return (d.tau_th or opts.thermal_tc) if d.cont > 0 else 0.0


def _thermal_xml(d, opts):
    """dcmotor thermal attribute sized so that holding the continuous rating settles at THERMAL_TRIP above ambient."""
    tc = thermal_tc(d, opts)
    if tc <= 0:
        return ''
    K = V_BUS / d.w0; Rm = K * V_BUS / d.peak
    p_loss = (d.cont / K) ** 2 * Rm
    return f' thermal="{THERMAL_TRIP / p_loss:.6g} 0 {tc} 0 25 25"'


def servo_stiffness(d, opts):
    """Static stiffness [N m/rad or N/m] of a position-controlled drive: the position gain, in series with the
    drive's own spring when it has one (J-H).  Deflection under a static load = load / this."""
    kp = d.kp or opts.kp_per_peak * d.peak
    return 1.0 / (1.0 / kp + 1.0 / d.spring) if d.spring > 0 else kp


_FMT = '.7g'      # number format of the MJCF the builder writes; build() sets '.17g' for SimOptions.xml_exact


def _f(v):
    return ' '.join(f'{x:{_FMT}}' for x in np.atleast_1d(v))


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


ROLL_FAMILIES = ('W-wheel', 'T-track')   # whose cylinders get a capsule proxy against robot parts (SimOptions.roll_proxy)
ROLL_RING = 16          # capsules in the ring that stands in for a disc (a wheel: half width below its radius)
# contact bits of a catalogue v1 scene with roll_proxy (collide iff contype_a & conaffinity_b or contype_b & conaffinity_a):
#   environment            contype 1  conaffinity 1   (engine default; env.py is not touched)
#   robot part             contype 3  conaffinity 2   -> environment, robot parts, proxies
#   rolling cylinder       contype 1  conaffinity 0   -> environment only
#   wheel proxy            contype 2  conaffinity 2   -> robot parts, other proxies
#   track-roller proxy     contype 0  conaffinity 2   -> robot parts, wheel proxies (rollers never collided with rollers)
_BITS = dict(part=' contype="3" conaffinity="2"', roll=' contype="1" conaffinity="0"',
             wheel=' contype="2" conaffinity="2"', roller=' contype="0" conaffinity="2"')


def _roll_proxy(s):
    """Capsules (and one sphere) drawn INSIDE the cylinder `s` (radius r, half length h), in the part frame, as
    (type, size text, position / fromto text) rows.
      h >= r        one capsule of radius r on the axis, end caps inside the end faces (a track roller: r 30, h 38.5)
      h >= 0.9 r    one sphere of radius h (the 40 mm nose roller: 1.5 mm under its radius)
      else a disc   a ring of ROLL_RING capsules of radius h whose axes are the chords of the circle of radius r - h in
                    the mid plane: a tyre with a round shoulder, the tread at most (r - h)(1 - cos(pi / n)) inside the
                    cylinder's (0.9 mm for the 75 mm wheel)
    Nothing of a proxy is outside its cylinder, so a proxy never makes a contact the cylinder would not."""
    r, h = float(s.size[0]), float(s.size[1])
    R = _axis_frame(s.axis)                      # columns: two radial directions and the cylinder axis, in the part frame
    p = np.array(s.pos, float)
    if h >= r:
        if h - r < 1e-6:
            return [('sphere', f'{r:.7g}', f'pos="{_f(p)}"')]
        return [('capsule', f'{r:.7g}', f'fromto="{_f(np.r_[p - (h - r) * R[:, 2], p + (h - r) * R[:, 2]])}"')]
    if h >= 0.9 * r:
        return [('sphere', f'{h:.7g}', f'pos="{_f(p)}"')]
    out, n, c = [], ROLL_RING, r - h
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        e0 = p + c * (math.cos(a0) * R[:, 0] + math.sin(a0) * R[:, 1])
        e1 = p + c * (math.cos(a1) * R[:, 0] + math.sin(a1) * R[:, 1])
        out.append(('capsule', f'{h:.7g}', f'fromto="{_f(np.r_[e0, e1])}"'))
    return out


def _axis_frame(axis):
    q = np.array([float(x) for x in AX[axis].split()])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _geoms(spec: ModuleSpec, part, opts, visual, names=None, prefix=''):
    """names: a list that receives the name given to each collision geom (named `prefix`.n) when it is not None."""
    out = ''
    for k, m, com, diag in spec.inertial:
        if k == part:
            out += f'<inertial pos="{_f(com)}" mass="{m:.9g}" diaginertia="{_f(diag)}"/>'
    grp = ' group="3"' if visual else ''
    bits = bool(spec.v) and opts.roll_proxy       # catalogue v1: contact bits by role (see _BITS)
    for s in spec.shapes:
        if s.part != part:
            continue
        mu = _fr.attr(s.mu)
        if opts.pad_tc is not None and spec.family == 'G-grip' and part >= 1 and s.mu is not None:
            # the pad's parameters govern its contacts when it has the higher priority (an undeclared part); at equal
            # priority the engine averages the two; a part that declares a LOWER friction keeps its own (global) solref
            if PAD_DAMPING_ONLY:
                # stiffness of the global contact reference, damping of the shorter pad time constant (MuJoCo's direct
                # form solref = (-stiffness, -damping): k = stiffness / dmax^2, b = damping / dmax)
                tcd = max(opts.pad_tc, PAD_TC_STEPS * opts.dt)
                mu += f' solref="{-1.0 / opts.contact_tc ** 2:.6g} {-2.0 / tcd:.6g}"'
            else:
                mu += f' solref="{max(opts.pad_tc, PAD_TC_STEPS * opts.dt):.6g} 1"'
        proxied = bits and s.kind == 'cylinder' and spec.family in ROLL_FAMILIES
        if bits:
            ct = _BITS['roll' if proxied else 'part']
        else:
            ct = ' contype="0" conaffinity="1"' if s.tag == 'roller' else ''
        nm = ''
        if names is not None and s.tag != 'roller':
            names.append(f'{prefix}.{len(names)}')
            nm = f' name="{names[-1]}"'
        out += (f'<geom{nm} type="{s.kind}" size="{_f(s.size)}" pos="{_f(s.pos)}" quat="{AX[s.axis]}" mass="{s.mass:.6g}"'
                f' rgba="{COL.get(spec.family, ".6 .6 .6 1")}"{mu}{ct}{grp}/>')
        if proxied:           # the same friction and contact parameters, no mass, not drawn (group 4)
            for typ, size, where in _roll_proxy(s):
                out += (f'<geom type="{typ}" size="{size}" {where} mass="0" rgba="0 0 0 0"{mu}'
                        f'{_BITS["roller" if s.tag == "roller" else "wheel"]} group="4"/>')
    if visual:
        out += f'<geom type="mesh" mesh="{spec.type}_p{part}" contype="0" conaffinity="0" mass="0" group="1" rgba="{COL.get(spec.family, ".6 .6 .6 1")}"/>'
    return out


def _sites(uid, spec, part):
    out = ''
    for p in spec.ports:
        if p.part != part:
            continue
        q = _quat(p.R)
        out += f'<site name="{uid}:{p.name}" pos="{_f(p.pos)}" quat="{_f(q)}" size="0.006" rgba="0 .8 .2 1" group="4"/>'
        for k in range(4):   # mating frames: a weld site1=port site of A, site2=B's mate site k latches at roll k
            qm = np.zeros(4)
            mujoco.mju_mulQuat(qm, q, np.array([0, 0, 1.0, 0]))        # flip about port y
            qr = np.zeros(4)
            mujoco.mju_mulQuat(qr, qm, np.array([float(x) for x in ROLLQ[k].split()]))
            out += f'<site name="{uid}:{p.name}~{k}" pos="{_f(p.pos)}" quat="{_f(qr)}" size="0.002" group="5"/>'
    return out


class _Builder:
    def __init__(self, scene: Scene):
        self.s = scene
        self.cat = scene.cat or catalog()
        self.o = scene.opts
        self.act, self.eq, self.sens, self.excl = [], [], [], []
        self.pairs, self.gnames = [], {}
        self.tend, self.top = [], []
        self.joints, self.acts, self.mates, self.loops = {}, {}, {}, {}
        self.tendons, self.dsens = {}, {}
        self.drums = {}
        self.mounts = {}
        self.meshes = set()
        self.root = (np.eye(3), np.zeros(3))
        self._excl_seen = set()
        self.tree = None
        self.cycle = set()        # tree mates on a closed loop (catalogue v1): compiled as flexures

    def spec(self, uid):
        return self.cat[self.s.morph.units[uid]]

    def _mate_rules(self, m, sp, osp, uid, other):
        """Catalogue v1 dock rules for a mate: a blank cannot latch a blank; mated modules do not collide."""
        pa, pb = (sp.port(m.pa), osp.port(m.pb)) if m.a == uid else (sp.port(m.pb), osp.port(m.pa))
        assert 'F100' in (pa.kind, pb.kind), f'two passive blanks cannot mate: {m}'
        if not (sp.v or osp.v):
            return
        for i in range(sp.nparts):
            for j in range(osp.nparts):
                key = tuple(sorted((f'{uid}/p{i}', f'{other}/p{j}')))
                if key not in self._excl_seen:
                    self._excl_seen.add(key)
                    self.excl.append(f'<exclude body1="{key[0]}" body2="{key[1]}"/>')

    def _ghosts(self):
        """Excludes of Scene.ghost: every part of the one unit against every part of the other."""
        out = []
        units = self.s.morph.units
        for a, b in sorted(tuple(sorted(p)) for p in self.s.ghost):
            if a not in units or b not in units:
                continue
            for i in range(self.spec(a).nparts):
                for j in range(self.spec(b).nparts):
                    key = tuple(sorted((f'{a}/p{i}', f'{b}/p{j}')))
                    if key not in self._excl_seen:
                        self._excl_seen.add(key)
                        out.append(f'<exclude body1="{key[0]}" body2="{key[1]}"/>')
        return ''.join(out)

    def part_offsets(self, uid, sp):
        """Frame of every part relative to the module frame at zero drive position. Zero for jointed parts (all part
        frames coincide); the bob of a winch sits at the end of the paid-out line."""
        off = [np.zeros(3) for _ in range(sp.nparts)]
        for i, d in enumerate(sp.drives):
            if d.kind == 'tendon':
                L0 = self.line_length(uid)
                off[i + 1] = np.array(d.anchor, float) + L0 * np.array(d.axis, float)
        return off

    def _pairs(self):
        return ''.join(f'<pair geom1="{ga}" geom2="{gb}" condim="3" solref="{self.o.contact_tc} 1" '
                       f'friction="{self.o.env_mu} {self.o.env_mu} 0.005 0.0001 0.0001"/>'
                       for uid, k in self.pairs for ga in self.gnames.get((uid, 0), ()) for gb in self.gnames.get((uid, k), ()))

    def line_length(self, uid):
        L0 = float(self.s.line0.get(uid, 0.10))
        return max(L0, WINCH_LINE_MIN) if WINCH_HOUSING_STOP else L0

    def drum_xml(self, uid, i, dr):
        """The drum of a winch as one sliding coordinate q = line paid out [m], on a body with no geometry inside the
        housing.  Its site sits on the line's own axis behind the fairlead, S - q from it (S = full line + a fixed
        offset), so the reel tendon (drum site - fairlead - line end) has length S - q + distance, and its fixed limit
        S says distance <= q.  The tension pulls the drum towards paying out and the motor holds against it: force and
        speed on this coordinate are line force and line speed, the catalogue's stall force and no-load speed apply
        unchanged.  Inertia: the reflected inertia of the servo, `armature` of the drive (the catalogue value of
        the wheel on the same servo, at the drum radius).  The carrier body weighs 1e-6 kg.  Initial q = the line
        length the scene is compiled with (taut); a recompile carries q by name (topology.transfer)."""
        ax, S = np.array(dr.axis, float), dr.hi + WINCH_REEL_SLACK
        L0 = min(max(self.line_length(uid), dr.lo), dr.hi)
        lo = max(dr.lo, WINCH_LINE_MIN) if WINCH_HOUSING_STOP else dr.lo
        self.drums[(uid, i)] = f'{uid}/drum{i}'
        return (f'<body name="{uid}/drum{i}" pos="{_f(np.array(dr.anchor, float) - (S - L0) * ax)}">'
                f'<inertial pos="0 0 0" mass="1e-6" diaginertia="1e-9 1e-9 1e-9"/>'
                f'<joint name="{uid}/drum{i}" type="slide" axis="{_f(ax)}" ref="{L0:.9g}" limited="true" range="{_f((lo, dr.hi))}" '
                f'armature="{dr.armature:.9g}"/>'
                f'<site name="{uid}/reel{i}" pos="0 0 0" size="0.002" rgba="0 0 0 0" group="5"/></body>')

    def sway_damping(self, uid, i, sign):
        """Viscous coefficient [N s/m] on the three sliding coordinates of a line-held part: 2 zeta m sqrt(g / L), the
        value that gives the swing of the hanging mass m on the compiled line length L the damping ratio
        WINCH_SWAY_ZETA (0.005 N s/m for the bare 50 g end on 0.10 m).  m = everything below the line: the part itself
        and the modules mated to it (sign > 0: the line end; sign < 0: the module is entered through its line end and
        the housing side hangs)."""
        mo, sp = self.s.morph, self.spec(uid)
        part = i + 1 if sign > 0 else 0
        mass = sum(s_.mass for s_ in sp.shapes if s_.part == part)
        for k_, m_, _, _ in sp.inertial:
            if k_ == part:
                mass = m_
        seen, todo = {uid}, []
        for m in mo.mates:
            for (u, pu, o) in ((m.a, m.pa, m.b), (m.b, m.pb, m.a)):
                if u == uid and sp.port(pu).part == part and o not in seen:
                    seen.add(o); todo.append(o)
        while todo:
            u = todo.pop()
            mass += self.spec(u).mass
            for m in mo.mates:
                for (x, o) in ((m.a, m.b), (m.b, m.a)):
                    if x == u and o not in seen:
                        seen.add(o); todo.append(o)
        g = float(np.linalg.norm(self.o.gravity)) or 9.81
        return 2.0 * WINCH_SWAY_ZETA * mass * (g / max(self.line_length(uid), WINCH_LINE_MIN)) ** 0.5

    def module(self, uid, entry_part, adj, visited, axis_root, pos_root=None):
        """XML of the body subtree of unit `uid`, entered through `entry_part`. Body frame = module frame (the frame
        of the entry part; `pos_root` is its origin in the assembly root frame at zero joint positions)."""
        sp = self.spec(uid)
        pos_root = np.zeros(3) if pos_root is None else pos_root
        off = self.part_offsets(uid, sp)
        pm = pos_root - axis_root @ off[entry_part]            # module frame origin in the root frame
        vis = self.o.visual and all(os.path.exists(os.path.join(ASSETS, f'{sp.type}_p{k}.stl')) for k in range(sp.nparts))
        if vis:
            self.meshes.update(f'{sp.type}_p{k}' for k in range(sp.nparts))
        powered = uid not in self.s.off

        def part_body(k):
            gn = [] if (WINCH_HOUSING_STOP and any(dr.kind == 'tendon' for dr in sp.drives)) else None   # names for _pairs()
            x = _geoms(sp, k, self.o, vis, gn, f'{uid}/g{k}') + _sites(uid, sp, k)
            if gn:
                self.gnames[(uid, k)] = gn
            if sp.camera and k == 0:
                x += f'<camera name="{uid}/cam" pos="0.05 0 0" xyaxes="0 -1 0 0 0 1" fovy="58"/>'
            for i, dr in enumerate(sp.drives):
                if dr.kind == 'tendon':
                    if k == 0:
                        x += f'<site name="{uid}/exit{i}" pos="{_f(dr.anchor)}" size="0.004" rgba=".1 .1 .1 1" group="4"/>'
                        if WINCH_DRUM_MODEL:
                            x += self.drum_xml(uid, i, dr)
                    elif k == i + 1:
                        x += f'<site name="{uid}/bob{i}" pos="0 0 0" size="0.004" rgba=".1 .1 .1 1" group="4"/>'
            for (m, mine, other, theirs) in adj[uid]:
                if sp.port(mine).part != k:
                    continue
                is_tree = self.tree is None or m.key() in self.tree
                if other in visited or not is_tree:
                    if m.key() not in self.mates and m.key() not in self.loops and (not is_tree or visited[other] != uid):
                        name = f'loop|{m.a}:{m.pa}|{m.b}:{m.pb}'
                        sr = self.o.weld_solref
                        if self.tree is not None:            # v1: loop closures as stiff as 2 ms allows (0.3 mm at 340 N)
                            sr = (min(sr[0], V1_LOOP_SOLREF), sr[1])
                        self.eq.append(f'<weld name="{name}" site1="{m.a}:{m.pa}" site2="{m.b}:{m.pb}~{m.roll}" '
                                       f'solref="{_f(sr)}"/>')
                        self.loops[m.key()] = name
                        self._mate_rules(m, sp, self.spec(other), uid, other)
                    continue
                visited[other] = uid
                osp = self.spec(other)
                pa, pb = sp.port(mine), osp.port(theirs)
                self._mate_rules(m, sp, osp, uid, other)
                R, t = mate_transform(pa, pb, m.roll)
                site = f'{other}:{theirs}'
                if self.o.sensors:
                    self.sens.append(f'<force name="F|{site}" site="{site}"/><torque name="T|{site}" site="{site}"/>')
                self.mates[m.key()] = dict(site=site, child=other, parent=uid,
                                           bend=min(pa.bend or 1e9, pb.bend or 1e9))
                flex = ''
                if m.key() in self.cycle:      # a face in a closed loop is a flexure, so the loop shares load (S2 F3)
                    k_ = self.o.face_k
                    arm = 4.0 * k_ * max(self.o.dt, 0.002) ** 2     # numerical (w dt <= 0.5); the same at every tier, the
                    # weld that closes the loop is as stiff as the inertia it sees, so the load split would follow dt
                    flex = (f'<joint name="flex|{site}" type="ball" pos="{_f(pb.pos)}" stiffness="{k_:.9g}" '
                            f'armature="{arm:.9g}" damping="{2.0 * (k_ * arm) ** 0.5:.9g}"/>')
                x += (f'<body name="{other}/p{pb.part}" pos="{_f(t)}" quat="{_f(_quat(R))}">' + flex
                      + self.module(other, pb.part, adj, visited, axis_root @ R,
                                    pm + axis_root @ (off[k] + t)) + '</body>')
            return x

        def drive_xml(i, sign):
            d = sp.drives[i]
            jn = f'{uid}/j{i}'
            an = f'{uid}/a{i}'
            if d.kind == 'tendon':
                tn = f'{uid}/line{i}'
                lo = max(d.lo, WINCH_LINE_MIN) if WINCH_HOUSING_STOP else d.lo
                kp = d.kp or self.o.kp_per_peak * d.peak
                ctl = (f'nominal="{V_BUS} {d.peak:.6g} {d.w0:.6g}" input="pos" controller="{kp:.6g} 0 {self.o.kd_ratio * kp:.6g} 0 0 {V_BUS}" '
                       f'ctrlrange="{_f((lo, d.hi))}"{_thermal_xml(d, self.o)}')
                self.tendons[(uid, i)] = tn
                if WINCH_DRUM_MODEL:
                    # The drive turns a drum (drum_xml: one coordinate, the line it has paid out); the line itself is a
                    # pull-only limit: fairlead-to-end distance <= paid-out length.  `line` is the straight distance
                    # (read-out, housing-side range as before, carries no drive); `reel` runs drum - fairlead - end
                    # and its fixed upper limit IS the line (see drum_xml for the lengths).  Until SIM-F the drive
                    # acted on the distance itself.  Two defects followed (SIM-D T4, T5):
                    #  - a slack line has no speed and carries no force, but the motor model took the rate of the
                    #    DISTANCE for the drum speed and the unclamped servo output for the current: a line end
                    #    falling at 1.3 m/s was 280 V of back-EMF, 5.6 kW in the winding, tripped in 0.15 s at rest;
                    #    a line end lying on the ground under a longer setpoint heated at stall for as long as it lay;
                    #  - the servo's rate terms (912 + 3288 N s/m) sat on a 50 g line end.  The implicit integrator
                    #    turns them into 1.9 to 8.5 kg of inertia along the line, which the contact solver does not
                    #    see (it sizes forces for 50 g): a swinging end pulled 38 N on its line instead of 1.5 N and
                    #    the ground could not stop it (39 to 42 mm inside the floor).
                    # On the drum the same terms act on the drum's own inertia and a slack line is simply slack.
                    self.tend.append(f'<spatial name="{tn}" limited="true" range="{_f((lo, d.hi))}" width="0.002" rgba=".05 .05 .05 1">'
                                     f'<site site="{uid}/exit{i}"/><site site="{uid}/bob{i}"/></spatial>')
                    self.tend.append(f'<spatial name="{uid}/reel{i}" limited="true" range="0 {d.hi + WINCH_REEL_SLACK:.9g}" '
                                     f'solreflimit="{self.o.contact_tc} 1" width="0.0005" rgba="0 0 0 0" group="4">'
                                     f'<site site="{uid}/reel{i}"/><site site="{uid}/exit{i}"/><site site="{uid}/bob{i}"/></spatial>')
                    if powered:
                        # the drive's force stays inside its stall force in both directions (reeling in and paying
                        # out), as the line's force range [-stall, 0] kept it before: a drum driven backwards by a
                        # falling load is a generator, and without the current limit of the servo it would brake
                        # with many times its stall force
                        self.act.append(f'<dcmotor name="{an}" joint="{uid}/drum{i}" {ctl} saturation="{d.peak:.6g} 0 0"/>')
                else:
                    self.tend.append(f'<spatial name="{tn}" limited="true" range="{_f((lo, d.hi))}" armature="0.0" '
                                     f'actuatorfrclimited="true" actuatorfrcrange="{-d.peak:.6g} 0" width="0.002" rgba=".05 .05 .05 1">'
                                     f'<site site="{uid}/exit{i}"/><site site="{uid}/bob{i}"/></spatial>')
                    if powered:
                        self.act.append(f'<dcmotor name="{an}" tendon="{tn}" {ctl}/>')
                if powered:
                    self.acts[(uid, i)] = (len(self.act) - 1, 1.0, 'pos')
                else:
                    self.acts[(uid, i)] = (None, 1.0, 'off')
                # the part on the line: six free coordinates relative to the part it hangs from (three slides, then a
                # ball), so both ends of the line are in ONE kinematic tree.  As a separate free body (S1) the tendon's
                # armature and the implicit integrator's actuator derivative were applied to each tree on its own:
                # phantom inertia along the line and momentum not conserved (critic F2).
                sway = f' damping="{self.sway_damping(uid, i, sign):.6g}"' if WINCH_DRUM_MODEL and WINCH_SWAY_ZETA > 0 else ''
                return (''.join(f'<joint name="{uid}/tether{i}:{a}" type="slide" axis="{ax}"{sway}/>'
                                for a, ax in (('x', '1 0 0'), ('y', '0 1 0'), ('z', '0 0 1')))
                        + f'<joint name="{uid}/tether{i}" type="ball"/>')
            lim = f' range="{_f((d.lo, d.hi) if sign > 0 else (-d.hi, -d.lo))}"' if d.hi > d.lo else ''
            if d.kind == 'ball':
                self.joints[(uid, i)] = (jn, sign)
                return (f'<joint name="{jn}" type="ball" pos="{_f(d.anchor)}"{lim} armature="{d.armature}" '
                        f'stiffness="{d.stiffness}" damping="{d.damping}"/>')
            damp = (d.peak / d.w0 if d.mode == 'force' else 0.0) + d.damping
            extra = (f' stiffness="{d.stiffness}"' if d.stiffness else '') + (f' {STICK}' if d.lock else '')
            x = (f'<joint name="{jn}" type="{d.kind}" axis="{_f(d.axis)}" pos="{_f(d.anchor)}"{lim} '
                 f'armature="{d.armature}" frictionloss="{d.frictionloss}" damping="{damp:.6g}"{extra}/>')
            bearing = d.bearing if d.bearing is not None else (d.anchor if 'pin_shear' in dict(sp.limits) else None)
            if bearing is not None and self.o.sensors:
                # joint reaction, sensed on the child body of the joint at the bearing (zero-pose position)
                bs = f'{uid}/b{i}'
                x += f'<site name="{bs}" pos="{_f(bearing)}" size="0.004" group="4"/>'
                self.sens.append(f'<force name="JF|{bs}" site="{bs}"/><torque name="JT|{bs}" site="{bs}"/>')
                self.dsens[(uid, i)] = dict(site=bs, sign=sign)
            # direction bookkeeping: a velocity drive's +1 command means "roll towards the assembly root's +x"
            s = sign
            if d.mode == 'vel':
                wy = (axis_root @ np.array(d.axis, float))[1]
                s = sign * (1.0 if wy >= 0 else -1.0)
            self.joints[(uid, i)] = (jn, sign)
            if d.mode == 'free':
                return x
            if not powered:
                self.acts[(uid, i)] = (None, s, 'off')
            elif d.mode == 'force':
                self.act.append(f'<motor name="{an}" joint="{jn}" ctrlrange="{-d.peak} {d.peak}"/>')
            else:
                kp = servo_stiffness(d, self.o)      # series-elastic joint: the spring in series with the position loop
                ctl = f'{kp:.6g} 0 {self.o.kd_ratio * kp:.6g} 0 0 {V_BUS}' if d.mode == 'pos' else \
                    f'0 0 {4 * d.peak / d.w0:.6g} 0 0 {V_BUS}'
                th = _thermal_xml(d, self.o)
                sat = f' saturation="{d.sat:.6g} 0 0"' if d.sat > 0 else ''
                rng = f' ctrlrange="{_f((d.lo, d.hi) if sign > 0 else (-d.hi, -d.lo))}"' if (d.mode == 'pos' and d.hi > d.lo) else ''
                self.act.append(f'<dcmotor name="{an}" joint="{jn}" nominal="{V_BUS} {d.peak:.6g} {d.w0:.6g}" '
                                f'input="{d.mode}" controller="{ctl}"{th}{sat}{rng}/>')
            if powered:
                self.acts[(uid, i)] = (len(self.act) - 1, s, d.mode)
            if d.mirror >= 0:
                pc = f'0 {d.ratio:.9g} 0 0 0' if d.ratio != 1.0 else '0 1 0 0 0'
                self.eq.append(f'<joint joint1="{jn}" joint2="{uid}/j{d.mirror}" polycoef="{pc}"/>')
            return x

        def tethered(k, i):
            """A part held only by a line: a child of the entry part with six free relative coordinates."""
            return (f'<body name="{uid}/p{k}" pos="{_f(off[k] - off[entry_part])}">'
                    + drive_xml(i, 1.0 if k else -1.0) + part_body(k) + '</body>')

        x = part_body(entry_part)
        # parts of one module never collide with each other (MuJoCo only filters parent-child when the parent is not static)
        self.excl += [f'<exclude body1="{uid}/p{i}" body2="{uid}/p{j}"/>' for i in range(sp.nparts) for j in range(i)]
        # ... except the END of a winch line (the bob) and the winch's own housing (WINCH_HOUSING_STOP).  A line end is
        # held by no joint, so nothing else keeps it out of the module it hangs from: with the fairlead pointing up
        # it fell through the housing and was caught on the far side by the pull-only drive at full stall force
        # (365 N for one step on a 50 g end), for ever: 29 of 1,722 random winch bodies never settled (GEN-REP
        # compile check; docs/experiments/S3E/winch_settle.py).  The engine never collides a body with its parent
        # and the exclude above says the same, so the contact is an explicit pair (explicit pairs bypass both
        # filters) with the shell-on-shell parameters of the geom default.  With the stop the bob is fully reeled
        # in when it touches the fairlead face, line = WINCH_LINE_MIN: the line range, the command range and the
        # line length a scene is compiled with all start there (a command of 0 would otherwise pull the bob into
        # the stop at 337 N until the winding tripped).  A point-size stop at the line attachment, which would
        # have kept line = 0 reachable, tunnels at 2 m/s and settled only 21 of the 29.
        if WINCH_HOUSING_STOP:
            self.pairs += [(uid, k + 1) for k, dr in enumerate(sp.drives) if dr.kind == 'tendon']      # written by _pairs()
        tail = ''
        if entry_part != 0:      # re-rooted module: part 0 hangs off the entry part through the same joint, reversed
            if sp.drives[entry_part - 1].kind == 'tendon':
                return x + tethered(0, entry_part - 1)   # (a module entered through its bob has no other parts on the bob side)
            x += f'<body name="{uid}/p0">' + drive_xml(entry_part - 1, -1.0) + part_body(0)
            tail = '</body>'
        for k in range(1, sp.nparts):
            if k != entry_part:
                if sp.drives[k - 1].kind == 'tendon':
                    x += tethered(k, k - 1)
                else:
                    x += f'<body name="{uid}/p{k}">' + drive_xml(k - 1, 1.0) + part_body(k) + '</body>'
        return x + tail

    def _trees(self, mo):
        """The assemblies as they are compiled: one kinematic tree each.  v0: the components of the morphology.  v1: the
        components of the spanning forest (a component with two bolted units is two trees joined by a loop weld)."""
        if self.tree is None:
            return mo.components()
        return Morph(dict(mo.units), [m for m in mo.mates if m.key() in self.tree]).components()

    def build(self):
        s, mo = self.s, self.s.morph
        adj = {u: [] for u in mo.units}
        for m in mo.mates:
            adj[m.a].append((m, m.pa, m.b, m.pb)); adj[m.b].append((m, m.pb, m.a, m.pa))
        # catalogue v1: the spanning tree takes the mates in order of creation, so the mate that closes a loop (the
        # last one attached) is the one that becomes a weld equality.  Welds are stiff in translation but soft in
        # rotation at 2 ms, so the caller closes a loop at a pin (a free pivot), never at a moment-carrying face.
        # v0 scenes keep the depth-first choice of S0.
        if any(self.cat[t].v for t in mo.units.values()):
            par = {u: u for u in mo.units}

            def find(u):
                while par[u] != u:
                    par[u] = par[par[u]]; u = par[u]
                return u
            # A unit bolted to the world (Scene.fixed) is already joined to every other bolted unit through the world:
            # a mate between two bolted trees closes a loop like any other, so it is a weld equality and each bolted
            # unit stays the rigid root of its own tree.  (Before T12 the second bolted unit of an assembly lost its
            # bolt: it hung from the first through the mates, drifted by the compliance of the joints in between, and
            # jumped back to its bolted pose, 0.6-4.8 mm, when a release split the assembly again.)
            par[_WORLD] = _WORLD
            for u in s.fixed:
                if u in mo.units:
                    par[find(u)] = _WORLD
            self.tree = set()
            for m in mo.mates:
                ra, rb = find(m.a), find(m.b)
                if ra != rb:
                    if rb == _WORLD:
                        ra, rb = rb, ra
                    par[rb] = ra; self.tree.add(m.key())
            if self.o.face_k > 0:
                tadj = {u: [] for u in mo.units}
                for m in mo.mates:
                    if m.key() in self.tree:
                        tadj[m.a].append((m.b, m)); tadj[m.b].append((m.a, m))
                for m in mo.mates:
                    if m.key() in self.tree:
                        continue
                    prev, todo = {m.a: None}, [m.a]          # tree path between the two ends of the closing mate
                    while todo:
                        u = todo.pop()
                        for w, k in tadj[u]:
                            if w not in prev:
                                prev[w] = (u, k); todo.append(w)
                    path, u = [m], m.b
                    while prev.get(u):
                        u, k = prev[u]; path.append(k)
                    parts = {}                               # unit -> parts its two faces on the loop belong to
                    for k in path:
                        parts.setdefault(k.a, set()).add(self.cat[mo.units[k.a]].port(k.pa).part)
                        parts.setdefault(k.b, set()).add(self.cat[mo.units[k.b]].port(k.pb).part)
                    if all(len(v) == 1 for v in parts.values()):   # no joint anywhere on the loop: a rigid frame
                        self.cycle.update(k.key() for k in path[1:])
        world, roots = '', []
        for comp in self._trees(mo):
            root = next((u for u in comp if u in s.fixed), None) or next((u for u in comp if u in s.poses), None)
            assert root is not None, f'assembly {comp} has no pose'
            pos, quat = (s.fixed if root in s.fixed else s.poses)[root]
            fj = '' if (root in s.fixed and root not in s.mount) else f'<freejoint name="{root}/free"/>'
            if root in s.fixed and root in s.mount:
                tc = MOUNT_SOLREF if s.mount[root] is True else float(s.mount[root])
                # anchored at the mounted body's own origin (body2 is the world, so the anchor is a world point): with the
                # default anchor (world origin) the weld held position there and a plate 0.9 m away drooped 16 mm (AS2 #1)
                self.eq.append(f'<weld name="mount|{root}" body1="{root}/p0" anchor="{_f(pos)}" solref="{max(tc, 2 * self.o.dt):.6g} 1"/>')
                self.mounts[root] = f'mount|{root}'
            Rw = np.zeros(9); mujoco.mju_quat2Mat(Rw, np.array(quat, float))
            self.root = (Rw.reshape(3, 3), np.array(pos, float))
            world += (f'<body name="{root}/p0" pos="{_f(pos)}" quat="{_f(quat)}">{fj}'
                      + self.module(root, 0, adj, {root: None}, np.eye(3)) + '</body>')
            roots.append(root)
        world += ''.join(self.top)
        seen = set()
        for c in s.candidates:
            if (c.key(), c.roll) in seen:
                continue
            seen.add((c.key(), c.roll))
            self.eq.append(f'<weld name="cand|{c.a}:{c.pa}|{c.b}:{c.pb}|{c.roll}" site1="{c.a}:{c.pa}" site2="{c.b}:{c.pb}~{c.roll}" '
                           f'active="false" solref="{_f(self.o.weld_solref)}"/>')
        if s.pool:
            world += '<body name="pool/anchor" pos="0 0 -5"><site name="pool/s"/><site name="pool/t"/></body>'
            for i in range(s.pool):
                self.eq.append(f'<weld name="pool|{i}" site1="pool/s" site2="pool/t" active="false" '
                               f'solref="{_f(self.o.weld_solref)}"/>')
        asset = ''.join(f'<mesh name="{t}" file="{os.path.join(ASSETS, t + ".stl")}" scale="0.001 0.001 0.001"/>' for t in sorted(self.meshes))
        extra = dict(world='', actuator='', equality='', sensor='', asset='', contact='')
        for e in s.env:
            for k, v in e.xml(self.o).items():
                extra[k] += v
        tendon = f"\n<tendon>{''.join(self.tend)}</tendon>" if self.tend else ''
        xml = f"""<mujoco model="forge">
{self.o.xml(v1=any(bool(self.spec(u).v) for u in s.morph.units))}
<compiler angle="radian"/>
<size memory="64M"/>
<visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>
<default><geom friction="{self.o.env_mu} 0.005 0.0001" condim="3" solref="{self.o.contact_tc} 1"/></default>
<asset><texture name="grid" type="2d" builtin="checker" rgb1=".82 .84 .86" rgb2=".74 .76 .78" width="256" height="256"/>
<material name="grid" texture="grid" texrepeat="10 10" reflectance="0.05"/>{asset}{extra['asset']}</asset>
<worldbody><light pos="1 -2 4" dir="-.2 .4 -1" diffuse=".5 .5 .5"/>
{extra['world']}
{world}
</worldbody>{tendon}
<actuator>{''.join(self.act)}{extra['actuator']}</actuator>
<equality>{''.join(self.eq)}{extra['equality']}</equality>
<contact>{''.join(self.excl)}{self._ghosts()}{self._pairs()}{extra['contact']}</contact>
<sensor>{''.join(self.sens)}{extra['sensor']}</sensor>
</mujoco>"""
        return xml, roots


PHYSICS_MODULES = ('compile', 'spec', 'env', 'friction', 'connector', 'stiction', 'grasp', 'limits', 'topology', 'ops',
                   'episode', 'power', 'sense')
_NOT_PHYSICS = {'forge.sim.compile.ASSETS', 'forge.sim.spec.DEFAULT'}


def physics_constants():
    """{qualified name: repr} of every module-level constant of the simulator that is not written into the model
    (thresholds of the episode rules, stiction and grasp hook constants, latch and break-filter specs, dock energy) or
    that shapes it (contact constants).  Read live, so a patched constant shows.  Part of every result hash."""
    import importlib
    out = {}
    for name in PHYSICS_MODULES:
        mod = importlib.import_module('forge.sim.' + name)
        for k, v in vars(mod).items():
            q = f'forge.sim.{name}.{k}'
            if k.isupper() and not k.startswith('_') and q not in _NOT_PHYSICS and \
                    isinstance(v, (bool, int, float, str, tuple, frozenset, dict)):
                out[q] = repr(sorted(v.items()) if isinstance(v, dict) else sorted(v) if isinstance(v, frozenset) else v)
    from .spec import LatchSpec, latch_spec
    from .connector import BreakRule
    out['LatchSpec()'] = repr(LatchSpec()); out['BreakRule()'] = repr(BreakRule())
    out['latch_spec'] = repr((latch_spec(0), latch_spec(1)))
    try:
        from forge.spec.catalog_v1 import CATALOG
        out['dock'] = repr(CATALOG.dock)
    except Exception:                                    # noqa: BLE001
        pass
    return out


def physics_hash():
    return hashlib.sha1(repr(sorted(physics_constants().items())).encode()).hexdigest()[:12]


def model_hash(scene, xml, cat):
    """Identity of the physics a Compiled runs (D0056 (3)).  The generated MJCF carries everything that reaches the
    engine: catalogue masses, inertias, geometry, friction, drive constants, contact constants, the environment
    objects, initial poses, and WHICH mate of a closed loop became the soft weld (so two build orders of one loop
    hash differently, as they must: they are different models).  Added to it: the full ModuleSpec of every type used
    (limits the episode rules read but the engine never sees), the solver options, the MuJoCo version, the scene
    fields that set initial state (torque-off set, line lengths, winding heat, mount), and physics_constants().
    Not in it: the asset directory (a path), colours."""
    used = sorted(set(scene.morph.units.values()))
    parts = [xml.replace(ASSETS, 'ASSETS'), repr([(t, cat[t]) for t in used]), repr(scene.opts), mujoco.__version__,
             repr([m.key() + (m.roll,) for m in scene.morph.mates]),
             repr((sorted(scene.off), sorted(scene.line0.items()), sorted(scene.heat.items()),
                   sorted((k, v) for k, v in scene.mount.items() if k in scene.fixed), scene.pool,
                   [tuple(x) if isinstance(x, (list, tuple)) else repr(x) for x in scene.candidates])),
             physics_hash()]
    return hashlib.sha1('\x00'.join(parts).encode()).hexdigest()[:12]


class Unbuildable(ValueError):
    """The body has modules inside each other that the catalogue does not declare as nesting.  `.pairs`: the rows of
    zero_pose_overlaps that are over the line."""
    def __init__(self, pairs):
        self.pairs = pairs
        super().__init__('modules inside each other at the zero pose with no nesting declared in the catalogue: ' + '; '.join(
            f"{r['a']} ({r['types'][0]}) / {r['b']} ({r['types'][1]}) {1e3 * r['depth']:.1f} mm"
            + (f" (mated; declared {1e3 * r['allowed']:.1f} mm)" if r['mated'] else '') for r in pairs))


def zero_pose_overlaps(model, scene, cat, limit=None):
    """Every pair of modules of one body (one connected component of the morphology) whose collision shapes are inside
    each other at the model's zero pose (joints at zero, as designed), whether or not the pair collides in the engine.
    Rows: dict(a, b, types, depth [m], mated [(port of a, port of b), ...], allowed [m], reference, declared).
    `allowed` is the nesting the catalogue declares for the ports of the pair's mates (forge.spec.catalog_v1.NESTING;
    0 for a pair that is not mated or mated through plain faces); `declared` = depth <= allowed + OVERLAP_LIMIT.
    Depth is the engine's own distance query on the pair's collision geoms (mj_geomDistance), so it is the geometry
    and not a contact reading.  limit: rows shallower than this are left out (default OVERLAP_LIMIT)."""
    from forge.spec.catalog_v1 import nesting
    limit = OVERLAP_LIMIT if limit is None else limit
    mo = scene.morph
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    comp = {u: i for i, c in enumerate(mo.components()) for u in c}
    ug = {}
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            u = model.body(int(model.geom_bodyid[g])).name.rsplit('/p', 1)[0]
            if u in comp:
                ug.setdefault(u, []).append(g)
    centre = {u: (d.geom_xpos[gs], model.geom_rbound[gs]) for u, gs in ug.items()}
    mates = {}
    for mt in mo.mates:
        mates.setdefault(tuple(sorted((mt.a, mt.b))), []).append(mt)
    rows, us = [], sorted(ug)
    for i, a in enumerate(us):
        (xa, ra) = centre[a]
        for b in us[i + 1:]:
            if comp[a] != comp[b]:
                continue
            (xb, rb) = centre[b]
            near = np.argwhere(np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2) < ra[:, None] + rb[None, :])
            depth = -min((mujoco.mj_geomDistance(model, d, ug[a][j], ug[b][k], 0.0, None) for j, k in near), default=0.0)
            if depth <= limit:
                continue
            allowed, refs, ports = 0.0, [], []
            for mt in mates.get((a, b), ()):
                pa, pb = (mt.pa, mt.pb) if mt.a == a else (mt.pb, mt.pa)
                ports.append((pa, pb))
                for u, p in ((a, pa), (b, pb)):
                    n = nesting(mo.units[u], p)
                    if n:
                        allowed += n[0]; refs.append(n[1])
            rows.append(dict(a=a, b=b, types=(mo.units[a], mo.units[b]), depth=float(depth), mated=ports, allowed=allowed,
                             reference='; '.join(refs), declared=bool(refs) and depth <= allowed + OVERLAP_LIMIT))
    return rows


FRICTION_CLASSES = ('roll', 'glide', 'part', 'object')


def friction_pairs(model, scene, cat):
    """Rows (geom id, geom id, class, friction reference [s]) for SimOptions.friction_pair_ref: every geom pair of a listed
    class that the engine's own filter would let collide (contact bits; not already an explicit pair).  Robot geoms
    are those of bodies named <unit>/p<k>; an environment geom is fixed when its body is welded to the world."""
    ref = dict(scene.opts.friction_pair_ref)
    assert set(ref) <= set(FRICTION_CLASSES), ref
    units = scene.morph.units
    have = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
    robot, fixed, moving = [], [], []
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        b = int(model.geom_bodyid[g]); uid = model.body(b).name.rpartition('/p')[0]
        if uid in units:
            fam = cat[units[uid]].family
            if fam == 'G-grip':
                continue
            if fam in ROLL_FAMILIES and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                robot.append((g, 'roll'))
            elif fam == 'E-term' and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                robot.append((g, 'glide'))
            else:
                robot.append((g, 'part'))
        else:
            (fixed if model.body_weldid[b] == 0 else moving).append(g)

    def meet(a, b):
        return bool((model.geom_contype[a] & model.geom_conaffinity[b]) | (model.geom_contype[b] & model.geom_conaffinity[a]))
    rows = [(g, e, k, ref[k]) for g, k in robot if k in ref for e in fixed + moving if meet(g, e)]
    if 'object' in ref:
        rows += [(g, e, 'object', ref['object']) for g in moving for e in fixed if meet(g, e)]
    return [r for r in rows if tuple(sorted(r[:2])) not in have]


def _mixed(model, a, b):
    """Contact parameters the engine gives the dynamic pair (a, b): the geom of higher priority supplies them; at
    equal priority the larger friction and condim, and the mean solref / solimp (equal in practice, see below)."""
    pa, pb = int(model.geom_priority[a]), int(model.geom_priority[b])
    if pa != pb:
        g = a if pa > pb else b
        return int(model.geom_condim[g]), model.geom_friction[g].copy(), model.geom_solref[g].copy(), model.geom_solimp[g].copy()
    w = 0.5                   # every geom outside the gripper pads (never paired here) has the same solref and solimp
    ra, rb = model.geom_solref[a], model.geom_solref[b]
    solref = w * ra + (1 - w) * rb if (ra[0] > 0 and rb[0] > 0) else np.minimum(ra, rb)
    return (int(max(model.geom_condim[a], model.geom_condim[b])), np.maximum(model.geom_friction[a], model.geom_friction[b]),
            solref, w * model.geom_solimp[a] + (1 - w) * model.geom_solimp[b])


LINE_END_REF_MASS = None      # kg; None = the reflected inertia of the drum (the catalogue armature of the winch drive, 5 kg):
                              # what loads the line end is the line, and the line moves with the drum


def line_end_impedance(m_end, m_ref, d0=0.95):
    """Impedance d of a line-end contact such that d / (1 - d) x m_end = d0 / (1 - d0) x m_ref: the stiffness the
    engine's default impedance (0.95 beyond its 1 mm width) gives a contact of effective mass m_ref."""
    r = d0 / (1.0 - d0) * m_ref / m_end
    return r / (1.0 + r)


def line_end_pairs(model, scene, cat, tendons):
    """Rows (line-end geom id, other geom id, impedance) for SimOptions.winch_end_contact: every geom the engine's own
    filter lets a winch line end meet (contact bits, another body, no exclude between the two bodies; not already an
    explicit pair)."""
    have = {tuple(sorted((int(a), int(b)))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
    excl = {(int(x) >> 16, int(x) & 0xffff) for x in model.exclude_signature}
    rows = []
    for (uid, k) in tendons:
        sp = cat[scene.morph.units[uid]]
        try:
            eb = model.body(f'{uid}/p{k + 1}').id
        except KeyError:
            continue
        m_end = float(model.body_mass[eb])
        m_ref = LINE_END_REF_MASS if LINE_END_REF_MASS is not None else float(sp.drives[k].armature)
        d = line_end_impedance(m_end, m_ref)
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != eb or not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            for e in range(model.ngeom):
                b = int(model.geom_bodyid[e])
                if b == eb or (min(b, eb), max(b, eb)) in excl or tuple(sorted((g, e))) in have:
                    continue
                if (model.geom_contype[g] & model.geom_conaffinity[e]) | (model.geom_contype[e] & model.geom_conaffinity[g]):
                    rows.append((g, e, d)); have.add(tuple(sorted((g, e))))
    return rows


def _with_line_end_pairs(xml, model, scene, cat, tendons):
    """MJCF and model with the pairs of line_end_pairs added; the pairs a line end already has (the stop against its
    own housing, _Builder._pairs) get the same impedance."""
    rows = line_end_pairs(model, scene, cat, tendons)
    ends = {}
    for (uid, k) in tendons:
        try:
            eb = model.body(f'{uid}/p{k + 1}').id
        except KeyError:
            continue
        m_ref = LINE_END_REF_MASS if LINE_END_REF_MASS is not None else float(cat[scene.morph.units[uid]].drives[k].armature)
        ends[eb] = line_end_impedance(float(model.body_mass[eb]), m_ref)
    old = [(i, ends[b]) for i in range(model.npair) for b in (int(model.geom_bodyid[model.pair_geom1[i]]), int(model.geom_bodyid[model.pair_geom2[i]]))
           if b in ends]
    if not rows and not old:
        return xml, model
    spec = mujoco.MjSpec.from_string(xml)
    geoms, pairs = spec.geoms, spec.pairs
    assert len(geoms) == model.ngeom and all(g.name == model.geom(i).name for i, g in enumerate(geoms)), 'geom order'
    assert len(pairs) == model.npair, 'pair order'
    for i, d in old:
        si = model.pair_solimp[i]
        pairs[i].solimp = [d, d, float(si[2]), float(si[3]), float(si[4])]
    for g, e, d in rows:
        for i in (g, e):
            if not geoms[i].name:
                geoms[i].name = f'~{i}'
        condim, fr, solref, solimp = _mixed(model, g, e)
        spec.add_pair(geomname1=geoms[g].name, geomname2=geoms[e].name, condim=condim,
                      friction=[fr[0], fr[0], fr[1], fr[2], fr[2]], solref=list(solref), solimp=[d, d, float(solimp[2]), float(solimp[3]), float(solimp[4])],
                      margin=float(max(model.geom_margin[g], model.geom_margin[e])), gap=float(max(model.geom_gap[g], model.geom_gap[e])))
    return spec.to_xml(), spec.compile()


def _with_friction_pairs(xml, model, scene, cat):
    """The scene's MJCF and model with the explicit pairs of friction_pairs added (through the engine's model editor:
    unnamed geoms get a name '~<id>' so that a pair can refer to them)."""
    rows = friction_pairs(model, scene, cat)
    if not rows:
        return xml, model
    spec = mujoco.MjSpec.from_string(xml)
    geoms = spec.geoms
    assert len(geoms) == model.ngeom and all(g.name == model.geom(i).name for i, g in enumerate(geoms)), 'geom order'
    for g, e, _, tcf in rows:
        for i in (g, e):
            if not geoms[i].name:
                geoms[i].name = f'~{i}'
        condim, fr, solref, solimp = _mixed(model, g, e)
        spec.add_pair(geomname1=geoms[g].name, geomname2=geoms[e].name, condim=condim,
                      friction=[fr[0], fr[0], fr[1], fr[2], fr[2]], solref=list(solref), solimp=list(solimp),
                      solreffriction=[float(tcf), 1.0], margin=float(max(model.geom_margin[g], model.geom_margin[e])),
                      gap=float(max(model.geom_gap[g], model.geom_gap[e])))
    return spec.to_xml(), spec.compile()


def build(scene: Scene, overlaps='refuse') -> Compiled:
    """overlaps: what to do with a catalogue v1 body that has modules inside each other with no nesting declared in
    the catalogue (zero_pose_overlaps): 'refuse' raises Unbuildable (a body that cannot be put together as drawn is
    not simulated: its wheels would be jammed in its own blade from the first step); 'flag' builds it, the pairs
    colliding as any other, and lists them in Compiled.overlaps (a recompile: the body is already running); 'skip'
    does not look.  Declared nestings are listed in Compiled.fitted either way."""
    assert overlaps in ('refuse', 'flag', 'skip'), overlaps
    global _FMT
    b = _Builder(scene)
    _FMT = '.17g' if scene.opts.xml_exact else '.7g'
    try:
        xml, roots = b.build()
    finally:
        _FMT = '.7g'
    model = mujoco.MjModel.from_xml_string(xml)
    fitted, bad = (), ()
    if overlaps != 'skip' and b.tree is not None:
        rows = zero_pose_overlaps(model, scene, b.cat)
        fitted = tuple((r['a'], r['b'], r['depth'], r['reference']) for r in rows if r['declared'])
        bad = [r for r in rows if not r['declared']]
        if bad and overlaps == 'refuse':
            raise Unbuildable(bad)
        bad = tuple((r['a'], r['b'], r['depth']) for r in bad)
    if scene.opts.winch_end_contact and b.tendons:
        xml, model = _with_line_end_pairs(xml, model, scene, b.cat, b.tendons)
    if scene.opts.friction_pair_ref:
        assert not scene.opts.friction_ref, 'friction_pair_ref (compile-time pairs) and friction_ref (the loop) are alternatives'
        xml, model = _with_friction_pairs(xml, model, scene, b.cat)
    for key, rec in b.mates.items():
        if scene.opts.sensors:
            rec['f'] = int(model.sensor('F|' + rec['site']).adr[0]); rec['t'] = int(model.sensor('T|' + rec['site']).adr[0])
    for key, rec in b.dsens.items():
        rec['f'] = int(model.sensor('JF|' + rec['site']).adr[0]); rec['t'] = int(model.sensor('JT|' + rec['site']).adr[0])
    h = model_hash(scene, xml, b.cat)
    return Compiled(model, xml, scene, b.joints, b.acts, b.mates, b.loops, roots, h, b.tendons, b.dsens, b.cat, b.mounts, b.drums, fitted, bad)

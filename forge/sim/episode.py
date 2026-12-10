"""The sanctioned episode loop: steps a compiled scene and turns every rated limit into a consequence.

A bare `mujoco.mj_step` loop enforces only what the engine itself carries (stall torque, force-speed line, joint
ranges, friction).  Everything that is a *rating* in the catalogue needs a rule that acts on the model, and this
loop is where those rules live.  Evidence for a capability claim (gate G1) must come from an Episode.

| limit (catalogue v1)               | read from                                   | consequence                                   |
|------------------------------------|---------------------------------------------|-----------------------------------------------|
| F-100 face interaction, tree mates | port force/torque sensors, 30 ms low-pass   | mate deleted, distal subtree separates        |
| same, loop-closing welds           | weld constraint forces, same filter         | mate deleted                                  |
| winding temperature (J-H, J-L, W,  | thermal state of the drive (data.act, kept  | unit torque-off, latched: stays off until the |
|   track, winch)                    |   across power cycles)                      |   winding is below THERMAL_RESET              |
| L-lin static hold 1330 N           | joint reaction along the screw              | drive torque-off, latched: only the 1330 N    |
|                                    |                                             |   screw friction is left and the rod slips    |
| L-lin rod side moment 8 N m        | joint reaction moment at the bearing        | rod fails: faces on the rod let go, drive off |
| pivot pin shear 1000 N             | joint reaction across the pin               | pin fails: faces on the moving part let go    |
| S-hub body moment 25 N m           | face wrenches about the hub centre          | the most loaded face of the hub lets go       |
| gripper payload 5 kg               | weight carried by the finger pads           | gripper torque-off (opens), latched           |
| gripper grip force band            | command                                     | closing command clamped to [grip_min, max]    |
| winch line of sight                | ray from the fairlead to the bob            | winch torque-off, latched; event line_blocked |

Velocity drives (W-wheel, track rollers).  The engine's dcmotor in `vel` mode is a proportional speed loop with
gain 4 x stall / no-load speed: under a load torque tau it runs tau w0 / (4 stall) slow, so a rover commanded to
zero speed on a 20 deg slope rolled back at 3.2 mm/s for ever, and at crawl speed a wheel could deliver only
4 x (crawl / no-load) of its stall torque without turning backwards (G1 pre-review 7.6, D0056 (7)).  The module's
servo closes its speed loop with integral action (velocity PI), so the loop adds it: the command the engine sees is
ctrl + z with dz/dt = (ctrl - speed) / VEL_TI, |z| <= w0 / 4 (the offset at which the proportional loop asks for
stall torque: the integrator cannot ask for more than the motor has, and the 24 V clamp and the force-speed line of
the engine stay in charge).  ctrl itself is put back after the step.  A parked drive now holds its position after
a transient of (rollback speed x VEL_TI), 0.3 mm on 20 deg.  VEL_TI = 0.1 s is ASSUMED (the data sheet gives gains
in firmware units); the hold is exact for any value, only the transient scales with it.  `enforce=False` or
VEL_TI = None gives the bare proportional loop.

World-fixed trees.  A tree in Scene.fixed has no degree of freedom at its root; if one of its jointed parts touches
static geometry the contact force, and with it every mate wrench of the tree, is undefined (about 1e16 N).  The loop
does not break faces on such a reading: it logs 'undefined_load' once and carries on.  Put the root in Scene.mount
to hold the tree by a weld instead: the wrenches are then real and forge.sim.limits.mount_wrench reads the reaction.

Not enforced (stated, not hidden): L-lin winding temperature (the catalogue gives no continuous rating for it), the
winch line break load (the 365 N stall of the drum is below it; a snatch load above 1000 N is not caught), and the
energy / power budget of the packs (forge.sim.power plugs in through the hook list below).

Hooks.  `Episode(c, d, hooks=[h, ...])`; each hook is an object with any of
    pre(ep)      called before every engine step, after the command clamps (may change ep.d.ctrl, may ep.cut(...))
    post(ep)     called after every engine step and after the limit rules of that step
    rebind(ep)   called once at construction and after every recompile (ep.c and ep.d are new objects then)
    can_latch(a, pa, b, pb) / can_release(a, b)   asked by ep.latch / ep.release; False refuses the operation
    charge(uid, joules) -> bool   billed the latch / release actuation energy and the draw-in work
    mid(ep)      only for a hook with `mid_active` true: called inside the engine step, after position, velocity and
                 the constraint reference are computed and before the solve (the step is then taken as mj_step1 +
                 mj_step2).  For completing the constraint reference only; PadStiction is the one user
or a plain callable, which is treated as `post`.  A hook acts through the public methods: ep.cut(uid, reason),
ep.power(uid, on), ep.edit(fn), ep.log(kind, key, **detail); it reads ep.c, ep.d, ep.events, ep.cuts.

Contact-model hooks (sim-v1.0, S3 + S3E).  Every Episode carries forge.sim.stiction.default_hooks() in front of
the caller's hooks, in this order: JointStiction (Coulomb joints stick below breakaway), PadStiction (gripper pads
stick inside their friction ellipse), GraspMonitor (crush flag, grasp read-out).  They are ep.contact_hooks, also
reachable as ep.joint_stiction / ep.pad_stiction / ep.grasp.  A hook of one of these classes passed by the caller
takes the place of the default one (so a tuned or instrumented instance can be used); `contact=False` builds the
bare loop (engine friction only: for A/B measurements, not for evidence).  Because they come first, their applied
forces are in the data during the step and the limit rules and already taken out when the caller's hooks run `post`:
an audit hook sees clean xfrc_applied / qfrc_applied.  The gripper payload rule weighs the pad contact forces PLUS the
PadStiction hold force (forge.sim.limits.pad_load(hold=)); PadStiction's own copy of the rule is switched off.

Sanctioned model writes (S3E).  A compiled model is frozen: nothing outside this file and WeldPool writes MjModel
(forge.validate.scan enforces it statically, forge.validate.audit at run time).  A hook that has to change what a
drive may do, or which geoms collide, does it through `ep.overrides` (class Overrides) or the wrappers below:
    ep.set_authority(uid, k, lo, hi, by=)   force / torque range of drive k of a unit (actuator_forcerange);
                                            lo = hi = None gives the native range back
    ep.set_ctrlrange(uid, k, lo, hi, by=)   command range (actuator_ctrlrange)
    ep.set_gain(uid, k, gainprm=, biasprm=, by=)   controller gains (leading entries of gainprm / biasprm)
    ep.set_contact(geoms, on, by=)          contact enable of geoms (contype / conaffinity; off = collides with nothing)
    ep.restore_overrides(by=None)           undo every override (of one owner)
Each write is
    logged        event 'override' (field, index, value, owner) in ep.events for the wrappers; every write, wrappers
                  or not, goes to the bounded journal ep.overrides.journal and to the counter ep.overrides.n
    reversible    the native value of every touched entry is kept: restore() puts it back, a recompile starts from a
                  fresh native model and hooks re-apply their state in rebind(ep)
    fingerprinted Overrides.fingerprint() hashes the active override set (stable, empty set = '0'); the audit
                  (forge.validate.audit.Audit(..., overrides=ep.overrides)) fingerprints the model with the natives
                  put back, so a sanctioned override is not a mutation and any other write still is.
Only the fields in Overrides.FIELDS can be written.  forge.sim.power.PowerModel (dead bus, brownout caps) is the
first user: as a hook it writes through ep.overrides, stand-alone through its own Overrides(model).
"""
from __future__ import annotations
from collections import deque
import hashlib
import numpy as np
import mujoco
from .compile import THERMAL_TRIP
from .connector import BreakMonitor, Latch, break_rule, loop_wrenches, live_latches
from .topology import retopo
from . import limits as L

G = 9.81
THERMAL_RESET = 0.8 * THERMAL_TRIP     # assumed: a tripped drive restarts 15 K below its trip temperature
PERMANENT = ('rod_side', 'pin_shear')  # reasons no restore clears
VEL_TI = 0.1                           # s, integral time of the velocity loop of a `vel` drive (ASSUMED; see below)
# what mj_step2 reads from mj_step1 (besides the state and the applied forces, which have their own checks)
MID_FIELDS = ('efc_aref', 'efc_J', 'efc_D', 'efc_R', 'efc_KBIP', 'efc_frictionloss', 'efc_margin', 'efc_vel', 'efc_type', 'efc_id',
              'qfrc_bias', 'qfrc_passive', 'qLD', 'qLDiagInv', 'ctrl')
GHOST_DEPTH = 0.001                    # m: two units overlapping deeper than this when their mate goes stay excluded from
GHOST_EVERY = 25                       # collision until they have separated (checked every GHOST_EVERY steps); 0 = off
GHOST_CLEAR = 0.02                     # m, search distance of the separation check
CONVECTIVE_ROLL = True                 # ... following the contact point of a round geom, not the material point its spin carries
_ROUND = (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER))
FRICTION_SAT_TOL = 0.03                # SimOptions.friction_sat: share by which the normal force of a sliding contact may exceed
                                       # that of its normal row alone.  It sets how far outside the stick boundary the friction
                                       # reference is put (0 = on it) and how fast a friction force that must change follows
                                       # (tol / mu^2 of mu N per step).  It must stay below 1 - d (0.05 to 0.1), see FrictionSat.
                                       # Read on the turning reproducer: 0.01 to 0.05 all keep the wheels down at both tiers;
                                       # the scrub moment is 0.86 / 0.96 / 1.01 of the two-rim-point value at 0.01 / 0.03 / 0.05
CONVECTIVE = True                      # every contact friction row gets the velocity-product term the engine leaves out
CONVECTIVE_EPS = 1e-9                  # (Episode._convective, SIM-D ticket T13b); rows whose term is below this [m/s^2] are left alone
LATCH_YIELD = True                     # velocity drives hold their integrator while a latch is drawing (Episode._vel_pre)
UNDEFINED_U = 1e6                      # face utilisation no load can reach: the wrench comes from a blocked contact


FRICTION_CLASSES = ('roll', 'glide', 'part', 'object')
ROLL_FAMILIES = ('W-wheel', 'T-track')


class FrictionSat:
    """SimOptions.friction_sat: limit the reference of the friction rows of every sliding contact to what the cone can
    meet.  mid() is called between mj_step1 and mj_step2 (after Episode._convective, so on the completed reference),
    post() after mj_step2.  Works on any model with the elliptic cone; the engine-only scripts of
    docs/experiments/S3E/simf use it the same way.

    Per contact, with n the normal row and t its two tangential rows, j = (row acceleration) - aref:
      stick zone          friction force D_t |j_t| < mu N, N = D_n (-j_n): the normal force does not depend on j_t
      stick boundary      D_t |j_t| = mu N
      outside it          N = D_n / (1 + mu^2 D_n / D_t) (mu |j_t| - j_n)    (the elliptic cone; SIMF.md 6.2)
    so every bit of |j_t| beyond the boundary is added to the normal force.  The engine's aref_t = -b u makes
    |j_t| = b |u| in steady sliding, which is what opens the contact above v*.

    What is done.  The tangential row acceleration at the solution is estimated as a_t = J (qacc_smooth of this step
    + what the constraints added on the last step): applied loads, drives and gravity without lag, constraint forces
    with one step of lag.  Where the engine's reference would leave |a_t - aref_t| above c = kappa mu N / D_t, it is
    moved to

        aref_t <- a_t - c e,      e = (a_t - aref_t) / |a_t - aref_t|

    At a contact that slides steadily a_t is exact, the solve ends at |j_t| = c just outside the boundary, the
    friction force is mu N against e, and the normal force exceeds that of the normal row by the share tol:
    kappa = 1 + tol (1 + d / (1 - d)) D_t / (D_n mu^2).  A friction force that has to change closes the difference
    by about tol / mu^2 of mu N per step (in the stick zone, where it costs no normal force): 4 % per step at mu 0.9.
    tol = FRICTION_SAT_TOL has to stay below 1 - d (0.05 to 0.1): a contact at zero depth already carries the share
    d of its load, so a steady excess of 1 - d opens it.

    Not touched: a contact whose estimated |j_t| is inside c (it sticks, or creeps below v_reg), and one whose
    reference asks for less slip removal than is already happening (j_t . u <= 0: the last steps of a stop, where
    the engine's reference is feasible again and the lagged estimate is not).  Rows of `skip` (gripper pads),
    torsional and rolling rows (condim 4, 6) keep the engine's reference.

    N comes from the contact's last solve (matched by geom pair and nearest point); for a new contact
    N = D_n (aref_n - a0_n) (1 - d), what it would carry alone.  mid() calls mj_fwdActuation and mj_fwdAcceleration,
    which mj_step2 calls again on the same state: same result."""

    def __init__(self):
        self.m, self.prev, self.rows = None, None, 0

    def post(self, m, d):
        nc = d.ncon
        con = d.contact
        adr = con.efc_address[:nc]
        k = np.flatnonzero((adr >= 0) & (con.dim[:nc] >= 3))
        n = adr[k]
        key = con.geom1[k].astype(np.int64) * (m.ngeom + 1) + con.geom2[k]
        self.m, self.prev = m, (key, con.pos[k].copy(), d.efc_force[n].copy())

    def mid(self, m, d, skip=None, tol=None):
        nc = d.ncon
        if not nc:
            return 0
        con = d.contact
        adr = con.efc_address[:nc]
        sel = (adr >= 0) & (con.dim[:nc] >= 3) & (con.friction[:nc, 0] > 0)
        if skip is not None and skip.any():
            sel &= ~skip[np.clip(adr + 1, 0, max(len(skip) - 1, 0))]
        idx = np.flatnonzero(sel)
        if not len(idx):
            return 0
        qc = d.qacc - d.qacc_smooth                # the last step's solve: what the constraints added
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        acc, acc0 = np.zeros(d.nefc), np.zeros(d.nefc)
        mujoco.mj_mulJacVec(m, d, acc, d.qacc_smooth + qc)
        mujoco.mj_mulJacVec(m, d, acc0, d.qacc_smooth)
        n = adr[idx]
        rows = n[:, None] + np.array([1, 2])[None, :]
        mu = con.friction[idx, 0]
        Dn, Dt = d.efc_D[n], d.efc_D[rows[:, 0]]
        imp = np.clip(d.efc_KBIP[n, 2], 0.0, 0.9999)
        N = Dn * np.maximum(d.efc_aref[n] - acc0[n], 0.0) * (1.0 - imp)          # a new contact, alone
        if self.prev is not None and self.m is m and len(self.prev[0]):
            pk, pp, pn = self.prev
            key = con.geom1[idx].astype(np.int64) * (m.ngeom + 1) + con.geom2[idx]
            dist = ((con.pos[idx][:, None, :] - pp[None, :, :]) ** 2).sum(2)
            dist[key[:, None] != pk[None, :]] = np.inf
            q = dist.argmin(1)
            hit = np.isfinite(dist[np.arange(len(idx)), q])
            N[hit] = pn[q[hit]]
        tol = FRICTION_SAT_TOL if tol is None else tol
        kappa = 1.0 + tol * (1.0 + imp / (1.0 - imp)) * Dt / (Dn * mu ** 2)
        lim = kappa * mu * N / Dt
        j = acc[rows] - d.efc_aref[rows]
        mag = np.hypot(j[:, 0], j[:, 1])
        big = (mag > lim) & ((j * d.efc_vel[rows]).sum(1) > 0)
        if big.any():
            d.efc_aref[rows[big]] = acc[rows[big]] - j[big] * (lim[big] / mag[big])[:, None]
        k = int(big.sum())
        self.rows += k
        return k


def contact_classes(c):
    """Per geom of a compiled scene: 0 gripper module (left alone), 1 roll (cylinder of a wheel / track module), 2 glide
    (sphere of an E-term module: the caster ball), 3 any other robot geom, 4 environment fixed to the world, 5 movable
    environment.  The class of a contact: robot against environment = the robot geom's class; robot against robot =
    'part'; environment against environment = 'object'; anything with a gripper module = none."""
    m = c.model
    units = c.scene.morph.units
    out = np.zeros(m.ngeom, np.int8)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        uid = m.body(b).name.rpartition('/p')[0]
        if uid in units:
            fam = c.spec(uid).family
            if fam == 'G-grip':
                out[g] = 0
            elif fam in ROLL_FAMILIES and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                out[g] = 1
            elif fam == 'E-term' and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                out[g] = 2
            else:
                out[g] = 3
        else:
            out[g] = 4 if m.body_weldid[b] == 0 else 5
    return out


def pair_class(cls, g1, g2):
    """Index into FRICTION_CLASSES of the contacts between geoms g1 and g2 (arrays), -1 = none (a gripper module, or
    environment fixed to the world on both sides)."""
    a, b = cls[g1], cls[g2]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    out = np.full(len(lo), -1)
    robot = (lo >= 1) & (lo <= 3)
    out[robot & (hi >= 4)] = lo[robot & (hi >= 4)] - 1          # robot geom against the environment: the robot geom's class
    out[robot & (hi <= 3)] = 2                                   # robot against robot: 'part'
    out[(lo >= 4) & (hi == 5)] = 3                               # a movable environment body against the environment
    return out


def friction_tc(c, g1, g2, cls=None):
    """Friction reference time constant [s] of the contacts between geoms g1 and g2 (arrays) under the scene's
    SimOptions.friction_ref; nan where the class is not listed (the engine's reference stays)."""
    ref = dict(c.scene.opts.friction_ref)
    assert set(ref) <= set(FRICTION_CLASSES), ref
    pc = pair_class(contact_classes(c) if cls is None else cls, g1, g2)
    tab = np.array([float(ref.get(k, np.nan)) for k in FRICTION_CLASSES] + [np.nan])
    return tab[pc]


class Overrides:
    """The one sanctioned way to change a compiled model during an episode: per-entry overrides of a short list of
    actuator and contact fields, with the native value kept (see the module docstring).  One object per MjModel."""

    FIELDS = ('actuator_forcerange', 'actuator_forcelimited', 'actuator_ctrlrange', 'actuator_ctrllimited',
              'actuator_gainprm', 'actuator_biasprm', 'geom_contype', 'geom_conaffinity')

    def __init__(self, model, clock=None, journal=4096):
        self.model = model
        self.native = {}            # (field, index) -> native value (copy)
        self.owner = {}             # (field, index) -> who set it last
        self.journal = deque(maxlen=journal)     # (t, field, index, value | None, owner)
        self.n = 0                  # writes so far
        self.clock = clock or (lambda: 0.0)

    def set(self, field, index, value, by=''):
        """model.<field>[index] = value.  Returns True when the model changed."""
        assert field in self.FIELDS, f'{field} cannot be overridden'
        key = (field, int(index))
        old = np.array(getattr(self.model, field)[key[1]], copy=True)
        new = np.broadcast_to(np.asarray(value, old.dtype), old.shape)
        if np.array_equal(old, new):
            return False
        if key not in self.native:
            self.native[key] = old
        getattr(self.model, field)[key[1]] = new          # the one run-time model write of forge (forge.validate.scan)
        if np.array_equal(self.native[key], new):       # back at the native value: no longer an override
            del self.native[key]; self.owner.pop(key, None)
        else:
            self.owner[key] = by
        self.n += 1
        self.journal.append((float(self.clock()), field, key[1], np.array(new, copy=True).tolist(), by))
        return True

    def reset(self, field, index, by=''):
        """Native value back on one entry."""
        key = (field, int(index))
        if key in self.native:
            return self.set(field, index, self.native[key], by)
        return False

    def restore(self, by=None):
        """Native values back on every entry (set by owner `by`, or all). Returns the number of entries restored."""
        keys = [k for k in self.native if by is None or self.owner.get(k) == by]
        for f, i in keys:
            self.reset(f, i, by or '')
        return len(keys)

    def active(self):
        """{(field, index): (value now, native value, owner)} of every entry that differs from the compiled model."""
        return {k: (np.array(getattr(self.model, k[0])[k[1]], copy=True), v.copy(), self.owner.get(k, ''))
                for k, v in self.native.items()}

    def fingerprint(self):
        """Short hash of the active override set ('0' when the model is native)."""
        if not self.native:
            return '0'
        h = hashlib.sha1()
        for (f, i) in sorted(self.native):
            h.update(f'{f}[{i}]'.encode()); h.update(np.ascontiguousarray(getattr(self.model, f)[i]).tobytes())
        return h.hexdigest()[:12]

    def native_array(self, field):
        """Copy of model.<field> with every override undone (what the compiler produced)."""
        arr = np.array(getattr(self.model, field), copy=True)
        for (f, i), v in self.native.items():
            if f == field:
                arr[i] = v
        return arr


LOAD_TYPES = (('forge.validate.audit', 'Load'),)      # test loads a ledger accepts when an audit declares them
STATE_FIELDS = ('qpos', 'qvel', 'act')                # + time: what only the engine (or a recompile) may change


class EditRefused(RuntimeError):
    """Episode.edit will not make this change (a mate outside the latch capture zone; a setup edit after t = 0)."""


class Ledger:
    """Run-time ledger of the loop itself (D0056 (2)); one per Episode, kept across recompiles.

    Forces.  Episode.step calls `forces()` after the last `pre` hook and immediately before mj_step, so it sees the
    xfrc_applied / qfrc_applied the engine is about to integrate, whatever a hook does afterwards.  Sanctioned and
    subtracted through their `_x` / `_q` mirrors: the episode's contact hooks (joint and pad stiction), a
    forge.sim.connector latch that is drawing on this data (they register themselves), and test loads
    (forge.validate.audit.Load) an Audit has declared.  Anything left counts as an unsanctioned step.  `loads` counts
    the steps each declared test load was live, so an audit that did not declare that load can still object.

    State.  `snap()` is taken right after mj_step (and after a recompile); `check()` runs before the next mj_step and
    on demand (Audit.summary): qpos, qvel, act and time must be exactly what the engine left.  A write in between (a
    joint teleport through Compiled.set_q, a velocity kick, a cooled winding, a second mj_step outside the loop) is a
    state discontinuity: counted and listed in `breaks`.  Topology changes go through Episode.edit, which re-snaps.

    The ledger only counts (it does not write to ep.events, which the limit tests and the task guards read as the
    list of physical consequences); forge.validate.audit.Audit turns the counts into a verdict."""

    def __init__(self, ep):
        self.ep = ep
        self.n = 0
        self.x_steps = self.q_steps = self.latch_steps = 0
        self.peak, self.first = 0.0, None
        self.loads = {}             # id(load) -> [load, steps live]
        self._declared = []
        self.n_state, self.breaks = 0, []
        self._snap = None
        # Loop-closing welds.  A latch seats inside its seat band (0.5 mm, 0.5 deg); when the mate closes a loop the
        # weld that replaces the latch pulls that residual shut against whatever holds the chain, and that work was in
        # nobody's books (SIM-D defect 2: 7.5 mJ per cycle on a servo-held arm).  `weld()` meters it after every
        # step: constraint force of the loop welds times the constraint-space velocity after the step.  `w_weld` is
        # the signed sum, `weld_allow` what the seated latches may legally have delivered that way (force cap x seat
        # band + torque cap x seat angle per closure); an Audit books min(w_weld, weld_allow) as a known source and
        # leaves anything beyond it in the residual; Episode bills the positive part to the pack.
        self.w_weld = self.w_weld_pos = self.weld_allow = 0.0
        self.e_flex, self.flex_releases = 0.0, 0     # elastic energy of face flexures that went with their joints when a loop opened [J]
        self.closures = 0
        self._weld_m, self._weld_ids = None, ()
        self.ghosts = 0                     # unit pairs kept excluded after a mate went with their geometry overlapping (T11)
        self.edits, self.n_edit = [], 0     # named entry of every Episode.edit / release (T9); edits that broke the books
        self._seen = [False, False, False, set()]
        self.aref_rows, self.aref_peak, self.n_mid = 0, 0.0, 0      # pad friction rows completed in the mid slot; breaks there
        self._pad_m, self._pad_masks = None, None

    def declare(self, sources):
        for s in sources:
            if (type(s).__module__, type(s).__name__) in LOAD_TYPES and not any(s is o for o in self._declared):
                self._declared.append(s)

    def weld(self):
        """Work of the loop-closing welds over the step just taken [J] (0.0 when the scene has none)."""
        c, d = self.ep.c, self.ep.d
        m = c.model
        if self._weld_m is not m:
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, n) for n in c.loops.values()]
            self._weld_m, self._weld_ids = m, np.array([i for i in ids if i >= 0], int)
        if not len(self._weld_ids) or not d.nefc:
            return 0.0
        rows = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & np.isin(d.efc_id, self._weld_ids)
        if not rows.any():
            return 0.0
        jv = np.zeros(d.nefc)
        mujoco.mj_mulJacVec(m, d, jv, d.qvel)
        p = float(d.efc_force[rows] @ jv[rows]) * m.opt.timestep
        self.w_weld += p
        self.w_weld_pos += max(0.0, p)
        return p

    # ---- the mid-step slot (D0064 condition 1)
    def mid_snap(self):
        """Copy of everything mj_step2 reads that mj_step1 computed (constraint rows, bias and passive forces, the
        factorised inertia, contact friction), taken before the mid hooks run."""
        d = self.ep.d
        n = d.nefc
        out = {}
        for f in MID_FIELDS:
            v = getattr(d, f, None)
            if v is not None:
                out[f] = np.array(v[:n] if f.startswith('efc_') and f != 'efc_J' else v, copy=True)   # efc_J is flat (dense or sparse)
        nc = d.ncon
        out['contact.friction'] = np.array(d.contact.friction[:nc], copy=True)
        out['contact.frame'] = np.array(d.contact.frame[:nc], copy=True)
        return n, out

    def pad_rows(self):
        """Constraint rows a pad-stiction hook may complete: the two friction rows of every elliptic contact between
        a gripper finger and a body that is not of its own module.  Worked out here from the compiled scene, not
        taken from the hook."""
        c, d = self.ep.c, self.ep.d
        m = c.model
        if self._pad_m is not m:
            from .grasp import _grippers, _masks
            g = _grippers(c)
            self._pad_m, self._pad_masks = m, (_masks(m, g) if g else None)
        rows = np.zeros(d.nefc, bool)
        if self._pad_masks is None or m.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC:
            return rows
        fing, own = self._pad_masks
        nc = d.ncon
        con = d.contact
        b1, b2 = m.geom_bodyid[con.geom1[:nc]], m.geom_bodyid[con.geom2[:nc]]
        adr = con.efc_address[:nc]
        sel = ((fing[b1] & (own[b2] != own[b1])) | (fing[b2] & (own[b1] != own[b2]))) & (adr >= 0) & (con.dim[:nc] >= 3)
        for a in adr[sel]:
            rows[a + 1:a + 3] = True
        return rows

    def mid_check(self, snap):
        """After the mid hooks: only efc_aref may have changed, and only on pad friction rows.  Anything else is a
        break of the step (reported with the state breaks: an Audit lists it as a mutation, AuditGuard fails)."""
        n, old = snap
        d = self.ep.d
        bad = []
        if d.nefc != n:
            bad.append('efc.nefc')
            n = min(n, d.nefc)
        for f, v0 in old.items():
            if f.startswith('contact.'):
                v1 = getattr(d.contact, f.split('.', 1)[1])[:len(v0)]
            else:
                v1 = getattr(d, f)
                v1 = v1[:n] if f.startswith('efc_') and f != 'efc_J' else v1
            if v1.shape != v0.shape:
                bad.append('efc.' + f if not f.startswith('efc_') else f.replace('efc_', 'efc.', 1))
                continue
            if np.array_equal(v1, v0):
                continue
            if f == 'efc_aref':
                ch = v1 != v0
                ok = self.pad_rows()[:n]
                self.aref_rows += int((ch & ok).sum())
                if (ch & ok).any():
                    self.aref_peak = max(self.aref_peak, float(np.abs(v1 - v0)[ch & ok].max()))
                if (ch & ~ok).any():
                    r = int(np.flatnonzero(ch & ~ok)[0])
                    bad.append(f'efc.aref row {r} (not a pad friction row)')
            else:
                bad.append(('mid.' + f) if not f.startswith('efc_') else f.replace('efc_', 'efc.', 1))
        if bad:
            self.n_mid += 1
            if len(self.breaks) < 16:
                self.breaks.append(dict(t=float(d.time), fields=bad))
        return bad

    def close(self, allow):
        """A latch seated a loop-closing mate: `allow` joules of weld work are the latch's own from here on."""
        self.closures += 1
        self.weld_allow += float(allow)

    def weld_booked(self):
        return max(0.0, min(self.w_weld, self.weld_allow))

    def snap(self):
        d = self.ep.d
        self._snap = (d, d.qpos.copy(), d.qvel.copy(), d.act.copy(), float(d.time))

    def check(self):
        """Compare the live state with the last snapshot; returns the list of fields that differ."""
        s, d = self._snap, self.ep.d
        if s is None:
            return []
        if s[0] is not d:
            bad = ['state.data']                      # the MjData object was swapped outside Episode.edit
        else:
            bad = ['state.' + f for f, v in zip(STATE_FIELDS, s[1:4]) if not np.array_equal(v, getattr(d, f))]
            if s[4] != d.time:
                bad.append('state.time')
        if bad:
            self.n_state += 1
            if len(self.breaks) < 16:
                self.breaks.append(dict(t=float(d.time), fields=bad))
            self.snap()                               # one write, one count
        return bad

    def forces(self, again=False):
        """again: a second look within the same step (after a mid-step hook); the step is not counted twice."""
        ep, d = self.ep, self.ep.d
        self.n += not again
        if not again:
            self._seen = [False, False, False, set()]     # counted in this step so far: xfrc, qfrc, a latch, test loads
        seen = self._seen
        x, q = d.xfrc_applied, d.qfrc_applied
        if not (x.any() or q.any()):
            return
        x, q = x.copy(), q.copy()
        from .connector import live_latches
        latches = live_latches(d)
        for s in ep.contact_hooks + latches:
            sx, sq = getattr(s, '_x', None), getattr(s, '_q', None)
            if sx is not None and sx.shape == x.shape:
                x -= sx
            if sq is not None and getattr(sq, 'shape', None) == q.shape:
                q -= sq
        self.latch_steps += bool(latches) and not seen[2]
        seen[2] = seen[2] or bool(latches)
        for s in self._declared:
            if s._x.shape == x.shape and s._x.any():
                x -= s._x
                self.loads.setdefault(id(s), [s, 0])[1] += id(s) not in seen[3]
                seen[3].add(id(s))
        mx, mq = float(np.abs(x).max()) if x.size else 0.0, float(np.abs(q).max()) if q.size else 0.0
        self.x_steps += mx > 1e-9 and not seen[0]
        self.q_steps += mq > 1e-9 and not seen[1]
        seen[0], seen[1] = seen[0] or mx > 1e-9, seen[1] or mq > 1e-9
        if max(mx, mq) > 1e-9:
            self.peak = max(self.peak, mx, mq)
            if self.first is None:
                self.first = dict(t=float(d.time), kind='xfrc' if mx >= mq else 'qfrc', at='before mj_step',
                                  body=ep.c.model.body(int(np.abs(x).max(1).argmax())).name if mx >= mq else None)

    def summary(self):
        return dict(steps=self.n, unsanctioned_xfrc_steps=int(self.x_steps), unsanctioned_qfrc_steps=int(self.q_steps),
                    peak=self.peak, first=self.first, latch_steps=int(self.latch_steps),
                    test_load_steps=int(sum(v[1] for v in self.loads.values())),
                    state_breaks=self.n_state, state_first=self.breaks[0] if self.breaks else None,
                    weld=dict(work=self.w_weld, positive=self.w_weld_pos, allowance=self.weld_allow, booked=self.weld_booked(),
                              closures=self.closures),
                    flex=dict(released_J=self.e_flex, joints=int(self.flex_releases)),
                    mid=dict(aref_rows=int(self.aref_rows), aref_peak=self.aref_peak, breaks=int(self.n_mid),
                             loop_rows=int(self.ep.conv_rows), loop_peak=float(self.ep.conv_peak),
                             friction_ref_rows=int(self.ep.fr_rows)),
                    ghosts=int(self.ghosts),
                    edits=dict(n=len(self.edits), flagged=int(self.n_edit), refused=sum(1 for e in self.edits if e.get('refused')),
                               entries=[dict(e) for e in self.edits[-32:]]))


class Episode:
    def __init__(self, c, d=None, hooks=(), strength=None, enforce=True, contact=True):
        self.c = c
        self.d = mujoco.MjData(c.model) if d is None else d
        hooks = list(hooks)
        self.contact_hooks = []
        self.joint_stiction = self.pad_stiction = self.grasp = None
        if contact:
            from .stiction import JointStiction, default_hooks
            from .grasp import PadStiction, GraspMonitor
            slots = (('joint_stiction', JointStiction), ('pad_stiction', PadStiction), ('grasp', GraspMonitor))
            for (attr, cls), dflt in zip(slots, default_hooks()):
                mine = next((h for h in hooks if isinstance(h, cls)), None)
                if mine is not None:
                    hooks.remove(mine)
                setattr(self, attr, mine or dflt)
                self.contact_hooks.append(mine or dflt)
            if self.grasp.stiction is None:
                self.grasp.stiction = self.pad_stiction
        else:
            for h in hooks:
                if type(h).__name__ == 'PadStiction':
                    self.pad_stiction = h
        self.hooks = self.contact_hooks + hooks
        self.events = []            # dict(t, kind, key, ...) in order
        self.cuts = {}              # uid -> reason: drives forced torque-off by a rule; latched
        self.failed = set()         # units whose mechanism failed for good (pin, rod)
        self.strength = dict(strength or {})
        self.enforce = enforce
        self._born = {}
        self.overrides = None
        self.override_writes = 0     # sanctioned model writes on models already retired by a recompile
        self.ledger = Ledger(self)   # forces just before mj_step and state continuity between steps (D0056 (2))
        self._weld_pay, self._weld_billed = (), 0.0
        self._jdp = self._jdr = None
        self._fr_m, self._fr_cls, self.fr_rows = None, None, 0     # friction rows put on a class reference (SimOptions.friction_ref)
        self.fsat = FrictionSat()                    # SimOptions.friction_sat; .rows: contact-steps whose friction reference was limited
        self.conv_rows, self.conv_peak = 0, 0.0      # friction rows the loop completed (Episode._convective); largest term [m/s^2]
        self._ghost, self._ug_m, self._ug = {}, None, {}     # unit pairs kept excluded after their mate went: (a, b) -> depth [m]
        self._bind(None)

    # ------------------------------------------------------------------ bookkeeping
    def _bind(self, old):
        c, m = self.c, self.c.model
        if self.overrides is None or self.overrides.model is not m:      # a recompiled model is native again
            if self.overrides is not None:
                self.override_writes += self.overrides.n
            self.overrides = Overrides(m, clock=lambda: self.d.time)
            self.overrides.ledger = self.ledger      # how an Audit given `overrides=` finds the loop's ledger
        mon = BreakMonitor(c, t0=self._born, strength=self.strength)
        if old is not None:          # surviving faces keep their filtered load
            idx = {k: i for i, k in enumerate(old.keys)}
            ou = getattr(old, 'u', None)
            for i, k in enumerate(mon.keys):
                # ... unless that load was an undefined reading (blocked contact on a world-fixed tree): a filter
                # holding 1e14 decays through the breaking range for a second and opened healthy faces (AS2 #2)
                if k in idx and np.all(np.isfinite(old.filt[idx[k]])) and (ou is None or ou[idx[k]] < UNDEFINED_U):
                    mon.filt[i] = old.filt[idx[k]]
        self.mon = mon
        self._undef = False
        self.tau = break_rule(c).tau
        self._f = getattr(self, '_f', {})
        units = c.scene.morph.units
        lim = {u: dict(c.spec(u).limits) for u in units}
        self._lin = [k for k in c.dsens if 'static_hold' in lim[k[0]]]
        self._pin = [k for k in c.dsens if 'pin_shear' in lim[k[0]]]
        self._hub = [u for u in units if 'body_moment' in lim[u]]
        self._lim = lim
        self._grip = {}
        for u in units:
            if 'payload' in lim[u] and (u, 0) in c.acts:
                sp = c.spec(u)
                fingers = {m.body(f'{u}/p{k}').id for k in range(1, sp.nparts)}
                own = fingers | {m.body(f'{u}/p0').id}
                aids = [c.acts[(u, k)][0] for k in range(len(sp.drives)) if c.acts.get((u, k), (None,))[0] is not None]
                self._grip[u] = (fingers, own, aids, lim[u])
        vel = [(key, a[0]) for key, a in c.acts.items() if a[0] is not None and a[2] == 'vel'
               and int(m.actuator_trntype[a[0]]) == 0]
        zs = dict(zip(getattr(self, '_vel_keys', ()), getattr(self, '_vel_z', ())))
        self._vel_keys = [k for k, _ in vel]
        self._vel_a = np.array([a for _, a in vel], int)
        self._vel_dof = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for _, a in vel], int)
        self._vel_gear = np.array([m.actuator_gear[a, 0] for _, a in vel], float)
        self._vel_max = np.array([c.spec(k[0]).drives[k[1]].w0 / 4.0 for k, _ in vel], float)
        self._vel_z = np.array([zs.get(k, 0.0) for k, _ in vel], float)      # integrator states survive a recompile
        self._winch = []
        for (u, k) in c.tendons:
            ex, bob = m.site(f'{u}/exit{k}').id, m.site(f'{u}/bob{k}').id
            self._winch.append((u, k, ex, bob, int(m.site_bodyid[ex]), int(m.site_bodyid[bob])))
        for h in self.hooks:
            if hasattr(h, 'rebind'):
                h.rebind(self)
        if self.pad_stiction is not None:
            self.pad_stiction.payload = {}       # the payload rule is this loop's (rule 5, with the hold force)
        self.ledger.snap()           # construction and every recompile: the state from here on is the engine's

    def identity(self):
        """What produced this episode's numbers (D0056 (3)): the compiled model's hash (forge.sim.compile.model_hash:
        MJCF, catalogue specs, options, mate order, simulator constants), the loop flags, the hooks in order (class
        and module; a hook may add `identity()` for its own parameters), the per-face strength factors, the
        overrides in force.  `hash` is its digest: results that share it ran the same physics under the same loop."""
        hooks = []
        for h in self.hooks:
            t = type(h)
            hooks.append((f'{t.__module__}.{t.__qualname__}', repr(h.identity()) if hasattr(h, 'identity') else ''))
        return dict(model=self.c.hash, enforce=bool(self.enforce), contact=bool(self.contact_hooks), hooks=hooks,
                    strength=sorted((repr(k), float(v)) for k, v in self.strength.items()),
                    overrides=self.overrides.fingerprint())

    @property
    def hash(self):
        import hashlib
        return hashlib.sha1(repr(sorted(self.identity().items())).encode()).hexdigest()[:12]

    def log(self, kind, key, **detail):
        ev = dict(t=float(self.d.time), kind=kind, key=key, **detail)
        self.events.append(ev)
        return ev

    # ------------------------------------------------------------------ edits (SIM-D ticket T9)
    def _poses(self):
        """{body name: (position, quaternion)} of the live state, on scratch data (nothing is recomputed in self.d),
        the scratch data (kinematics and velocities done), total mass."""
        m = self.c.model
        ds = mujoco.MjData(m)
        ds.qpos[:], ds.qvel[:] = self.d.qpos, self.d.qvel
        mujoco.mj_kinematics(m, ds); mujoco.mj_comPos(m, ds); mujoco.mj_comVel(m, ds)
        return {m.body(i).name: (ds.xpos[i].copy(), ds.xquat[i].copy()) for i in range(1, m.nbody)}, ds, float(m.body_mass.sum())

    def _flex(self, ds):
        """{joint name: (deflection angle [rad], anchor in the world, stiffness [N m/rad], rated moment [N m], mate key)}
        of the face flexures (catalogue v1: the faces of a closed loop are ball joints with the face stiffness,
        forge.sim.compile)."""
        m, out, v = self.c.model, {}, np.zeros(3)
        rated = {f"flex|{e['site']}": (k, float(e['bend'])) for k, e in self.c.mates.items()}
        for j in range(m.njnt):
            name = m.joint(j).name
            if name.startswith('flex|'):
                a = m.jnt_qposadr[j]
                mujoco.mju_subQuat(v, ds.qpos[a:a + 4], m.qpos_spring[a:a + 4])
                key, bend = rated.get(name, (None, np.inf))
                bend = min(float(getattr(getattr(self.mon, 'P', None), 'CONN_M', np.inf)), bend)   # the face rule: the lower of the two
                bend *= max(1.0, float((self.strength or {}).get(key, 1.0)))        # a jig-rated face (strength > 1) is rated so
                out[name] = (float(np.linalg.norm(v)), ds.xanchor[j].copy(), float(m.jnt_stiffness[j]), bend, key)
        return out

    def _edit_pre(self, fn, setup, kind=None):
        """Before an edit: what it will change (the morphology after `fn`, on a copy), and the refusal of a mate made
        outside the latch capture zone.  Returns the snapshot `_edit_post` compares with."""
        if setup and self.d.time > 0.0:
            raise EditRefused(f'a setup edit is only allowed before t = 0 (now t = {self.d.time:.4f} s)')
        mo0 = self.c.scene.morph
        mo = mo0.copy()
        if fn is not None:
            fn(mo)
        k0 = {mt.key(): mt for mt in mo0.mates}
        k1 = {mt.key(): mt for mt in mo.mates}
        poses, ds, mass = self._poses()
        pre = dict(poses=poses, mass=mass, units=dict(mo0.units), mates=set(k0), setup=bool(setup), kind=kind,
                   t=float(self.d.time), added=[k for k in k1 if k not in k0], port=None,
                   loops={k: ds.site_xpos[self.c.model.site(f'{k[0][0]}:{k[0][1]}').id].copy() for k in self.c.loops},
                   flex=self._flex(ds))
        for k in pre['added']:
            mt = k1[k]
            if mt.a not in mo0.units or mt.b not in mo0.units:
                continue                           # a unit that comes with the edit has no pose to check (mass entry)
            try:
                L = Latch(self.c, mt.a, mt.pa, mt.b, mt.pb, mt.roll)
                dp, rv, dv, _ = L.error(ds)
                ok = L.in_zone(ds)
            except KeyError:
                dp = rv = dv = None
                ok = False
            pre['port'] = ds.site_xpos[L.s1].copy() if dp is not None else None
            if not ok and not setup:
                gap = None if dp is None else float(np.linalg.norm(dp))
                entry = dict(t=pre['t'], step=self.ledger.n, kind=['mate'], refused=True, mates_added=[k], setup=False,
                             offset=gap, angle=None if rv is None else float(np.linalg.norm(rv)),
                             speed=None if dv is None else float(np.linalg.norm(dv)), units=[mt.a, mt.b])
                self.ledger.edits.append(entry)
                self.log('edit_refused', k, why='mate outside the latch capture zone', offset=gap)
                raise EditRefused(f'mate {k} refused: the ports are '
                                  + ('not mating frames of this scene' if gap is None else f'{1e3 * gap:.1f} mm apart, ')
                                  + 'outside the latch capture zone; a mate is made by a latch, or by a setup edit before t = 0')
        return pre

    def _edit_post(self, pre):
        """After an edit: the named entry (kind, units, pose jump, mass change) in the ledger's edit journal.  A mass
        change, or a pose jump beyond what a seated latch leaves (seat band + reach x seat angle), outside a setup
        edit is also a break of the ledger (an Audit lists it as a mutation, AuditGuard fails) and an event."""
        mo = self.c.scene.morph
        poses, _, mass = self._poses()
        k1 = {mt.key() for mt in mo.mates}
        ua, ur = sorted(set(mo.units) - set(pre['units'])), sorted(set(pre['units']) - set(mo.units))
        ma, mr = sorted(k1 - pre['mates']), sorted(pre['mates'] - k1)
        kind = ([pre['kind']] if pre['kind'] else []) + ['mate'] * bool(ma) + ['unmate'] * bool(mr) + ['add'] * bool(ua) + ['remove'] * bool(ur)
        kind += ['rigidify'] * any(k in self.c.mates for k in pre['loops'])
        jump, ang, who, reach = 0.0, 0.0, None, 0.0
        q = np.zeros(4); qn = np.zeros(4); v = np.zeros(3)
        # Faces that were flexures of a closed loop and are rigid again (the loop opened): their elastic deflection goes
        # with the joint, so every body beyond such a face moves by at most angle x distance to it.  That movement is
        # the release of a deflection the state already held (bounded by the face rating over the face stiffness: a
        # face deflected further has broken), not a relocation; it is recorded, and only what it cannot explain counts.
        m1 = self.c.model
        gone = {n: f for n, f in pre['flex'].items() if mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_JOINT, n) < 0}
        excess, flex_jump = 0.0, 0.0
        for name, (p1, q1) in poses.items():
            if name not in pre['poses']:
                continue
            p0, q0 = pre['poses'][name]
            dj = float(np.linalg.norm(p1 - p0))
            fj = sum(f[0] * float(np.linalg.norm(p0 - f[1])) for f in gone.values()) if dj > 1e-9 else 0.0
            flex_jump = max(flex_jump, min(dj, fj))
            excess = max(excess, dj - 1.05 * fj)
            mujoco.mju_negQuat(qn, q0); mujoco.mju_mulQuat(q, qn, q1); mujoco.mju_quat2Vel(v, q, 1.0)
            ang = max(ang, float(np.linalg.norm(v)))
            if dj > jump:
                jump, who = dj, name
            if pre['port'] is not None and dj > 1e-9:
                reach = max(reach, float(np.linalg.norm(p0 - pre['port'])))
        dm = mass - pre['mass']
        from .spec import latch_spec
        sp = latch_spec(1 if self.c.v1 else 0)
        # A seated face that closed a loop is a weld equality; when the rest of the loop goes (a hand-over: the holder
        # lets go) it becomes the rigid mate of the tree.  That is the same step as the merge a latch makes at seat, and
        # it has the same bound: the play of a seated face (catalogue seat band) plus the seat angle over the reach.
        # Anything beyond it means the face was strained past its seat when it was made rigid, and is flagged.
        rigid = sorted(k for k in pre['loops'] if k in self.c.mates)
        if rigid and not ma:
            for name, (p1, q1) in poses.items():
                if name in pre['poses'] and float(np.linalg.norm(p1 - pre['poses'][name][0])) > 1e-9:
                    reach = max([reach] + [float(np.linalg.norm(pre['poses'][name][0] - pre['loops'][k])) for k in rigid])
        tol = (float(sp.seat_lat) + reach * float(sp.seat_ang) + 1e-5) if (ma or rigid) else 1e-6
        kind += ['flex_release'] * bool(gone and jump > 1e-6)
        flags = []
        if abs(dm) > 1e-9:
            flags.append(f'edit.mass {dm:+.4f} kg ({", ".join(kind) or "recompile"}: {", ".join(ua + ur)})')
        # D0071: the deflection a face can hold is its rated moment over the face stiffness; a face found beyond it when
        # the loop opens was a broken face.  The elastic energy the flexures held, 1/2 k angle^2 each, leaves the model
        # with the joints: the ledger books it by name (`e_flex`) and an Audit puts it back into its residual.
        e_flex = float(sum(0.5 * f[2] * f[0] ** 2 for f in gone.values()))
        over = sorted((str(f[4] or n), f[0], f[3] / f[2]) for n, f in gone.items() if f[2] > 0 and f[0] > f[3] / f[2] * (1.0 + 1e-6))
        if gone and not pre['setup']:
            self.ledger.e_flex += e_flex
            self.ledger.flex_releases += len(gone)
        for name, a, lim in over:
            flags.append(f'edit.flex {name} deflected {a:.5f} rad, beyond rated moment / face stiffness = {lim:.5f} rad (a broken face)')
        if excess > tol:
            flags.append(f'edit.pose {1e3 * jump:.3f} mm at {who} ({", ".join(kind) or "recompile"}; a seated latch leaves at most {1e3 * tol:.3f} mm)')
        entry = dict(t=pre['t'], step=self.ledger.n, kind=kind or ['recompile'], units=sorted({u for k in ma + mr for u in (k[0][0], k[1][0])} | set(ua + ur)),
                     mates_added=ma, mates_removed=mr, loops_made_rigid=rigid, tolerance=tol,
                     flex_released=len(gone), flex_angle=max([f[0] for f in gone.values()] or [0.0]), flex_jump=flex_jump, flex_energy=e_flex,
                     flex_over=over, units_added=ua, units_removed=ur, pose_jump=jump, angle_jump=ang, jump_body=who,
                     mass_delta=dm, setup=pre['setup'], refused=False, flagged=bool(flags) and not pre['setup'])
        self.ledger.edits.append(entry)
        if flags and not pre['setup']:
            self.ledger.n_edit += 1
            if len(self.ledger.breaks) < 16:
                self.ledger.breaks.append(dict(t=pre['t'], fields=flags))
            self.log('edit_jump' if excess > tol else ('edit_flex' if over else 'edit_mass'), tuple(entry['units']), pose_jump=jump, mass_delta=dm, edit=entry['kind'])
        elif pre['setup'] and (ma or ua or ur or jump > 1e-6):
            self.log('edit_setup', tuple(entry['units']), pose_jump=jump, mass_delta=dm, edit=entry['kind'])
        return entry

    # ------------------------------------------------------------------ friction rows of bodies that turn (T13b)
    def _convective(self, skip=None):
        """Complete the reference acceleration of every contact friction row with the velocity-product term.

        A friction row constrains the relative velocity u = t . (v_2(p) - v_1(p)) of the two bodies at the contact
        point.  Its rate is J qacc + Jdot v; the engine sets J qacc = -b u and leaves Jdot v out.  Jdot v is the
        acceleration the two material points have from the motion they already have: on a body that turns at w, a
        point at radius R has w^2 R towards the axis.  Left out, a box on a turning deck gets its centripetal
        acceleration only from a standing slip u = w^2 R / b and walks outward at w^2 R (1 / b - dt / 2), whatever its
        friction and its weight: 1 / b = 3.8 ms at the 8 ms contact constant, so 6.8 mm/s on a deck at 0.4 m turning
        at 2.1 rad/s (SIM-D cargo_ride: off the deck in 21-26 s at a quarter of the friction limit).  A friction row
        has no position term, so nothing ever brings the box back.  SIM-C found and removed this for gripper pads
        (forge.sim.grasp, 'carry'); this is the same completion, the same formula, for every other contact:

            aref <- aref - kappa t . (Jdot_2 - Jdot_1)(p) v,     kappa = 1 - b dt / 2  (zero mean slip over the step)

        SimOptions.friction_ref (D0079 / D0081): for a contact of a listed class the friction rows' reference is first
        put on that class's time constant, aref = -b' u with b' = 2 / (dmax tc') instead of the contact reference's b
        (a friction row has no position term, so its whole reference is -b u: scaling it by b' / b is exactly what an
        explicit pair with `solreffriction` would give, without the pairs and for robot-on-robot contacts too).

        Nothing is tuned (b is read from the row, dt from the model) and no force is added: the solver then finds the
        friction force that keeps the box on the deck, inside the same cone, so the limit mu N is what it was.  The
        normal row is left alone (its position term bounds the same error at a tc^2, micrometres).  Called between
        mj_step1 and mj_step2, after the ledger has checked what the hooks did in that slot.

        Which point: the row follows the contact point p, so its rate is that of the two material points now at p plus
        w_2 x (pdot - v_2(p)) - w_1 x (pdot - v_1(p)), pdot the velocity of the contact point itself.  Where p is a
        material point of both bodies (a box on a deck, any corner on a face that does not slide) the second part is
        zero.  It is not for a round geom that spins: the contact point of a wheel stays under the axle, it is not
        carried round by the spin.  For a sphere, and for a cylinder or capsule about its own axis, p is therefore
        carried by the frame C that moves with the geom but does not share that spin: pdot - v_B(p) = -w_spin x (p -
        centre), and the row gets (w_2 - w_1) x (pdot - v_B(p)) on top (for a wheel rolling on a circle this is the
        w x v_centre that makes the lateral reference zero; with the material point alone a rolling wheel in a turn
        is asked for a sideways acceleration v Omega that no real wheel has).  Two round geoms on each other: the mean
        of the two carriers (an approximation; rare in this catalogue).  `skip`: the gripper pad
        rows, which are PadStiction's to complete (or to leave bare, for its A/B switch).  The term of a point p of body B is a_o + alpha x r + w x (w x r) with a_o, alpha the
        velocity-product acceleration of the body frame (one mj_jacDot per body in contact, not per contact)."""
        m, d = self.c.model, self.d
        nc = d.ncon
        con = d.contact
        adr = con.efc_address[:nc]
        sel = (adr >= 0) & (con.dim[:nc] >= 3)
        if skip is not None and skip.any():
            sel &= ~skip[np.clip(adr + 1, 0, max(len(skip) - 1, 0))]
        idx = np.flatnonzero(sel)
        if not len(idx):
            return
        b1, b2 = m.geom_bodyid[con.geom1[idx]], m.geom_bodyid[con.geom2[idx]]
        if self._jdp is None or self._jdp.shape[1] != m.nv:
            self._jdp, self._jdr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        v = d.qvel
        bias = {0: None}
        for b in set(b1.tolist()) | set(b2.tolist()):
            if b in bias:
                continue
            w = d.cvel[b, :3]
            if m.body_weldid[b] == 0:
                bias[b] = None                     # part of the world
                continue
            mujoco.mj_jacDot(m, d, self._jdp, self._jdr, d.xpos[b], int(b))
            bias[b] = (self._jdp @ v, self._jdr @ v, w.copy(), d.xpos[b].copy())
        P = con.pos[idx]
        a = np.zeros((len(idx), 3))
        for sign, bb in ((1.0, b2), (-1.0, b1)):
            for b in set(bb.tolist()):
                if bias[b] is None:
                    continue
                ao, al, w, o = bias[b]
                k = bb == b
                r = P[k] - o
                a[k] += sign * (ao + np.cross(al, r) + np.cross(w, np.cross(w, r)))
        if CONVECTIVE_ROLL:
            # a round geom's contact point is not carried by its spin (see the docstring): (w_2 - w_1) x (v_C - v_B)(p)
            W1, W2 = d.cvel[b1, :3], d.cvel[b2, :3]
            D, nr = np.zeros((len(idx), 3)), np.zeros(len(idx))
            for gg, Wb in ((con.geom1[idx], W1), (con.geom2[idx], W2)):
                ty = m.geom_type[gg]
                rnd = np.isin(ty, _ROUND)
                if not rnd.any():
                    continue
                ax = d.geom_xmat[gg[rnd]].reshape(-1, 3, 3)[:, :, 2]
                ws = np.where((ty[rnd] == mujoco.mjtGeom.mjGEOM_SPHERE)[:, None], Wb[rnd],
                              np.einsum('ni,ni->n', Wb[rnd], ax)[:, None] * ax)
                D[rnd] -= np.cross(ws, P[rnd] - d.geom_xpos[gg[rnd]])
                nr[rnd] += 1.0
            k = nr > 0
            if k.any():
                a[k] += np.cross(W2[k] - W1[k], D[k] / nr[k][:, None])
        F = con.frame[idx].reshape(-1, 3, 3)
        c = np.einsum('nij,nj->ni', F[:, 1:3], a)                     # the two tangents of each contact
        rows = adr[idx][:, None] + np.array([1, 2])[None, :]
        B = d.efc_KBIP[rows, 1]
        opts = self.c.scene.opts
        skip_term = getattr(opts, 'term_skip', ())
        if (opts.friction_ref or skip_term) and self._fr_m is not m:
            self._fr_m, self._fr_cls = m, contact_classes(self.c)
        if skip_term:                              # classes whose rows keep the engine's reference rate (SimOptions.term_skip)
            pc = pair_class(self._fr_cls, con.geom1[idx], con.geom2[idx])
            c[np.isin(pc, [FRICTION_CLASSES.index(k) for k in skip_term])] = 0.0
        if opts.friction_ref:
            tc = friction_tc(self.c, con.geom1[idx], con.geom2[idx], self._fr_cls)
            k = np.isfinite(tc)
            if k.any():
                Bn = 2.0 / (con.solimp[idx[k], 1] * np.maximum(tc[k], 2.0 * m.opt.timestep))
                scale = Bn[:, None] / B[k]
                d.efc_aref[rows[k]] *= scale
                B = B.copy()
                B[k] = Bn[:, None]
                self.fr_rows += int(2 * k.sum())
        if not CONVECTIVE:
            return                                 # the class friction reference alone (A/B switch of the term)
        c *= np.clip(1.0 - 0.5 * m.opt.timestep * B, 0.0, 1.0)
        big = np.abs(c) > CONVECTIVE_EPS
        if big.any():
            d.efc_aref[rows[big]] -= c[big]
            self.conv_rows += int(big.sum())
            self.conv_peak = max(self.conv_peak, float(np.abs(c[big]).max()))

    # ------------------------------------------------------------------ pairs that overlap when their mate goes (T11)
    def _unit_gap(self, a, b, d=None):
        """Smallest distance between the collision geometry of two units [m] (negative: overlap), at most GHOST_CLEAR."""
        m = self.c.model
        d = self.d if d is None else d
        if self._ug_m is not m:
            self._ug_m, self._ug = m, {}
        gs = []
        for u in (a, b):
            if u not in self._ug:
                self._ug[u] = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                               and m.body(m.geom_bodyid[g]).name.rsplit('/p', 1)[0] == u]
            gs.append(self._ug[u])
        ft = np.zeros(6)
        return min((mujoco.mj_geomDistance(m, d, x, y, GHOST_CLEAR, ft) for x in gs[0] for y in gs[1]), default=GHOST_CLEAR)

    def _ghost_set(self, pairs, why):
        """Recompile with the ghost set changed (state kept); journal entry and event."""
        old = self.mon
        self.c, self.d = retopo(self.c, self.d, lambda m: None, consistent=True, ghost=frozenset(self._ghost))
        self._bind(old)
        self.ledger.edits.append(dict(t=float(self.d.time), step=self.ledger.n, kind=[why], units=sorted({u for p in pairs for u in p}),
                                      pairs=[(a, b, float(dep)) for (a, b), dep in pairs.items()], mates_added=[], mates_removed=[],
                                      units_added=[], units_removed=[], pose_jump=0.0, angle_jump=0.0, jump_body=None, mass_delta=0.0,
                                      setup=False, refused=False, flagged=False))
        self.ledger.ghosts += len(pairs) if why == 'ghost' else 0
        for (a, b), dep in pairs.items():
            self.log(why, (a, b), depth=float(dep))

    def _ghost_after(self, removed):
        """After mates have gone: a pair of units that still overlaps deeper than GHOST_DEPTH keeps its collision
        exclusion (Scene.ghost) until `_ghost_step` sees it clear."""
        if not GHOST_DEPTH or not removed:
            return
        units = self.c.scene.morph.units
        ds = None
        new = {}
        for k in removed:
            a, b = k[0][0], k[1][0]
            if a not in units or b not in units or tuple(sorted((a, b))) in self._ghost:
                continue
            if any({mt.a, mt.b} == {a, b} for mt in self.c.scene.morph.mates):
                continue                              # still mated through another pair of ports
            if ds is None:
                ds = self._poses()[1]
                mujoco.mj_forward(self.c.model, ds)
            gap = self._unit_gap(a, b, ds)
            if gap < -GHOST_DEPTH:
                new[tuple(sorted((a, b)))] = -gap
        if new:
            self._ghost.update(new)
            self._ghost_set(new, 'ghost')

    def _ghost_step(self):
        """Every GHOST_EVERY steps: a ghost pair whose geometry has separated collides again from here on."""
        clear = {p: 0.0 for p in self._ghost
                 if any(u not in self.c.scene.morph.units for u in p) or self._unit_gap(*p) > 0.0}
        if clear:
            for p in clear:
                self._ghost.pop(p)
            self._ghost_set(clear, 'ghost_clear')

    def edit(self, fn, off=None, setup=False):
        """Change the morphology (fn(morph)) and/or the torque-off set, recompile, keep the state (the live state:
        retopo(consistent=True), so a recompile neither sets free bodies back a step nor moves the energy books).

        Every edit leaves a named entry in `ledger.edits` (kind: mate / unmate / add / remove / recompile, the units,
        the largest pose jump, the mass change; SIM-D ticket T9).  A mate between two units of the scene is refused
        (EditRefused, event 'edit_refused') unless their ports are inside the latch capture zone: a mate is what a
        latch leaves, not a way to move a part.  setup=True lifts that for building a scene and is itself refused
        once t > 0.  Outside a setup edit, a change of total mass or a jump beyond the seat tolerance makes the
        ledger, and with it any Audit, unclean."""
        pre = self._edit_pre(fn, setup)
        old = self.mon
        before = set(self.c.mates) | set(self.c.loops)
        self.c, self.d = retopo(self.c, self.d, fn, off=off, consistent=True)
        for k in (set(self.c.mates) | set(self.c.loops)) - before:
            self._born[k] = float(self.d.time)
            if k in self.c.loops:
                # A mate that closes a loop: its weld finishes the seat the latch left inside its band, and that work
                # is the latch's (Ledger docstring).  Here and not in `latch`, so that a caller with its own draw-in
                # loop (forge.sim.assembly.Sim.latch) gets the same books.
                from .spec import latch_spec
                sp = latch_spec(1 if self.c.v1 else 0)
                tq = getattr(sp, 'draw_torque', None)
                tq = float(tq) if tq is not None else float(sp.draw_force) * float(getattr(sp, 'hook_arm', 0.0))
                self.ledger.close(float(sp.draw_force) * float(sp.seat_lat) + tq * float(sp.seat_ang))
                self._weld_pay = (k[0][0], k[1][0])
        self._bind(old)
        self._ghost_after(self._edit_post(pre)['mates_removed'])

    # ------------------------------------------------------------------ sanctioned model writes
    def _aid(self, uid, k):
        aid = self.c.acts[(uid, k)][0]
        assert aid is not None, f'drive {k} of {uid} is torque-off: it has no actuator'
        return aid

    def _ov(self, field, index, value, by):
        ch = self.overrides.set(field, index, value, by) if value is not None else self.overrides.reset(field, index, by)
        if ch:
            self.log('override', (field, int(index)), by=by,
                     value=None if value is None else np.asarray(value, float).tolist())
        return ch

    def set_authority(self, uid, k=0, lo=None, hi=None, by=''):
        """Force / torque range of drive k of `uid` (the actuator's force range); lo = hi = None restores the native
        range.  The engine clips the drive's own force (torque-speed line, saturation) into this range, and a range
        is clipped into the native one where the drive has one: an override takes authority away, it cannot add any."""
        aid = self._aid(uid, k)
        if lo is None and hi is None:
            return self._ov('actuator_forcerange', aid, None, by) | self._ov('actuator_forcelimited', aid, None, by)
        if self.overrides.native_array('actuator_forcelimited')[aid]:
            nlo, nhi = self.overrides.native_array('actuator_forcerange')[aid]
            lo, hi = max(lo, nlo), min(hi, nhi)
        return self._ov('actuator_forcerange', aid, (lo, hi), by) | self._ov('actuator_forcelimited', aid, 1, by)

    def set_ctrlrange(self, uid, k=0, lo=None, hi=None, by=''):
        aid = self._aid(uid, k)
        if lo is None and hi is None:
            return self._ov('actuator_ctrlrange', aid, None, by) | self._ov('actuator_ctrllimited', aid, None, by)
        return self._ov('actuator_ctrlrange', aid, (lo, hi), by) | self._ov('actuator_ctrllimited', aid, 1, by)

    def set_gain(self, uid, k=0, gainprm=None, biasprm=None, by=''):
        """Leading entries of the actuator's gainprm / biasprm (the rest keeps its value); both None restores."""
        aid, ch = self._aid(uid, k), False
        for field, val in (('actuator_gainprm', gainprm), ('actuator_biasprm', biasprm)):
            if gainprm is None and biasprm is None:
                ch |= self._ov(field, aid, None, by)
            elif val is not None:
                row = np.array(getattr(self.c.model, field)[aid], copy=True)
                row[:len(np.atleast_1d(val))] = val
                ch |= self._ov(field, aid, row, by)
        return ch

    def set_contact(self, geoms, on, by=''):
        """Contact enable of geoms (ids or names): off = contype and conaffinity 0, on = the compiled values."""
        ch = False
        for g in geoms:
            g = self.c.model.geom(g).id if isinstance(g, str) else int(g)
            for field in ('geom_contype', 'geom_conaffinity'):
                ch |= self._ov(field, g, None if on else 0, by)
        return ch

    def restore_overrides(self, by=None):
        n = self.overrides.restore(by)
        if n:
            self.log('override_restore', by, entries=n)
        return n

    # ------------------------------------------------------------------ power
    def cut(self, uid, reason):
        """Force unit `uid` torque-off because a rule says so. Latched: power(uid, True) is refused until the cause
        is gone (and never for a failed mechanism)."""
        if uid in self.cuts:
            return
        self.cuts[uid] = reason
        self.log('cut', uid, reason=reason)
        if uid not in self.c.scene.off:
            self.edit(lambda m: None, off=set(self.c.scene.off) | {uid})

    def can_restore(self, uid):
        r = self.cuts.get(uid)
        if r is None:
            return True
        if r in PERMANENT or uid in self.failed:
            return False
        if r == 'thermal':
            return all(T < THERMAL_RESET for (u, _), T in self.c.heat(self.d).items() if u == uid)
        return True      # overload, payload, line_blocked: the rule trips again at once if the cause is still there

    def power(self, uid, on):
        """Operator command: torque-off or back on. Returns False (and does nothing) when a latched cut forbids it."""
        if on:
            if not self.can_restore(uid):
                self.log('restore_refused', uid, reason=self.cuts[uid])
                return False
            self.cuts.pop(uid, None)
            self._f = {k: v for k, v in self._f.items() if k[1] != uid and (not isinstance(k[1], tuple) or k[1][0] != uid)}
        off = set(self.c.scene.off)
        (off.discard if on else off.add)(uid)
        if off != set(self.c.scene.off):
            self.edit(lambda m: None, off=off)
        return True

    def ctrl(self, uid, value, k=0):
        self.c.ctrl(self.d, uid, value, k)

    # ------------------------------------------------------------------ operations
    def _ask(self, what, *args):
        """Name of the first hook that vetoes an operation (hook.can_latch / hook.can_release returning False).  Its
        reason is left in `self.veto_why`: the hook's `why` text (SenseModel), or built from `why_dead(uid)` of the
        units named (PowerModel), else ''."""
        self.veto_why = ''
        for h in self.hooks:
            f = getattr(h, what, None)
            if f is not None and f(*args) is False:
                w, wd = getattr(h, 'why', ''), getattr(h, 'why_dead', None)
                if not isinstance(w, str) or (not w and wd is not None):
                    try:
                        us = [u for u in args if isinstance(u, str) and u in self.c.scene.morph.units]
                        w = 'no powered active face: ' + ', '.join(f'{u} ({wd(u) or "bus alive, face passive"})' for u in us)
                    except Exception:                    # noqa: BLE001
                        w = ''
                self.veto_why = str(w or '')
                return type(h).__name__
        return None

    def _bill(self, uids, joules):
        """Charge a one-off energy to the first of `uids` whose hook accepts it (hook.charge(uid, joules)).  Returns
        the joules a hook took (0.0: no hook has a store for these units, nothing was billed)."""
        billed = 0.0
        for h in self.hooks:
            f = getattr(h, 'charge', None)
            if f is not None and next((u for u in uids if f(u, joules)), None) is not None:
                billed = float(joules)          # one energy, however many hooks keep books of it
        return billed

    def _dock(self):
        if not self.c.v1:
            return 0.0, 0.0
        from forge.spec.catalog_v1 import CATALOG
        return float(CATALOG.dock.e_actuation), float(CATALOG.dock.t_release)

    def latch_spec(self, a, b):
        """The latch spec of the catalogue for a mate between units a and b (the rule Latch itself applies when it
        is given none): the F-100 dock entry of catalogue v1 when either unit is a v1 module, else the v0 LatchSpec."""
        from .ops import catalogue_latch_spec
        return catalogue_latch_spec(self.c, a, b)

    def latch(self, a, pa, b, pb, roll=0, spec=None, control=None, off=None, diagnostic=False):
        """Latch attempt through this loop (limits stay enforced during the draw-in). Returns the info dict of
        ops.latch.  Every hook with `can_latch(a, pa, b, pb)` is asked first (state 'refused' if one says no); on
        success the actuation energy (catalogue: 1 J) plus the draw-in work is billed through `hook.charge`.

        This is the one draw-in path (SIME s5.2): forge.sim.assembly.Sim.latch calls it and adds only its own log.
        roll=None takes the best roll of the two ports as they stand.  `off` is the torque-off set of the seat edit:
        a set, or f(morph after the mate) -> set (the assembly bus rule), or None to keep the scene's.

        T18: the latch spec (capture zone, draw force, work budget, seat band) is the catalogue's for the two mated
        units (`latch_spec`); it is not a caller's to choose.  A `spec` that differs from it is refused (state
        'refused', by 'latch_spec', a refused entry in the edit journal).  With diagnostic=True (validation and
        ablation code only) it is used, and the attempt is a break of the books: a flagged journal entry of kind
        'latch_spec_override' naming every field that differs, so the ledger, and with it any Audit, is unclean."""
        if roll is None:
            from .topology import best_roll
            roll = best_roll(self.c, self.d, a, pa, b, pb)
        cat = self.latch_spec(a, b)
        if spec is not None and spec != cat:
            from .ops import latch_spec_diff
            diff = latch_spec_diff(cat, spec)
            entry = dict(t=float(self.d.time), step=self.ledger.n, kind=['latch_spec_override'], units=sorted((a, b)),
                         mates_added=[], mates_removed=[], setup=False, refused=not diagnostic, flagged=bool(diagnostic),
                         spec_diff={k: [repr(v[0]), repr(v[1])] for k, v in diff.items()})
            self.ledger.edits.append(entry)
            if not diagnostic:
                self.veto_why = 'a latch spec other than the catalogue\'s for these ports (fields: ' + ', '.join(sorted(diff)) + ')'
                self.log('latch_refused', ((a, pa), (b, pb)), by='latch_spec', why=self.veto_why)
                return dict(state='refused', work=0.0, by='latch_spec', why=self.veto_why, billed=0.0)
            self.ledger.n_edit += 1
            if len(self.ledger.breaks) < 16:
                self.ledger.breaks.append(dict(t=float(self.d.time), fields=['latch.spec override (diagnostic): ' + ', '.join(
                    f'{k} {v[0]!r} -> {v[1]!r}' for k, v in sorted(diff.items()))]))
            self.log('latch_spec_override', ((a, pa), (b, pb)), fields=sorted(diff))
        else:
            spec = None if spec is None else cat
        veto = self._ask('can_latch', a, pa, b, pb)
        if veto:
            self.log('latch_refused', ((a, pa), (b, pb)), by=veto, why=self.veto_why)
            return dict(state='refused', work=0.0, by=veto, why=self.veto_why, billed=0.0)
        Lt = Latch(self.c, a, pa, b, pb, roll, spec)
        if not Lt.in_zone(self.d):
            return dict(state='out', work=0.0, billed=0.0)
        t0, c0 = self.d.time, self.c
        while True:
            if control:
                control(self)
            st = Lt.step(self.d)
            if st in ('seated', 'failed', 'out'):
                break
            m0 = self.c.model
            live = {m0.body(int(i)).name: Lt._x[i].copy() for i in np.flatnonzero(np.abs(Lt._x).max(1) > 0)}
            self.step()
            if self.c is not c0:               # something broke or tripped under the latch: the attempt is over
                # topology.transfer carried the latch's draw-in wrench onto the new data, where no latch would ever
                # take it out again: remove it by body name (AS2 #4)
                for name, w in live.items():
                    bid = mujoco.mj_name2id(self.c.model, mujoco.mjtObj.mjOBJ_BODY, name)
                    if bid >= 0:
                        self.d.xfrc_applied[bid] -= w
                st = 'failed'
                break
        billed = self._bill((a, b), self._dock()[0] + Lt.work)      # the actuator ran whether or not the face seated
        if st == 'seated':
            fn = lambda m: m.attach(a, pa, b, pb, roll)            # noqa: E731
            if callable(off):
                mo = self.c.scene.morph.copy(); fn(mo)
                off = off(mo)
            self.edit(fn, off=off)                                 # a loop-closing mate gets its seat allowance there
        return dict(state=st, work=Lt.work, work_net=Lt.work_net, t=self.d.time - t0, peak_f=Lt.peak_f, billed=billed, roll=int(roll))

    def release(self, a, b, force=False, control=None):
        """Load-limited release (ops.release) through this loop.  Hooks with `can_release(a, b)` are asked first.  A v1
        face takes the catalogue release time (2 s) to open: the loop keeps stepping, the load is judged again at the
        end, and the actuation energy (1 J) is billed.  Returns True when the mate is gone."""
        from . import ops
        veto = self._ask('can_release', a, b)
        if veto:
            self.log('release_refused', (a, b), by=veto, why=self.veto_why)
            return False
        if not force and not ops.release_allowed(self.c, self.d, a, b):
            return False
        e, t_rel = self._dock()
        c0 = self.c
        if t_rel > 0 and not force:
            self.run(t_rel, control)
            if self.c is not c0:
                has = any({mt.a, mt.b} == {a, b} for mt in self.c.scene.morph.mates)
                if not has:
                    return True                # it broke while opening
        self._bill((a, b), e)
        pre = self._edit_pre(None, False, kind='release')
        c2, d2, ok = ops.release(self.c, self.d, a, b, force=force, consistent=True)
        if ok:
            old = self.mon
            self.c, self.d = c2, d2
            self._bind(old)
            self._ghost_after(self._edit_post(pre)['mates_removed'])
        return ok

    # ------------------------------------------------------------------ the loop
    def run(self, T, control=None):
        """Step for T seconds; `control(ep)` is called before every step. Returns the events of this call."""
        n0, t1 = len(self.events), self.d.time + T
        while self.d.time < t1 - 1e-12:
            if control:
                control(self)
            self.step()
        return self.events[n0:]

    def step(self, n=1):
        n0 = len(self.events)
        for _ in range(n):
            if self.enforce:
                self._clamp()
            for h in self.hooks:
                if hasattr(h, 'pre'):
                    h.pre(self)
            self.ledger.check()      # nothing but the engine moved the state since the last step ...
            self.ledger.forces()     # ... and these are the applied forces it is about to integrate
            u = self._vel_pre() if self.enforce and VEL_TI and len(self._vel_a) else None
            mid = [h for h in self.hooks if getattr(h, 'mid_active', False)]
            conv = (CONVECTIVE or bool(self.c.scene.opts.friction_ref)) and bool(self.contact_hooks) and self.d.ncon > 0 and self.c.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
            sat = self.c.scene.opts.friction_sat and self.d.ncon > 0 and self.c.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
            if mid or conv or sat:
                # split step (MuJoCo's own mj_step1 / mj_step2, the same computation as mj_step for this integrator):
                # between position / velocity and the solve a hook may complete the engine's constraint reference
                # (PadStiction: the velocity-product term of the pad friction rows, forge.sim.grasp).  Scenes without
                # such a hook take the plain mj_step.  The ledger looks at the state and at the applied forces again
                # after the slot (mj_step1 leaves qpos / qvel / act / time alone), so neither can be changed between
                # the halves unseen.  The constraint rows and the other inputs of the second half are copied before
                # the slot and compared after it (Ledger.mid_check): only efc_aref may change, and only on the two
                # friction rows of a gripper pad contact (D0064 condition 1).
                mujoco.mj_step1(self.c.model, self.d)
                snap = self.ledger.mid_snap()
                for h in mid:
                    h.mid(self)
                self.ledger.mid_check(snap)
                self.ledger.check()
                self.ledger.forces(again=True)
                if conv:
                    # after the check: what the loop itself writes below is not something a hook could hide behind
                    self._convective(self.ledger.pad_rows())     # pad rows are PadStiction's (its `convective` switch)
                if sat:
                    self.fsat.mid(self.c.model, self.d, self.ledger.pad_rows())
                mujoco.mj_step2(self.c.model, self.d)
                if sat:
                    self.fsat.post(self.c.model, self.d)
            else:
                mujoco.mj_step(self.c.model, self.d)
            if u is not None and len(u) == len(self._vel_a):
                self.d.ctrl[self._vel_a] = u
            self.ledger.snap()
            if self._ghost and self.ledger.n % GHOST_EVERY == 0:
                self._ghost_step()
            if self.c.loops and self.ledger.weld() > 0.0:
                due = self.ledger.weld_booked() - self._weld_billed      # inside the seat allowance only: a loaded loop
                if due > 1e-4:                                           # that vibrates is not the latch running
                    self._bill(self._weld_pay, due)                      # the closing hooks ran on the pack
                    self._weld_billed += due
            if self.enforce:
                self._rules()
            for h in self.hooks:
                if hasattr(h, 'post'):
                    h.post(self)
                elif callable(h):
                    h(self)
        return self.events[n0:]

    def _vel_pre(self):
        """Integral action of the velocity drives (module docstring).  Returns the commands to put back."""
        d, a = self.d, self._vel_a
        u = d.ctrl[a].copy()
        z = self._vel_z
        dz = (u - self._vel_gear * d.qvel[self._vel_dof]) * (self.c.model.opt.timestep / VEL_TI)
        if LATCH_YIELD and live_latches(d):
            # While a latch is drawing, the velocity drives hold their integrators: a dock controller does not wind up
            # against the hooks, so the 35 N draw-in can still move a parked base (or the base under the arm that
            # holds the part) the last fraction of a millimetre.  The proportional loop yields as before and the
            # integrator keeps what it held (the slope).  Without this a parked rover resisted its own latch:
            # rail_park and a gripper attach onto a rail plate stalled 0.07 mm outside the seat band.  All drives of
            # the scene, not only those of the two mated bodies: the part may be held by a third body's gripper.
            dz = 0.0
        z += dz
        np.clip(z, -self._vel_max, self._vel_max, out=z)
        d.ctrl[a] = u + z
        return u

    # ------------------------------------------------------------------ rules
    def _lp(self, key, x):
        a = self.c.model.opt.timestep / (self.tau + self.c.model.opt.timestep)
        v = self._f.get(key, 0.0)
        v += a * (x - v)
        self._f[key] = v
        return v

    def _clamp(self):
        d = self.d
        for u, (_, _, aids, lim) in self._grip.items():
            lo, hi = lim.get('grip_min', 0.0), lim.get('grip_max', np.inf)
            for a in aids:
                f = d.ctrl[a]
                if f != 0.0:         # sign: + closes on drive 0; the mirrored finger carries the same command
                    d.ctrl[a] = np.sign(f) * min(max(abs(f), lo), hi)

    def _detach_part(self, uid, part):
        """Every face on `part` of unit `uid` lets go (the mechanism behind it failed)."""
        sp = self.c.spec(uid)
        others = set()
        for mt in self.c.scene.morph.mates:
            for (u, p, o) in ((mt.a, mt.pa, mt.b), (mt.b, mt.pb, mt.a)):
                if u == uid and sp.port(p).part == part:
                    others.add(o)
        if others:
            self.edit(lambda m: [m.detach(uid, o) for o in others])
        return sorted(others)

    def _rules(self):
        c, d = self.c, self.d
        # 1. faces, tree and loop
        broke = self.mon.step(d)
        undef = False
        if broke and float(self.mon.u.max()) > UNDEFINED_U:
            # a blocked contact on a rigidly world-fixed tree (forge.sim.limits.blocked_contacts): the wrench is not
            # a load, so nothing breaks on it and the other sensor-based rules (joint reactions, hub moment) are
            # skipped for this step; it is said once per model, and the scene should mount the tree
            und = [k for k, u in zip(self.mon.keys, self.mon.u) if not u < UNDEFINED_U]
            undef = True
            for i, u in enumerate(self.mon.u):       # the filter never keeps an undefined reading: when the blocked
                if not u < UNDEFINED_U:              # contact ends (or the tree is released) it starts from zero
                    self.mon.filt[i] = 0.0
            if not self._undef:
                self._undef = True
                self.log('undefined_load', tuple(und), blocked=L.blocked_contacts(c, d)[:4])
            broke = [k for k in broke if k not in und]
        if broke:
            u = dict(zip(self.mon.keys, self.mon.u))
            for key in broke:
                self.log('break', key, u=float(u[key]), loop=key in c.loops)
            pairs = {(k[0][0], k[1][0]) for k in broke}
            self.edit(lambda m: [m.detach(a, b) for a, b in pairs])
            return
        # 2. winding temperature
        for (uid, k), T in c.heat(d).items():
            if T >= THERMAL_TRIP and uid not in c.scene.off:
                self.log('thermal_trip', (uid, k), rise=float(T))
                self.cut(uid, 'thermal')
                return
        # 3. L-lin and pivot: joint reactions
        if (self._lin or self._pin) and not undef:
            R = L.joint_loads(c, d)
            for key in self._lin:
                lim, r = self._lim[key[0]], R[key]
                if key[0] in self.failed:
                    continue
                if self._lp(('side', key), r['side']) > lim['rod_side_moment']:
                    self.failed.add(key[0])
                    self.log('rod_side', key, moment=float(self._f[('side', key)]))
                    self.cuts.pop(key[0], None); self.cut(key[0], 'rod_side')
                    self._detach_part(key[0], 1 + key[1])
                    return
                if key[0] not in c.scene.off and abs(self._lp(('axial', key), r['axial'])) > lim['static_hold']:
                    self.log('lin_overload', key, axial=float(self._f[('axial', key)]))
                    self.cut(key[0], 'overload')
                    return
            for key in self._pin:
                if key[0] in self.failed:
                    continue
                if self._lp(('pin', key), R[key]['radial']) > self._lim[key[0]]['pin_shear']:
                    self.failed.add(key[0])
                    self.log('pin_shear', key, shear=float(self._f[('pin', key)]))
                    self._detach_part(key[0], 1 + key[1])
                    return
        # 4. hub body moment
        if self._hub and not undef:
            H = L.hub_faces(c, d)
            for uid in self._hub:
                if uid in H and self._lp(('hub', uid), H[uid][0]) > self._lim[uid]['body_moment']:
                    key = H[uid][1]
                    self.log('hub_moment', uid, moment=float(self._f[('hub', uid)]), face=key)
                    self._f.pop(('hub', uid), None)
                    self.edit(lambda m: m.detach(key[0][0], key[1][0]))
                    return
        # 5. gripper payload
        for u, (fingers, own, aids, lim) in self._grip.items():
            if u in c.scene.off:
                continue
            ps = self.pad_stiction
            w = self._lp(('payload', u), L.pad_load(c, d, fingers, own, hold=getattr(ps, '_Fh', None) if ps is not None else None))
            if w > lim['payload'] * G:
                self.log('payload', u, carried_N=float(w))
                self.cut(u, 'payload')
                return
        # 6. winch line of sight
        for (u, k, ex, bob, wb, bb) in self._winch:
            if u in c.scene.off:
                continue
            hit = L.line_blocked(c, d, ex, bob, wb, bb)
            if hit is not None:
                self.log('line_blocked', (u, k), by=hit)
                self.cut(u, 'line_blocked')
                return

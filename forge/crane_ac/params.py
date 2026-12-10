"""Every physical parameter crane_ac introduces, in one place, each with its source or ASSUMED.

Tags: (S) sourced (datasheet / paper / vendor page), (C) taken from forge/spec/catalog_v1.py (itself tagged there),
(D) derived here by calculation from other rows, (A) ASSUMED design value (range given; sweep before relying on it).
The lead copies these rows into docs/SOURCES.md.  Nothing in crane_ac hard-codes a number that is not here, except
mathematical constants and solver bookkeeping (iteration counts, padding sizes).
"""
from __future__ import annotations

import math

from forge.spec import catalog_v1 as cat

G = 9.81                                  # m/s^2 standard gravity
RPM = 2 * math.pi / 60

# ---------------------------------------------------------------------------------------------- integrator / contact
DT = 0.002                                # s, step of both engines in the validation (C: sim_spec T1 batch tier 2 ms)
CONTACT_K = 2.0e4                         # N/m per contact point, CRANE penalty normal stiffness (A, 1e4..1e5;
                                          #   2e4 gives the 0.4 mm static sink that MuJoCo's default soft contact
                                          #   (solref 0.02, solimp 0.9/0.95) shows at the 7.5 N M-base wheel load, so
                                          #   both engines roll on the same effective radius; polyurethane roller
                                          #   compliance is of the same order.  Swept in validate/sensitivity.py)
CONTACT_C = 250.0                         # N s/m per contact point, penalty normal damping (A, about critical for the
                                          #   0.77 kg wheel share at CONTACT_K: 2 sqrt(k m) = 248)
FRICTION_EPS = 1.0e-4                     # m/s, regularised-Coulomb velocity scale of CRANE friction (A, 1e-5..1e-3;
                                          #   creep under a held load ~ FRICTION_EPS x r / sqrt(1 - r^2), r = F / (mu N);
                                          #   at 1e-3 a box creeps 5 mm before the true slide angle: scratch test s3c)
LIMIT_K = 2.0e5                           # N/m or N m/rad, joint-limit penalty stiffness (A)
LIMIT_C = 2.0e3                           # N s/m or N m s/rad, joint-limit penalty damping (A)
NEWTON_ITERS = 4                          # max Newton passes per step (solver choice): stops when the linearised
                                          #   contact forces match the force law at the new velocity
NEWTON_TOL = 0.02                         # relative force tolerance of that test (+ 0.01 N absolute; solver choice)

# MuJoCo reference solver settings (C: sim_spec section 7, T1 column)
MJ_INTEGRATOR = 'implicitfast'
MJ_CONE = 'elliptic'
MJ_IMPRATIO = 10.0
MJ_SOLREF = (0.02, 1.0)                   # MuJoCo default contact reference (S: MuJoCo docs); A for this use
MJ_SOLIMP = (0.9, 0.95, 0.001)            # MuJoCo default impedance (S: MuJoCo docs)
MJ_WELD_SOLREF = (0.004, 1.0)             # weld equality used at a seated latch in the docking reference (A; sim_spec
                                          #   used 0.005-0.01 for loop welds)

# ---------------------------------------------------------------------------------------------- floor friction
MU_DRY = 0.8                              # roller polyurethane on dry sealed concrete (A, 0.6-0.9; rubber-on-dry-concrete
                                          #   handbook range 0.6-0.85, Engineering ToolBox "friction coefficients")
MU_WET = 0.4                              # same, wet (A, 0.25-0.5; rubber-on-wet-concrete 0.45-0.75 is an upper bound,
                                          #   polished wet floors go down to ~0.2)
MU_BOX = 0.5                              # chassis / face plate (anodised aluminium, ABS) on concrete or on another
                                          #   module (A, 0.3-0.6)
MU_FOOT = 1.0                             # (C) catalogue pad foot mu 1.0
MU_CASTER = 0.03                          # (C) catalogue caster rolling coefficient 0.03, modelled as an isotropic
                                          #   regularised friction (a free swivel caster)

# ---------------------------------------------------------------------------------------------- mecanum base module
# "M-base": a 2 x 2 x 1 lattice-cell chassis on four 100 mm mecanum wheels in wheel wells, 6 F-100 faces
# (+-x, +-y, top, bottom).  No catalogue v1 entry exists yet; this is the minimum design consistent with the catalogue
# conventions (100 mm pitch, side ports on the 100 mm datum, XM540-W150 wheel drive, 130 g faces).
PITCH = cat.PITCH                         # (C) 0.100 m
DATUM = cat.DATUM                         # (C) 0.100 m, side ports above the floor
BASE_L, BASE_W, BASE_H = 0.200, 0.200, 0.100   # m chassis box (D: 2 x 2 x 1 cells)
BASE_Z = DATUM                            # m chassis centre height at rest (D: side ports on the datum)
WHEEL_R = 0.050                           # m (S, retailer: Nexus Robot 100 mm mecanum wheel; REALITY.md s3)
WHEEL_W = 0.045                           # m wheel width (S, retailer drawing of the 100 mm Nexus wheel, ~45 mm)
WHEEL_X, WHEEL_Y = 0.060, 0.070           # m wheel centres from the chassis centre (D: inside the 200 mm footprint,
                                          #   wells clear of the side faces)
WHEEL_M = 0.20                            # kg rotating wheel mass (A, retailer 100 mm aluminium mecanum 0.15-0.30 kg)
WHEEL_ARMATURE = 5.0e-4                   # kg m^2 reflected rotor + gear inertia on the wheel axle (A, 1e-4..2e-3;
                                          #   XM540 rotor inertia is not published)
ROLLER_ANGLE = math.radians(45.0)         # (S) Ilon mecanum wheel, rollers at 45 deg to the axle
ROLLER_N = 9                              # rollers per wheel in the MuJoCo explicit-roller reference (A: typical of
                                          #   100 mm retail mecanum wheels; envelope ripple 0.08 mm, scratch analysis
                                          #   in mjcf.roller_layout docstring)
ROLLER_ANGLE_EFF = math.atan(math.tan(ROLLER_ANGLE) * math.sin(math.pi / ROLLER_N) / (math.pi / ROLLER_N))
                                          # (D) finite-roller correction used by CRANE's contact: away from the
                                          #   bottom position the roller axis tilts, its projection on the floor is
                                          #   atan(tan(45 deg) cos(phi)); strafe speed ~ tan(angle) averaged over one
                                          #   roller pitch phi in +-pi/N gives tan(45) sinc(pi/N): 44.43 deg for 9
                                          #   rollers.  The controller's inverse kinematics keep the nominal 45 deg.
ROLLER_R = 0.012                          # m roller max radius (A, from the 100 mm wheel drawing ~22-25 mm dia)
ROLLER_A = 0.034                          # m ellipsoid semi-axis along the roller (D: minimises the envelope ripple
                                          #   for ROLLER_N, ROLLER_R and WHEEL_R; axial half-width 24 mm ~ WHEEL_W/2)
ROLLER_M = 0.004                          # kg per roller (A)
ROLLER_DAMP = 1.0e-5                      # N m s/rad roller bearing damping in MuJoCo (A); CRANE's free-direction
ROLLER_C = ROLLER_DAMP / ROLLER_R ** 2    #   viscous coefficient is the same loss seen at the contact (D) N s/m
WHEEL_STALL = cat.WHEEL_STALL             # (C) 7.3 N m XM540-W150 stall at 12 V
WHEEL_W0 = 53 * RPM                       # (C) 53 rpm no-load, rad/s
WHEEL_KV = 0.5                            # N m s/rad wheel velocity-servo gain (A, 0.2-2; Dynamixel velocity P gain is
                                          #   in firmware units, not published as SI)
WHEEL_KV_HOLD = 50.0                       # N m s/rad wheel servo gain when braked/holding (A: position-hold mode;
                                          #   torque still capped at WHEEL_STALL)
WHEEL_DAMP = 0.0                          # N m s/rad axle viscous friction (A; coasting losses sit in ROLLER_C)
BASE_MOTOR_M = 0.165                      # kg per XM540 (S, ROBOTIS e-manual) x 4, on the chassis
BASE_FRAME_M = 0.45                       # kg chassis frame and wheel wells (A, 0.3-0.6)
BASE_CORE_M = 0.38                        # kg controller, IMU, radio, 20 Wh buffer (C: X-core content)
BASE_FACES = 6                            # F-100 faces on the base (D: +-x, +-y side-by-side, top and bottom stacking)
FACE_M = cat.FACE_M                       # (C) 0.130 kg per face
BASE_M = BASE_FRAME_M + BASE_CORE_M + 4 * BASE_MOTOR_M + BASE_FACES * FACE_M   # (D) 2.27 kg chassis part
MODULE_M = BASE_M + 4 * WHEEL_M           # (D) 3.07 kg whole module
BOX_RECESS = 0.0015                       # m collision box recessed behind the face plane (C: catalogue 'mated contact')

# ---------------------------------------------------------------------------------------------- dock (F-100)
_D = cat.CATALOG.dock
FACE_TENSION = _D.axial                   # (C) 720 N
FACE_BENDING = _D.bending                 # (C) 25 N m
FACE_TORSION = _D.torsion                 # (C) 15 N m
FACE_SHEAR = _D.shear                     # (C) 400 N
FACE_FILTER = _D.break_filter_s           # (C) 0.030 s low-pass on the face load before the break test
TOL_LATERAL = _D.tol_lateral              # (C, S SINGO) 5 mm
TOL_AXIAL = _D.tol_axial                  # (C, S SINGO) 6 mm
TOL_ANGLE = math.radians(_D.tol_angle_deg)  # (C, S SINGO) 5 deg
CAPTURE_VMAX = 0.05                       # m/s relative port speed allowed at capture (A; sim_spec section 5)
DRAWIN_F = _D.drawin_force                # (C) 35 N cap on the draw-in force
DRAWIN_K = _D.drawin_k                    # (C) 35 N/mm before saturation
DRAWIN_ZETA = _D.drawin_damping           # (C) critical-damping ratio 1
HOOK_HALF = _D.hook_square / 2            # (C) hooks on a 56 mm square: +-28 mm from the pad centre
SEAT_TOL = _D.seated_tol                  # (C) 0.5 mm
SEAT_TOL_ANG = math.radians(_D.seated_tol_deg)   # (C) 0.5 deg
SEAT_HOLD = 0.050                         # s the residual must stay inside the seat tolerance (A; sim_spec 50 ms)
SEAT_TIMEOUT = 2.0                        # s capture -> seat budget before the attempt counts as failed (C: t_drawin
                                          #   1.5 s + margin; sim_spec 2 s)
DOCK_APPROACH_V = 0.02                    # m/s strafe speed of the docking approach (A, fiducial servo creep speed)

# ---------------------------------------------------------------------------------------------- attachments
_LIN = cat.CATALOG.variant('lin')
LIN_F = _LIN.act[0].peak                  # (C, S PA-14) 667 N
LIN_V0 = _LIN.act[0].w0                   # (C, S PA-14) 9.4 mm/s no load
LIN_STROKE = _LIN.act[0].hi               # (C) 0.100 m
LIN_LEN = _LIN.envelope[0]                # (C) 0.300 m retracted
LIN_SEC = _LIN.envelope[1]                # (C) 0.060 m square section
LIN_BODY_M = _LIN.limit('body_part_mass')  # (C) 0.82 kg
LIN_ROD_M = _LIN.limit('rod_part_mass')   # (C) 0.42 kg
LIN_KV = 2.0e4                            # N s/m lead-screw velocity servo (A: stiff, the screw is self-locking)
LIN_BODY_COM = -0.05                      # m body-part CoM along the actuator from the module centre (A)
LIN_ROD_COM = 0.05                        # m rod-part CoM at zero extension (A; module CoM -0.02 m in the catalogue)

_JH = cat.CATALOG.variant('JH16')
JH_M = _JH.mass                           # (C) 1.05 kg
JH_LEN = _JH.envelope[0]                  # (C) 0.200 m
JH_PEAK = _JH.act[0].peak                 # (C, S HEBI X8-16) 38 N m
_JL = cat.CATALOG.variant('JLb')
JL_M = _JL.mass                           # (C) 0.53 kg
JL_PEAK = _JL.act[0].peak                 # (C, S XM540-W270) 10.6 N m stall
B300_M = cat.CATALOG.variant('B300').mass  # (C) 0.35 kg
B200_M = cat.CATALOG.variant('B200').mass  # (C) 0.32 kg
B100_M = cat.CATALOG.variant('B100').mass  # (C) 0.29 kg
GRIP_M = cat.CATALOG.variant('grip').mass  # (C) 0.72 kg
PAYLOAD_M = 2.0                           # kg scenario payload (task statement)
ARM_KP = (400.0, 120.0)                   # N m/rad shoulder, elbow position-servo gains (A)
ARM_KV = (20.0, 6.0)                      # N m s/rad (A)
ARM_DAMP = 0.5                            # N m s/rad joint viscous friction (A)
ARM_ARMATURE = 0.01                       # kg m^2 reflected inertia at each arm joint (A; sim_spec required >= 0.05 for
                                          #   Coulomb joints, none here)

# ---------------------------------------------------------------------------------------------------- catalogue v2
# The self-mobile mecanum base (forge.spec.catalog_v2.BASES): footprint, wheel spacing, wheel radius, masses, motor
# speed-torque line (goBILDA 5203), wheel mu and rolling resistance are read from the catalogue at build time
# (sources there and in docs/SOURCES.md).  Only the values the catalogue does not carry are set here.
V2_WHEEL_W = WHEEL_W                      # m Nexus 100 mm wheel width (S, as WHEEL_W: the same wheel)
V2_ARMATURE = WHEEL_ARMATURE              # kg m^2 reflected rotor inertia on the axle (A, 1e-4..2e-3: rotor inertia
                                          #   not published for the 5203; 550-size rotor ~2e-6 x 19.2^2 = 7e-4)
V2_KP_DUTY = 0.5                          # duty per rad/s of speed error in the driver's speed loop (A: a PI loop's
                                          #   P part; full duty at 2 rad/s error.  Duty saturates on every
                                          #   full-command and braking case reported, where only the line matters)
V2_BOX_Z = (0.050, 0.120)                 # m chassis collision box bottom / top above the floor (A: 50 mm clearance
                                          #   under the plate, deck at the catalogue height 0.12 m)
V2_ITEM_MU = MU_BOX                       # item (tote, plank) on a deck plate (A, as MU_BOX)
V2_CONT_WINDOW = 1.0                      # s window for the continuous-torque flag: mean |tau| over the last window
                                          #   above tau_cont = cont_frac x tau_stall (A; thermal time constants are
                                          #   minutes, so a steady-state mean is the relevant quantity)
V2_CONTACT_K = 3.0e5                      # N/m per wheel contact for catalogue-v2 bases (A, swept 1e5..1e6: hard
                                          #   PP/PE roller on concrete, ~0.5 mm at a 150 N wheel load).  CONTACT_K
                                          #   (2e4, calibrated on 7.5 N wheel loads) sinks 7.6 mm under a 40 kg
                                          #   payload, shrinking the rolling radius 8 % (found by cap_check B1)
V2_CONTACT_C = 3.0e3                      # N s/m, about critical for a 10 kg wheel share at V2_CONTACT_K (A)
V2_MJ_SOLREF = (0.005, 1.0)               # MuJoCo twin contact time constant for v2 (A: stiffer than the default
                                          #   0.02 for the same reason; >= 2 dt as MuJoCo recommends)

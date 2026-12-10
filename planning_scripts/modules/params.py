"""Shared module parameters for P3 (forge). SI units. Sources in P3_module_ecosystem.md."""
import math
g = 9.81
RPM = 2 * math.pi / 60
# --- F-100 docking face -------------------------------------------------
FACE_M = 0.06          # kg per face (HiGen-class mechanical latch, 67 g published)
HOOK_F = 180.0         # N rated tension per hook (design value, 4 hooks)
HOOK_A = 0.028         # m half-side of the hook square
PAD_A = 0.040          # m half-side of the 80 mm contact pad
CONN_AX = 4 * HOOK_F   # N axial tension
CONN_SH = 400.0        # N shear (4 tapered pins)
CONN_M = 25.0          # N m bending (rated, see connector.py)
CONN_T = 15.0          # N m torsion
CONN_C = 3000.0        # N compression (pad bearing)
# --- masses (kg) --------------------------------------------------------
M = dict(core=0.70, packE=0.85, packP=0.81, JH=0.85, JL=0.40, lin=1.10,
         hub=0.45, hub_ballast=2.45, wheel=0.55, track=1.60, grip=0.62,
         wrist=0.25, cam=0.19, lidar=0.29, foot=0.15, hook=0.12, fork=0.35,
         blade=0.30)
def beam_m(L):         # two faces + 0.30 kg/m tube
    return 0.12 + 0.30 * L
PITCH = 0.10           # lattice pitch, every inline module is a multiple of it
# --- actuators ----------------------------------------------------------
JH_PK, JH_CT, JH_W0 = 38.0, 16.0, 15 * RPM      # HEBI X8-16 (r=16)
JL_PK, JL_CT, JL_W0 = 10.6, 3.5, 30 * RPM       # Dynamixel XM540-W270 @12 V
def jh(r):             # X8 family: tau_pk ~ r, w0 ~ 1/r  (X8-3/9/16 fit)
    return 38.0 * r / 16, 16.0 * r / 16, 15 * RPM * 16 / r
LIN_F, LIN_V, LIN_STROKE, LIN_SIDE_M = 667.0, 0.015, 0.10, 8.0
WHEEL_R, WHEEL_PK, WHEEL_W0 = 0.075, 7.0, 60 * RPM
MU_TRACTION, MU_OMNI, MU_TRACK, MU_FOOT = 0.9, 0.6, 1.0, 1.0
TRACK_V, TRACK_F = 0.25, 150.0
GRIP_F, GRIP_PAYLOAD = 170.0, 5.0
PACK = dict(E=(146.0, 384.0), P=(108.0, 960.0))   # Wh, W continuous at 24 V

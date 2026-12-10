"""Assembly architecture timing: per-operation times and build time for a 10-part robot."""
from params import *
t_latch, t_verify = 2.0, 2.0                 # HiGen 0.2 s .. SINGO 25 s published; 2 s design
fine = 0.06 / 0.010                          # 60 mm guarded approach at 10 mm/s
coarse = 3 * (math.pi / 2) / (JL_W0 * 0.5)   # three 90-deg joint moves at half no-load speed
arm_pick = coarse + fine + t_latch + t_verify
arm_place = coarse + fine + t_latch + t_verify + t_latch + 3.0     # + release handler face, retreat
drive_dock = 0.3 / 0.05 + t_latch + t_verify                       # 0.3 m guarded approach at 50 mm/s
detach = t_latch + 3.0
print(f"arm pick from rack   = {arm_pick:.0f} s")
print(f"arm place and release = {arm_place:.0f} s  -> arm attach total {arm_pick+arm_place:.0f} s + carry")
print(f"drive-dock attach    = {drive_dock:.0f} s + travel")
print(f"detach (either side) = {detach:.0f} s ; detach + stow in rack = {detach+coarse+fine:.0f} s")
v = WHEEL_R * WHEEL_W0 * 0.6
print(f"\nbuild of a 10-part robot (6 arm-placed + 4 drive-docked parts), cruise {v:.2f} m/s")
print("depot distance | self-assembly+rack | dedicated assembler robot | fixed station (gantry 12 s/op)")
for D in (1.0, 3.0, 10.0):
    self_t = 6 * (arm_pick + arm_place) + 4 * (drive_dock + 2 * 0.5 / v) + 2 * D / v
    ded_t = 10 * (arm_pick + arm_place) + 2 * D / v           # assembler commutes once, builds on site from a carried kit
    sta_t = 10 * 12.0 + 2 * D / v                             # robot-to-be travels to station and back
    print(f"   {D:4.1f} m      |   {self_t:5.0f} s          |   {ded_t:5.0f} s                 |  {sta_t:5.0f} s")
print("\nmodules locked up by the architecture:")
print("   self-assembly + rack : 0 (the arm that builds is the arm that works)")
print("   dedicated assembler  : core + pack + 2 wheels + 3 joints + foot = 8 modules (67% of the small inventory)")
print("   fixed station        : 0 inventory modules, but 1 site; every rebuild costs a round trip")
print("\nintermediate stability while an arm holds a part at reach R (narrow base, b=0.10 m, 3.65 kg):")
for nm, mp in (("beam300", beam_m(0.3)), ("JH", M['JH']), ("L-lin", M['lin']), ("track", M['track'])):
    arm = beam_m(0.3) + M['JL']
    f = lambda R: 3.65 * 0.10 - arm * (R / 2 - 0.10) - mp * (R - 0.10)
    lo, hi = 0.1, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    print(f"   {nm:8s} {mp:.2f} kg: base tips beyond R = {lo:.2f} m")

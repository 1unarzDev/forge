"""F-100 face: capacities from the 4-hook model, and when the connector binds in arms."""
from params import *
# bending about one pad edge: far hooks at PAD_A+HOOK_A, near hooks at PAD_A-HOOK_A,
# linear strain distribution, far hooks at rated load.
far, near = PAD_A + HOOK_A, PAD_A - HOOK_A
M_edge = HOOK_F * (2 * far + 2 * near * near / far)
# about a pad corner (diagonal): one far hook, two mid hooks, one near hook
d = math.sqrt(2)
far_d, mid_d, near_d = PAD_A * d + HOOK_A * d, PAD_A * d, PAD_A * d - HOOK_A * d
M_diag = HOOK_F * (far_d + 2 * mid_d * mid_d / far_d + near_d * near_d / far_d)
print(f"axial tension      = {CONN_AX:.0f} N  (4 x {HOOK_F:.0f} N hooks)")
print(f"bending, edge axis = {M_edge:.1f} N m ; diagonal axis = {M_diag:.1f} N m ; rated {CONN_M:.0f} N m")
print(f"ladder (2 faces 100 mm apart) bending = {CONN_AX*PITCH:.0f} N m (+ own 2x{CONN_M:.0f} ignored)")
print(f"SMORES-EP check: 88.4 N face on 80 mm cube -> moment ~ {88.4*0.04:.1f} N m (F-100 is {CONN_M/(88.4*0.04):.0f}x)")
# straight horizontal arm: uniform lam kg/m (beams + faces) plus payload m at tip
lam = beam_m(0.3) / 0.3
print(f"\narm line density (300 mm beams) = {lam:.2f} kg/m")
print("payload  R_bind(conn 25)  R(JH cont 16)  R(JH peak 38)  R(JL cont 3.5)  R(ladder 72)")
def R_at(Mlim, m):
    # lam*g*R^2/2 + m*g*R = Mlim
    a, b, c = lam * g / 2, m * g, -Mlim
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
for m in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0):
    print(f"{m:5.1f} kg   {R_at(CONN_M,m):6.2f} m        {R_at(JH_CT,m):6.2f} m       "
          f"{R_at(JH_PK,m):6.2f} m       {R_at(JL_CT,m):6.2f} m       {R_at(72,m):6.2f} m")
print("\n=> a JH shoulder at continuous rating (16) binds before the face (25);")
print("   at peak (38), with twin shoulders, or on any axis the actuator does not drive")
print("   (base yaw, side load, static frame) the face binds first.")
k = 1500.0  # N m/rad lumped face stiffness (design value)
for n, Mb in ((2, 10.0), (5, 10.0), (5, 20.0)):
    R = 0.8
    print(f"droop: {n} faces in series, mean moment {Mb:.0f} N m, R={R} m -> tip sag ~ {1000*n*Mb/k*R/2:.0f} mm")

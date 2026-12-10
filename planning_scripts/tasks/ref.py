"""R0 placeholder module numbers (generic; replace with the module-catalogue values and re-run).
SI units. Every threshold in P4_tasks_missions.md is a function of this file."""
g = 9.81
BASE_W = dict(m=3.0, a=0.13, r=0.05, mu=0.8, width=0.30, v=0.5)      # wheeled base, a = half support length
BASE_T = dict(m=4.5, a=0.20, mu=0.9, width=0.32, v=0.25)             # tracked base
BATT = dict(m=1.0)
MB = BASE_W['m'] + BATT['m']                                          # minimal mobile unit 4.0 kg
J = dict(H=dict(tau=40., m=1.6, w=0.6, cs=0.14, eps=8.7e-3),          # heavy / medium / light / precision joints
         M=dict(tau=12., m=0.7, w=1.5, cs=0.10, eps=3.5e-3),
         L=dict(tau=4.,  m=0.3, w=4.0, cs=0.07, eps=1.7e-3),
         P=dict(tau=3.,  m=0.35, w=1.0, cs=0.07, eps=0.35e-3))
LINK = dict(L=0.30, m=0.20, M=15., cs=0.06)                           # light link, M = dock bending limit
RLINK = dict(L=0.30, m=0.55, M=40., cs=0.10)                          # reinforced link
TELE = dict(Lc=0.35, stroke=0.30, m=1.3, F=300., Mlat=12., v=0.03, cs=0.08)
GRIP = dict(m=0.4, Fmin=5., Fmax=80., dF=2.0, cs=0.08)                # rigid parallel gripper
CGRIP = dict(m=0.3, Fmin=0.5, Fmax=15., dF=0.3)                       # compliant gripper
OUTR = dict(m=0.5, ext=0.20)
T_MOD = 10.0                                                          # s of assembly time charged per module

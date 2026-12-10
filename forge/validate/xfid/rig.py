"""Ported unchanged from docs/experiments/S1/rig.py (c64e876) except the import of .common.

Fixed-base arm rig for the cross-fidelity runs: a chain of catalogue modules on a core port, a force applied at
the analytic tier's tool point, and every limit the analytic tier checks read from the settled simulation:
joint torque (actuator), face wrench at the pad centre (F/T sensors, v1 interaction rule), L-lin rod side moment and
axial load at the bearing, hub body moment."""
from .common import *
from forge.sim.spec import catalog, beam
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build
from forge.sim.connector import mate_wrenches, utilisation, face_loads
from forge.sim import limits
from forge.analytic.params import P3 as P

# analytic tool point beyond the tool's root face (forge.analytic.arm.TOOLS), by catalogue type
TOOL_POINT = dict(grip=0.135, gripS=0.135, fork=0.05, hook=0.06, blade=0.02, foot=0.05, cam=0.06)


def loads(c, d):
    """element -> dict(v, pk, ct, ...) for every limit the analytic tier checks. Faces: v = v1 interaction utilisation
    (limit 1 for both ratings) with the components alongside; joints: |actuator torque| vs the short-duty rating
    (stall, or the 20 s rating where the catalogue has one) and the continuous rating."""
    out = {}
    for (uid, k), (aid, sign, mode) in c.acts.items():
        dr = c.spec(uid).drives[k]
        if aid is None or dr.kind != 'hinge' or mode != 'pos':
            continue
        out[('joint', uid)] = dict(v=abs(float(d.actuator_force[aid])), pk=min(dr.peak, dr.duty20 or dr.peak), ct=dr.cont)
    for key, w in mate_wrenches(c, d).items():
        bend = c.mates[key]['bend']
        ten, comp, sh, tor, ben = (float(x) for x in face_loads(w))
        out[('face', key[0][0], key[1][0])] = dict(v=float(utilisation(w, P, bend)), pk=1.0, ct=1.0, bend=ben, tors=tor, shear=sh,
                                                  ten=ten, comp=comp, bend_limit=float(min(P.CONN_M, bend)))
    for (uid, k), r in limits.lin_loads(c, d).items():
        out[('lin_side', uid)] = dict(v=r['side'], pk=P.LIN_SIDE_M, ct=P.LIN_SIDE_M)
        out[('lin_axial', uid)] = dict(v=abs(r['axial']), pk=P.LIN_F, ct=P.LIN_F)
    for uid, mom in limits.hub_moments(c, d).items():
        out[('hub', uid)] = dict(v=mom, pk=P.CONN_M, ct=P.CONN_M)
    return out


def worst(L, rating='pk', only=None):
    u = {k: r['v'] / r[rating] for k, r in L.items() if r[rating] > 0 and (only is None or k[0] in only)}
    k = max(u, key=u.get)
    return u[k], k


class Rig:
    def __init__(self, types, port='x+', load_off=None, cat=None, opts=T1, q=None, gravity=None, rolls=None, settle=1.5):
        self.cat = cat or catalog()
        self.types = list(types)
        m = Morph().add('core', 'core')
        chain('a', self.types, root='core', root_port=port, m=m, rolls=rolls)
        if gravity is not None:
            opts = SimOptions(**{**opts.__dict__, 'gravity': tuple(gravity)})
        self.c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=self.cat, opts=opts))
        self.M = self.c.model
        self.q = dict(q or {})
        self.n = int(settle / opts.dt)
        last = f'a{len(self.types) - 1}'
        t = self.types[-1]
        if load_off is None:
            load_off = TOOL_POINT.get(t)
        if t in TOOL_POINT or load_off is not None and t in ('grip', 'fork'):
            self.site, self.sgn, self.off = self.M.site(f'{last}:x-').id, -1.0, load_off
        else:                                   # no tool: the load acts at (or `load_off` beyond) the last free face
            self.site, self.sgn, self.off = self.M.site(f'{last}:x+').id, 1.0, load_off or 0.0
        self.body = self.M.site_bodyid[self.site]

    def point(self, d):
        return d.site_xpos[self.site] + self.sgn * self.off * d.site_xmat[self.site].reshape(3, 3)[:, 0]

    def settle(self, F=(0, 0, 0), torque=(0, 0, 0)):
        c, M = self.c, self.M
        d = mujoco.MjData(M)
        for u, a in self.q.items():
            c.set_q(d, u, a); c.ctrl(d, u, a)
        F = np.asarray(F, float); T = np.asarray(torque, float)
        for _ in range(self.n):
            mujoco.mj_forward(M, d) if d.time == 0 else None
            p = self.point(d)
            d.xfrc_applied[self.body, :3] = F
            d.xfrc_applied[self.body, 3:] = np.cross(p - d.xipos[self.body], F) + T
            mujoco.mj_step(M, d)
        return d

    def loads(self, d):
        return loads(self.c, d)

    def util(self, F=(0, 0, 0), rating='pk', torque=(0, 0, 0), only=None):
        L = loads(self.c, self.settle(F, torque))
        return (*worst(L, rating, only), L)

    def capacity(self, direction=(0, 0, -1), rating='pk', hi=400.0, n=14):
        """Largest force along `direction` at the tool point with every limit respected [N], and the element that
        binds just above it. 0 if the unloaded arm already violates a limit."""
        dirn = np.asarray(direction, float)
        if self.util((0, 0, 0), rating)[0] >= 1.0:
            return 0.0, self.util((0, 0, 0), rating)[1]
        F = bisect(lambda f: self.util(f * dirn, rating)[0] < 1.0, 0.0, hi, n)
        return F, self.util(1.02 * F * dirn + 1e-3 * dirn, rating)[1]


def cat_with(**beams):
    """Catalogue plus beams of free length: cat_with(BX=0.27)."""
    return {**catalog(), **{k: beam(L, type_=k) for k, L in beams.items()}}

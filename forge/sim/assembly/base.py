"""Planar motion of a mobile body by its own wheels or tracks: turn in place, follow a line, creep onto a dock.
Feedback is the body pose (the fiducial servo of the catalogue is not modelled as a sensor; pose noise can be
injected through `noise`).  Commands are wheel speed setpoints only."""
from __future__ import annotations
import math
import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Base:
    V_MAX, V_DOCK, W_MAX = 0.25, 0.02, 1.2

    def __init__(self, sim, core='core', noise=None):
        self.sim, self.core, self.noise = sim, core, noise
        self._hash = None
        self.exclude = set()         # units that are cargo, not drive (a wheel carried at the arm tip)

    def _wheels(self):
        c = self.sim.c
        if self._hash != c.hash:
            self._hash = c.hash
            cb = self.sim.body(self.core)
            Rc, pc = self.sim.d.xmat[cb].reshape(3, 3), self.sim.d.xpos[cb]
            mem = set(self.sim.members(self.core))
            ws = []
            for (uid, k), (aid, sign, mode) in c.acts.items():
                if mode != 'vel' or uid not in mem or aid is None or uid in self.exclude:
                    continue
                dr = c.spec(uid).drives[k]
                r = dr.radius or (0.075 if dr.axis[0] else 0.05)
                y = float((Rc.T @ (self.sim.d.xpos[self.sim.body(uid)] - pc))[1])
                ws.append((uid, k, y, r, float((Rc.T @ (self.sim.d.xpos[self.sim.body(uid)] - pc))[0])))
            self.ws = ws
            ys = [w[2] for w in ws]
            self.track = (max(ys) - min(ys)) if ws else 0.2
            self.rc = float(np.mean([w[4] for w in ws])) if ws else 0.0      # turn centre ahead of the core [m]
        return self.ws

    @property
    def mobile(self):
        ws = self._wheels()
        return bool(ws) and any(w[2] > 0 for w in ws) and any(w[2] < 0 for w in ws)

    def cmd(self, v, w):
        c, d = self.sim.c, self.sim.d
        for uid, k, y, r, _ in self._wheels():
            c.ctrl(d, uid, (v - np.sign(y) * w * self.track / 2) / r, k)

    def yaw_rate(self):
        b = self.sim.body(self.core)
        return float(self.sim.d.cvel[b][2])

    def cmd_w(self, v, w, dt=0.01):
        """cmd with a PI loop on the measured yaw rate: a skid-steered base scrubs, so the commanded wheel-speed
        difference alone under-turns (a 4-wheel base stalls at a few degrees per second)."""
        self._wi = float(np.clip(getattr(self, '_wi', 0.0) + 25.0 * (w - self.yaw_rate()) * dt, -6.0, 6.0))
        self.cmd(v, w + self._wi)

    def stop(self, T=0.3):
        self._wi = 0.0
        self.cmd(0.0, 0.0)
        self.sim.run(T)

    def pose(self):
        x, y, yaw, _, _ = self.sim.pose2(self.core)
        if self.noise is not None:
            x, y, yaw = self.noise(x, y, yaw)
        return x, y, yaw

    def turn(self, heading, tol=math.radians(0.4), T=25.0):
        st = dict(n=0)
        self._wi = 0.0

        def ctl(sim):
            e = wrap(heading - self.pose()[2])
            self.cmd_w(0.0, float(np.clip(3.0 * e, -self.W_MAX, self.W_MAX)))
            st['n'] = st['n'] + 1 if (abs(e) < tol and abs(self.yaw_rate()) < 0.01) else 0
        ok = self.sim.run(T, ctl, until=lambda s: st['n'] >= 10)
        self._wi = 0.0
        self.cmd(0.0, 0.0)
        return ok

    def line(self, P, heading, reverse=False, vmax=None, vmin=0.0, tol=0.003, T=40.0, until=None, k2=100.0, tick=None, L=None):
        """Drive the core along the line through P with body heading `heading` (backwards when reverse) until it is
        within `tol` of P along the line, or `until(sim)`.  Returns 'arrived' | 'until' | 'timeout'."""
        vmax = self.V_MAX if vmax is None else vmax
        ch, sh = math.cos(heading), math.sin(heading)
        sg = -1.0 if reverse else 1.0
        st = dict(why='timeout')
        self._wi = 0.0

        def ctl(sim):
            x, y, yaw = self.pose()
            rx, ry = x - P[0], y - P[1]
            dist = -sg * (rx * ch + ry * sh)             # remaining, positive before P
            e = -rx * sh + ry * ch
            eth = wrap(yaw - heading)
            sp = float(np.clip(1.2 * abs(dist), vmin, vmax)) * (1.0 if dist > 0 else -1.0)
            v = sg * sp
            w = -k2 * v * e - (1.0 + 2.0 * math.sqrt(k2) * abs(v)) * eth
            if L is not None and abs(L) >= 0.25 and v * L > 0:
                # long appendage: steer the face itself onto the line (e_f' = -1.5 e_f at any speed)
                w = -(1.5 * (e + L * math.sin(eth)) + v * math.sin(eth)) / L
            self.cmd_w(v, float(np.clip(w, -self.W_MAX, self.W_MAX)))
            st['dist'] = dist
            if tick:
                tick(sim)

        def done(sim):
            if until and until(sim):
                st['why'] = 'until'; return True
            if abs(st.get('dist', 1.0)) < tol:
                st['why'] = 'arrived'; return True
            return False
        self.sim.run(T, ctl, until=done)
        self._wi = 0.0
        self.cmd(0.0, 0.0)
        return st['why']

    def goto(self, x, y, heading=None, tick=None):
        """Turn towards (x, y) (or away from it, whichever is nearer), drive there, turn to `heading`."""
        px, py, yaw = self.pose()
        self._wheels()
        rc = self.rc
        hf = yaw if heading is None else heading
        cx, cy = x + rc * math.cos(hf), y + rc * math.sin(hf)          # where the turn centre must stand
        qx, qy = px + rc * math.cos(yaw), py + rc * math.sin(yaw)
        if math.hypot(cx - qx, cy - qy) > 0.01:
            h = math.atan2(cy - qy, cx - qx)
            rev = abs(wrap(h - yaw)) > math.pi / 2
            hh = wrap(h + math.pi) if rev else h
            self.turn(hh)
            self.line((cx - rc * math.cos(hh), cy - rc * math.sin(hh)), hh, reverse=rev, tick=tick)
        if heading is not None:
            self.turn(heading)
        self.stop(0.2)

    def align(self, P, heading, reverse=False, back=0.30, tol_e=0.0015, tol_th=math.radians(0.4), tick=None):
        """Stand at P with `heading`, on the line, before a final approach in direction `reverse`.  A turn in place
        leaves a skid-steered base off the line (it turns about its wheelbase centre, not the core), and the short
        final approach cannot remove that: shuttle back along the line and forward again until the error is small."""
        ch, sh = math.cos(heading), math.sin(heading)
        sg = -1.0 if reverse else 1.0
        for k in range(4):
            x, y, yaw = self.pose()
            e = -(x - P[0]) * sh + (y - P[1]) * ch
            if abs(e) <= tol_e and abs(wrap(yaw - heading)) <= tol_th:
                return k
            Pb = (P[0] - sg * back * ch, P[1] - sg * back * sh)
            self.line(Pb, heading, reverse=not reverse, tick=tick)
            self.line(P, heading, reverse=reverse, tick=tick)
        return 4

    def face_offset(self, site):
        """(forward, left) offset of a site from the core in the core's yaw frame, and the yaw of the site's x axis
        relative to the core's."""
        p, R = self.sim.site(site)
        x, y, yaw, _, _ = self.sim.pose2(self.core)
        dx, dy = p[0] - x, p[1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        return c * dx + s * dy, -s * dx + c * dy, wrap(math.atan2(R[1, 0], R[0, 0]) - yaw)

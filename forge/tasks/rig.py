"""Scripted-control helpers for the reference controllers.  They only write actuator setpoints through the compiled
scene; feedback is the simulated pose (the catalogue's fiducial servo is not modelled as a sensor here).

Rig adapts a Task to the interface forge.sim.assembly.base.Base and .arm.Arm expect (c, d, body, pose2, site, members,
run), so the planar base controller and the sagittal arm IK of the assembly work on an enforcing Episode unchanged.

Speed policy (D0023): ONE policy for every drive.  CRUISE on open floor; CRAWL (0.02 m/s) while any driven contact
element (a wheel, or the roller span of a track) is within EDGE_ZONE of a step / sill / slope edge.  A run-up is a
different, labelled manoeuvre (policy='runup': CRUISE throughout)."""
from __future__ import annotations
import math
import numpy as np
from forge.sim.assembly.base import Base, wrap
from forge.sim.assembly.arm import Arm

CRAWL = 0.02
CRUISE = 0.20
EDGE_ZONE = 0.03


class Rig:
    def __init__(self, task, core='core'):
        self.task, self.core = task, core
        self.base, self.arm = Base(self, core), Arm(self, core)
        self.base.V_MAX = CRUISE

    c = property(lambda s: s.task.ep.c)
    d = property(lambda s: s.task.ep.d)

    def body(self, uid):
        return self.c.model.body(f'{uid}/p0').id

    def pose2(self, uid):
        b = self.body(uid)
        R = self.d.xmat[b].reshape(3, 3)
        return (float(self.d.xpos[b][0]), float(self.d.xpos[b][1]), float(np.arctan2(R[1, 0], R[0, 0])),
                float(np.arcsin(-R[2, 0])), float(np.arctan2(R[2, 1], R[2, 2])))

    def site(self, name):
        i = self.c.model.site(name).id
        return self.d.site_xpos[i].copy(), self.d.site_xmat[i].reshape(3, 3).copy()

    def members(self, uid):
        return next(comp for comp in self.c.scene.morph.components() if uid in comp)

    def every(self):
        return max(1, int(round(0.01 / self.c.model.opt.timestep)))

    def run(self, T, control=None, every=None, until=None):
        return self.task.run(T, control=(lambda: control(self)) if control else None,
                             until=(lambda: until(self)) if until else None, every=every or self.every())

    # ---- drive elements and the speed policy
    def drive_spans(self):
        """[(x_min, x_max)] of every driven contact element in the world frame (wheel, or a track's roller span)."""
        c, d = self.c, self.d
        m = c.model
        units = {uid for (uid, k), (aid, sg, mode) in c.acts.items() if mode == 'vel'}
        out = []
        for u in units:
            sp = c.spec(u)
            xs = []
            for k in range(1, sp.nparts):
                b = m.body(f'{u}/p{k}').id
                r = max((float(m.geom_size[g][0]) for g in range(m.ngeom) if m.geom_bodyid[g] == b), default=0.0)
                xs += [d.xpos[b][0] - r, d.xpos[b][0] + r]
            if xs:
                out.append((min(xs), max(xs)))
        return out

    def policy_speed(self, edges, policy='crawl', cruise=CRUISE):
        if policy == 'runup':
            return cruise
        for lo, hi in self.drive_spans():
            if any(lo - EDGE_ZONE <= e <= hi + EDGE_ZONE for e in edges):
                return CRAWL
        return cruise

    def drive_to(self, x_goal=None, T=1e9, edges=(), policy='crawl', cruise=CRUISE, heading=0.0, until=None, y=0.0,
                 tick=None, reverse=False, ramp=0.5, rem=None, taper=1.5, give_up=15.0):
        """Drive the core along +x (or backwards) to x_goal on the line y, holding `heading`, under the speed policy.
        `rem()` replaces the remaining distance (e.g. of a pushed object to its goal). Returns True when it arrived; gives up (False, with a
        note on the task) after `give_up` seconds without 5 mm of progress."""
        if rem is None:
            rem = lambda: (-1.0 if reverse else 1.0) * (x_goal - self.pose2(self.core)[0])
        st = dict(v=0.0)
        sg = -1.0 if reverse else 1.0
        dt = 0.01

        def ctl(_):
            x, yy, yaw, _, _ = self.pose2(self.core)
            target = self.policy_speed(edges, policy, cruise)
            target = min(target, max(CRAWL, taper * abs(rem())))
            st['v'] += float(np.clip(target - st['v'], -ramp * dt, ramp * dt))       # gentle starts: payloads ride by friction
            w = -2.0 * wrap(yaw - heading) - sg * 4.0 * (yy - y)
            self.base.cmd(sg * st['v'], float(np.clip(w, -0.6, 0.6)))
            if tick:
                tick(self)

        prog = dict(r=rem(), t=float(self.d.time), stalled=False)

        def done(_):
            r = rem()
            if r < prog['r'] - 0.005:
                prog.update(r=r, t=float(self.d.time))
            elif self.d.time - prog['t'] > give_up:        # a scripted controller that makes no progress stops trying
                prog['stalled'] = True
                return True
            return r <= 0.002 or (until is not None and until(self))
        self.run(T, ctl, until=done)
        if prog['stalled']:
            self.task.notes.append(f'controller gave up: no progress for {give_up:.0f} s (t = {self.d.time:.1f} s)')
        return not prog['stalled']

    def stop(self, T=0.3):
        self.base.cmd(0.0, 0.0)
        self.run(T)

    # ---- arm
    def arm_to(self, site, speed=0.5, settle=0.3, seeds=None, **want):
        """Joint-space move to the IK solution that puts `site` at want (f, z, pitch). Returns the solution or None."""
        q = self.arm.solve(site, seeds=seeds, **want)
        if q is None:
            return None
        self.arm.move(q, speed=speed, settle=settle)
        return q

    def servo_to(self, site, T=3.0, tol=0.003, **want):
        """Closed-loop tip servo on the measured site pose (corrects servo droop and the J-H series spring)."""
        def ctl(_):
            self.arm.servo(site, **want)

        def done(_):
            e = self.arm.error(site, **want)
            return all(abs(v) < (tol if k != 'pitch' else 0.02) for k, v in e.items())
        return self.run(T, ctl, until=done)

    def solve_forward(self, site, **want):
        """Arm IK seeded with the shoulder leaning towards +x (a height-only target has a mirror solution behind)."""
        js = self.arm.joints()
        seeds = [np.array([self.bend_sign(j[0], j[1]) * a if i == 0 else 0.0 for i, j in enumerate(js)]) for a in (1.4, 1.0, 0.6)]
        best = None
        for sd in seeds:
            q = self.arm.solve(site, seeds=[sd], avoid=False, **want)
            if q is not None and js and q[js[0][0]] * self.bend_sign(js[0][0], js[0][1]) > 0:
                return q
            best = best or q
        return best

    def grip(self, uid, force):
        """Closing force per jaw [N] (negative opens)."""
        for k in (0, 1):
            self.c.ctrl(self.d, uid, force, k)

    def close_on(self, uid, width, force, tick=None, margin=0.002, hold=0.5):
        """Close a gripper on an object of known width: jaws run in at full force (the jaw speed is proportional to
        the force command) until they are `margin` from the object by their own encoders, then close at `force`."""
        lim = dict(self.c.spec(uid).limits)
        q_stop = lim['stroke'] / 2 - width / 2 - margin
        self.grip(uid, lim['grip_max'])
        self.task.run(3.0, control=(lambda: tick(self)) if tick else None, until=lambda: self.c.q(self.d, uid, 0) >= q_stop)
        self.grip(uid, force)
        T = margin / (force / 4500.0) + hold
        self.run(min(T, 6.0), tick)

    def set_joint(self, uid, q, k=0):
        self.c.ctrl(self.d, uid, q, k)

    def bend_sign(self, uid, k=0, about=(0.0, 1.0, 0.0)):
        """+1 when a positive setpoint of this hinge turns right-handed about the world direction `about` (default
        +y: a link pointing up bends towards +x), -1 otherwise.  The sign depends on the roll the unit was mated at."""
        name, sign = self.c.joints[(uid, k)]
        ax = self.d.xaxis[self.c.model.joint(name).id]
        return (1.0 if float(ax @ np.asarray(about)) >= 0 else -1.0) * sign

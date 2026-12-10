"""Rebuild what every body did, second by second, from a replay log (scripts/viz/run_replay.py).

The executor is event-driven and abstract: a job is the sum of phase durations (t_meet + t_build + t_work + t_go,
forge/exec/fleet.py `_ecore` / `_coalitions`), and only t_end is logged. This module recomputes each phase with the
executor's own Router (same bodies, same exact cache keys, same branch choice: direct meet at the pick node, merge
where a member stands, or meet and mount at the depot station) and recovers the routes from Router.search. Every job
is checked: the recomputed phases must sum to the executor's t_end - t0 (to 1e-6 s), otherwise the job is reported
and drawn as an unexplained interval, never as an invented trajectory.

Phase order drawn inside a job (the executor only sums durations, so the order is a reconstruction; the total and
every phase duration are the executor's):
  release  T_SPLIT at the members' nodes if the job splits a rest off (the executor charges it inside t_build)
  travel   members drive their routes (or via the depot to mount an attachment, T_MOUNT each)
  dock     ceil(log2 members) dock rounds x T_DOCK_NOM / P_DOCK at the merge node: a timed interval, no trajectory
  drive    merged body drives on as one body (premerge branches)
  work     load / lift / inspect / grasp / hitch at the pick node
  carry    loaded drive to the destination (coalitions at FORM_SPEED, after T_FORM formation)

Parallel release (Fleet.PARALLEL_RELEASE, run key `parallel_release`): when a job peels units off a body, the
rest is idle at once and its latch release runs until rel = t + T_SPLIT. The rest is drawn as a release interval
up to rel, cut short when a later job peels more units off it before rel (that job draws its own release). A job
that takes the rest whole starts no earlier than rel, as in the executor (`_finish`, `_coalitions`). rel is read
from the log (`_replay_body`) or, for logs without it, set to the rest body's free + T_SPLIT.

Output: a list of glyph intervals {t0, t1, units, shape, at: ('node', n) | ('path', [(u, v, ts, te)...]), phase,
job, label}. Each unit is in exactly one glyph at every time (checked).
"""
import math

from forge.cap import mech
from forge.cap.body import Item
from forge.exec import fleet as F
from forge.exec.fleet import (FORM_SPEED, MU_PAD, MU_SLED, F_GRIP, P_DOCK, T_DOCK_NOM, T_FORM, T_GRASP, T_HITCH,
                              T_INSPECT, T_LOAD_RIGID, T_LOAD_TOTE, T_MOUNT, T_SPLIT, Router, Unit, coalition_body,
                              compose, sig_exact)

EPS = 1e-6


class Recon:
    def __init__(self, world, run):
        self.w, self.run = world, run
        self.r = Router(world)
        self.premerge = run['premerge']
        self.policy = run['policy']
        self.glyphs, self.issues = [], []
        self.events = []                  # dock / split (one per rest body, as Fleet.splits) / peel / mount / deliver
        self.parallel = bool(run.get('parallel_release', False))
        self.rel = {}                     # rest body id -> rel (parallel release), when the log does not carry it

    # ---- routing (the executor's Router; returns time and the edge path)
    def route(self, body, a, b, sig, drawbar=0.0, members=None, speed_f=1.0):
        if a == b:
            return 0.0, []
        bb = body() if callable(body) else body
        t_ref = self.r.time(bb, a, b, sig, drawbar, members, speed_f)
        T, path = self.r.search(bb, a, b, lambda k, s: self.r.edge_time(bb, self.w.edges[k], s, drawbar, members,
                                                                        speed_f, sig))
        if abs(T - t_ref) > EPS:
            self.issues.append(f'route time mismatch {a}->{b}: search {T} vs router {t_ref}')
        return T, path

    @staticmethod
    def units_of(body):
        return [Unit(u[0], u[1], list(u[2])) for u in body['units']]

    # ---- one job
    def rel_of(self, m):
        return m['rel'] if 'rel' in m else self.rel.get(m['id'], 0.0)

    def t0_of(self, rec):
        """The job's start, as in Fleet._finish / _coalitions: members free, and under parallel release a job that
        takes its member bodies whole waits for their latch release (rel)."""
        t0 = max(rec['t'], max(m['free'] for m in rec['members']))
        if self.parallel and sum(len(m['units']) for m in rec['members']) <= len(rec['used']):
            t0 = max(t0, max(self.rel_of(m) for m in rec['members']))
        return t0

    def job(self, j, rec):
        w = self.w
        task = w.tasks[rec['task']]
        t0 = self.t0_of(rec)
        mounts = {int(k): v for k, v in rec['mounts'].items()}
        used = list(rec['used'])
        allu = {u.id: u for m in rec['members'] for u in self.units_of(m)}
        units = [Unit(i, allu[i].key, allu[i].att + ([mounts[i]] if i in mounts else [])) for i in used]
        target = rec['t_end'] - t0
        if rec['kind'] == 'coalition':
            plan = self._coalition(rec, task, t0)
            shapes = [None]
        else:
            shapes = [rec['shape']] if rec.get('shape') else ['row', 'block']
            plan = None
            for shape in shapes:
                p = self._latched(rec, task, units, shape, mounts, t0)
                if p is not None and abs(p['total'] - target) <= EPS:
                    plan = p
                    break
        if plan is None or abs(plan['total'] - target) > EPS:
            got = None if plan is None else plan['total']
            self.issues.append(f'job {j} task {task.id} ({task.kind}, {rec["kind"]}) t={rec["t"]:.1f}: phases sum '
                               f'{got} != executor {target}')
            ids = [u.id for u in units]
            self.glyphs.append(dict(t0=t0, t1=rec['t_end'], units=ids, shape='row', at=('node', task.a),
                                    phase='unexplained', job=j, label='unexplained interval'))
            return
        for g in plan['glyphs']:
            g['job'] = j
            self.glyphs.append(g)
        self.events += [dict(e, job=j) for e in plan['events']]

    def _members_split(self, rec, used):
        return sum(len(m['units']) for m in rec['members']) > len(used)

    def _latched(self, rec, task, units, shape, mounts, t0):
        w, r = self.w, self.r
        used = {u.id for u in units}
        n = len(units)
        latched = rec['kind'] == 'latched'
        mem = rec['members']
        subs = [[u for u in self.units_of(m) if u.id in used] for m in mem]
        legs = []                                      # per member: list of (kind, args)

        def meet(m, sub):
            if not any(u.id in mounts for u in sub):
                T, p = self.route(lambda: compose(sub), m['node'], task.a, sig_exact(sub, 'row'))
                return T, [('drive', sub, p)]
            mod = [Unit(u.id, u.key, u.att + [mounts[u.id]]) if u.id in mounts else u for u in sub]
            T1, p1 = self.route(lambda: compose(sub), m['node'], w.depot, sig_exact(sub, 'row'))
            km = sum(u.id in mounts for u in sub)
            T2, p2 = self.route(lambda: compose(mod), w.depot, task.a, sig_exact(mod, 'row'))
            return T1 + T_MOUNT * km + T2, [('drive', sub, p1), ('mount', mod, T_MOUNT * km), ('drive', mod, p2)]
        direct = [meet(m, s) for m, s in zip(mem, subs)]
        t_meet = max(d[0] for d in direct)
        branch = ('direct', None)
        if self.premerge and len(mem) > 1 and latched and not mounts:
            for node in {m['node'] for m in mem}:
                gs = [self.route(lambda: compose(s), m['node'], node, sig_exact(s, 'row')) for m, s in zip(mem, subs)]
                gather = max(g[0] for g in gs)
                Td, pd = self.route(lambda: compose(units, shape), node, task.a, sig_exact(units, shape))
                if gather + Td < t_meet:
                    t_meet, branch = gather + Td, ('premerge', (node, gs, gather, Td, pd))
        if F.Fleet.MOUNT_PREMERGE and self.premerge and len(mem) > 1 and latched and mounts:
            gs = []
            for m, s in zip(mem, subs):
                T1, p1 = self.route(lambda: compose(s), m['node'], w.depot, sig_exact(s, 'row'))
                km = sum(u.id in mounts for u in s)
                gs.append((T1 + T_MOUNT * km, p1, km))
            gather = max(g[0] for g in gs)
            Td, pd = self.route(lambda: compose(units, shape), w.depot, task.a, sig_exact(units, shape))
            if gather + Td < t_meet:
                t_meet, branch = gather + Td, ('mountmerge', (w.depot, gs, gather, Td, pd))
        if not math.isfinite(t_meet):
            return None
        split_extra = self._members_split(rec, used)
        t_dock = (math.ceil(math.log2(len(mem))) * T_DOCK_NOM / P_DOCK) if (latched and len(mem) > 1) else 0.0
        t_rel = T_SPLIT if split_extra else 0.0
        work = self._work(task, units, shape, rec)
        if work is None:
            return None
        t_work, t_go, path_go, wlabel = work
        total = t_meet + t_dock + t_rel + t_work + t_go
        # ---- glyphs
        G, E = [], []
        ids = [u.id for u in units]
        t = t0
        if t_rel:
            for m, s in zip(mem, subs):
                G.append(dict(t0=t, t1=t + t_rel, units=[u.id for u in s], shape='row', at=('node', m['node']),
                              phase='release', label='split off rest'))
                E.append(dict(t=t, kind='peel', node=m['node']))
            t += t_rel

        def drive(sub, path, ts, shp='row', phase='travel', label=''):
            segs, c = [], ts
            for (u, v, k, sgn, te) in path:
                segs.append((u, v, c, c + te))
                c += te
            if segs:
                G.append(dict(t0=ts, t1=c, units=[x.id for x in sub], shape=shp, at=('path', segs), phase=phase,
                              label=label))
            return c
        if branch[0] == 'direct':
            for (Tm, lg), m, s in zip(direct, mem, subs):
                c, node = t, m['node']
                for kind, sub, arg in lg:
                    if kind == 'drive':
                        c = drive(sub, arg, c)
                        node = arg[-1][1] if arg else node
                    else:
                        G.append(dict(t0=c, t1=c + arg, units=[x.id for x in sub], shape='row', at=('node', w.depot),
                                      phase='mount', label='mount ' + '+'.join(sorted({mounts[x.id] for x in sub
                                                                                       if x.id in mounts}))))
                        E.append(dict(t=c, t1=c + arg, kind='mount', node=w.depot,
                                      uids={x.id: mounts[x.id] for x in sub if x.id in mounts}))
                        c += arg
                if c < t + t_meet - EPS:
                    G.append(dict(t0=c, t1=t + t_meet, units=[x.id for x in s], shape='row', at=('node', task.a),
                                  phase='wait', label='wait for partners'))
            t += t_meet
            dock_node = task.a
            if t_dock:
                G.append(dict(t0=t, t1=t + t_dock, units=ids, shape=shape, at=('node', dock_node), phase='dock',
                              label=f'dock {len(mem)}->1 ({t_dock:.0f} s)'))
                E.append(dict(t=t, t1=t + t_dock, kind='dock', node=dock_node, n=len(mem)))
                t += t_dock
        else:
            node, gs, gather, Td, pd = branch[1]
            for g, m, s in zip(gs, mem, subs):
                if branch[0] == 'premerge':
                    Tg, pg = g
                    c = drive(s, pg, t)
                else:
                    Tg, pg, km = g
                    c = drive(s, pg, t)
                    if km:
                        mod = [Unit(u.id, u.key, u.att + [mounts[u.id]]) if u.id in mounts else u for u in s]
                        G.append(dict(t0=c, t1=c + T_MOUNT * km, units=[x.id for x in mod], shape='row',
                                      at=('node', node), phase='mount',
                                      label='mount ' + '+'.join(sorted({mounts[x.id] for x in s if x.id in mounts}))))
                        E.append(dict(t=c, t1=c + T_MOUNT * km, kind='mount', node=node,
                                      uids={x.id: mounts[x.id] for x in s if x.id in mounts}))
                        c += T_MOUNT * km
                if c < t + gather - EPS:
                    G.append(dict(t0=c, t1=t + gather, units=[x.id for x in s], shape='row', at=('node', node),
                                  phase='wait', label='wait for partners'))
            t += gather
            G.append(dict(t0=t, t1=t + t_dock, units=ids, shape=shape, at=('node', node), phase='dock',
                          label=f'dock {len(mem)}->1 ({t_dock:.0f} s)'))
            E.append(dict(t=t, t1=t + t_dock, kind='dock', node=node, n=len(mem)))
            t += t_dock
            t = drive(units, pd, t, shape, 'drive', 'merged')
        if t_work:
            G.append(dict(t0=t, t1=t + t_work, units=ids, shape=shape, at=('node', task.a), phase='work',
                          label=wlabel))
            t += t_work
        t_end = drive(units, path_go, t, shape, 'carry', wlabel)
        if not path_go:
            t_end = t + t_go
        E.append(dict(t=t0 + total, kind='deliver', node=task.b, task=task.id, value=rec['value']))
        return dict(total=total, glyphs=G, events=E, branch=branch[0], shape=shape)

    def _work(self, task, units, shape, rec):
        """(t_work, t_go, path, label) as fleet._ecore computes them."""
        sig = sig_exact(units, shape)
        k = rec['items']
        if task.kind == 'move':
            if task.divisible:
                def bb():
                    b = compose(units, shape)
                    slots = list(b.cells)
                    for j in range(k):
                        b.items.append(Item(task.mass, slots[j % len(slots)], 0.15, task.length, task.width))
                    return b
                t_work = k * T_LOAD_TOTE * 2
                lab = f'{k} tote' + ('s' if k > 1 else '')
            else:
                b0 = compose(units, shape)
                b0.items.append(Item(task.mass, None, 0.15, task.length, task.width))
                bb = b0
                t_work = 2 * T_LOAD_RIGID
                lab = f'{task.mass:.0f} kg rigid'
            T, p = self.route(bb, task.a, task.b, sig + (('load', k, task.mass, task.length, task.width,
                                                          task.divisible),))
        elif task.kind == 'reach':
            t_work = 2 * task.height / 0.007 + T_GRASP

            def bb():
                b = compose(units, shape)
                b.items.append(Item(task.mass, None, 0.1))
                return b
            single = mech.lift_reach(compose(units, shape), task.mass)
            lab = (f'2-stage lifter stack {task.height:.2f} m' if single < task.height else f'lift {task.height:.2f} m')
            T, p = self.route(bb, task.a, task.b, sig + (('reach', task.mass * 2 / 2),))
        elif task.kind == 'inspect':
            return T_INSPECT, 0.0, [], 'inspect'
        elif task.kind == 'grasp':
            b0 = compose([u for u in units if 'arm' not in u.att] + [u for u in units if 'arm' in u.att], shape)
            b0.items.append(Item(task.mass, None, 0.1))
            t_work = 2 * T_GRASP
            lab = f'arm grasp {task.mass:.1f} kg @ {task.standoff:.2f} m'
            T, p = self.route(b0, task.a, task.b, sig + (('grasp', round(task.mass * 2) / 2),), 0.0, None, 1.0)
        elif task.kind == 'drag':
            db = MU_SLED * task.mass * mech.G
            if sum('gripper' in u.att for u in units) * 2 * MU_PAD * F_GRIP < db:
                return None
            t_work = T_HITCH
            lab = f'drag {task.mass:.0f} kg'
            T, p = self.route(compose(units, shape), task.a, task.b, sig + (('tow', round(db)),), db, None, 1.0)
        else:
            db = MU_SLED * task.mass * mech.G
            t_work = 30.0
            lab = f'tow sled {task.mass:.0f} kg'
            T, p = self.route(lambda: compose(units, shape), task.a, task.b, sig + (('tow', db),), drawbar=db)
        if not math.isfinite(T):
            return None
        return t_work, T, p, lab

    def _coalition(self, rec, task, t0):
        mem = rec['members']
        ga, gb = rec['groups']
        allu = {u.id: u for m in mem for u in self.units_of(m)}
        ua, ub = [allu[i] for i in ga], [allu[i] for i in gb]
        it = Item(task.mass, None, 0.15, task.length, task.width)
        flat = self.policy not in ('coalition', 'menu')
        if flat:
            m = len(ua)
            t_dock = math.ceil(math.log2(m)) * T_DOCK_NOM / P_DOCK if m > 1 else 0.0
            t_rel = T_SPLIT if sum(len(x['units']) for x in mem) > 2 * m else 0.0
        else:
            t_dock = t_rel = 0.0

        def trav(x, node):
            us = self.units_of(x)
            return self.route(lambda: compose(us, 'row'), x['node'], node, sig_exact(us, 'row'))
        direct = [trav(x, task.a) for x in mem]
        t_meet = max(d[0] for d in direct)
        branch = ('direct', None)
        if self.premerge and flat:
            for nd in {x['node'] for x in mem}:
                gs = [trav(x, nd) for x in mem]
                gather = max(g[0] for g in gs)
                rows = [self.route(compose(rr), nd, task.a, sig_exact(rr, 'row')) for rr in (ua, ub)]
                go = max(rw[0] for rw in rows)
                if gather + go < t_meet:
                    t_meet, branch = gather + go, ('premerge', (nd, gs, gather, rows, go))
        cb = coalition_body(ua, ub, it)
        sig = ('coal', sig_exact(ua, 'row'), sig_exact(ub, 'row'), task.mass, task.length, task.width)
        T_go, p_go = self.route(cb, task.a, task.b, sig, members=[compose(ua), compose(ub)], speed_f=FORM_SPEED)
        total = t_meet + t_dock + t_rel + T_FORM + 2 * T_LOAD_RIGID + T_go
        G, E = [], []
        t = t0
        used = set(ga) | set(gb)
        if t_rel:
            for x in mem:
                G.append(dict(t0=t, t1=t + t_rel, units=[u[0] for u in x['units'] if u[0] in used], shape='row',
                              at=('node', x['node']), phase='release', label='split off rest'))
                E.append(dict(t=t, kind='peel', node=x['node']))
            t += t_rel

        def drive(ids, path, ts, phase='travel', label=''):
            segs, c = [], ts
            for (u, v, k, sgn, te) in path:
                segs.append((u, v, c, c + te))
                c += te
            if segs:
                G.append(dict(t0=ts, t1=c, units=ids, shape='row', at=('path', segs), phase=phase, label=label))
            return c
        if branch[0] == 'direct':
            for (Tm, p), x in zip(direct, mem):
                ids = [u[0] for u in x['units'] if u[0] in used]
                c = drive(ids, p, t)
                if c < t + t_meet - EPS:
                    G.append(dict(t0=c, t1=t + t_meet, units=ids, shape='row', at=('node', task.a), phase='wait',
                                  label='wait for partner'))
            t += t_meet
            if t_dock:
                G.append(dict(t0=t, t1=t + t_dock, units=list(ga) + list(gb), shape='pair', at=('node', task.a),
                              phase='dock', label=f'dock 2 rows ({t_dock:.0f} s)'))
                E.append(dict(t=t, t1=t + t_dock, kind='dock', node=task.a, n=len(ga)))
                t += t_dock
        else:
            nd, gs, gather, rows, go = branch[1]
            for (Tg, p), x in zip(gs, mem):
                ids = [u[0] for u in x['units'] if u[0] in used]
                c = drive(ids, p, t)
                if c < t + gather - EPS:
                    G.append(dict(t0=c, t1=t + gather, units=ids, shape='row', at=('node', nd), phase='wait',
                                  label='wait for partner'))
            t += gather
            if t_dock:
                G.append(dict(t0=t, t1=t + t_dock, units=list(ga) + list(gb), shape='pair', at=('node', nd),
                              phase='dock', label=f'dock 2 rows ({t_dock:.0f} s)'))
                E.append(dict(t=t, t1=t + t_dock, kind='dock', node=nd, n=len(ga)))
                t += t_dock
            for (Tr, p), grp in zip(rows, (ga, gb)):
                c = drive(list(grp), p, t, 'drive', 'row')
                if c < t + go - EPS:
                    G.append(dict(t0=c, t1=t + go, units=list(grp), shape='row', at=('node', task.a), phase='wait',
                                  label='wait for partner'))
            t += go
        G.append(dict(t0=t, t1=t + T_FORM + 2 * T_LOAD_RIGID, units=list(ga) + list(gb), shape='pair',
                      at=('node', task.a), phase='work', label=f'coalition forms, loads {task.mass:.0f} kg'))
        t += T_FORM + 2 * T_LOAD_RIGID
        drive(list(ga) + list(gb), p_go, t, 'carry', f'coalition carry {task.mass:.0f} kg')
        for g in G:
            if g['units'] == list(ga) + list(gb):
                g['shape'] = 'pair'
                g['split_at'] = len(ga)
        E.append(dict(t=t0 + total, kind='deliver', node=task.b, task=task.id, value=rec['value']))
        return dict(total=total, glyphs=G, events=E, branch=branch[0], shape='pair')

    # ---- whole run
    def build(self):
        run = self.run
        H = self.w.horizon
        alive = {}                                   # body id -> (body dict, created t, idle from, release glyph)
        for b in run['init_bodies']:
            alive[b['id']] = (b, 0.0, 0.0, None)
        jobs = [e for e in run['replay'] if e['ev'] == 'job']
        for j, rec in enumerate(jobs):
            t0 = self.t0_of(rec)
            for m in rec['members']:
                b, tc, ti, gr = alive.pop(m['id'])
                if gr is not None and t0 < gr['t1'] - EPS:   # parallel release: a further peel before rel
                    gr['t1'] = max(gr['t0'], t0)
                if rec['t'] > ti + EPS:
                    self.glyphs.append(dict(t0=ti, t1=rec['t'], units=[u[0] for u in b['units']], shape='row',
                                            at=('node', b['node']), phase='idle', label='', job=None))
            self.job(j, rec)
            used = set(rec['used'])
            for a in rec['after']:
                ids = [u[0] for u in a['units']]
                if set(ids) <= used:                 # the job body (or a coalition row) at the destination
                    alive[a['id']] = (a, a['free'], a['free'], None)
                elif self.parallel:                  # rest idle at once; its latch release runs until rel
                    rel = a['rel'] if 'rel' in a else a['free'] + T_SPLIT
                    self.rel[a['id']] = rel
                    g = dict(t0=a['free'], t1=rel, units=ids, shape='row', at=('node', a['node']), phase='release',
                             label='split', job=j)
                    self.glyphs.append(g)
                    self.events.append(dict(t=a['free'], kind='split', node=a['node'], job=j))
                    alive[a['id']] = (a, a['free'], rel, g)
                else:                                # rest split off at its member's node (T_SPLIT release)
                    self.glyphs.append(dict(t0=rec['t'], t1=a['free'], units=ids, shape='row', at=('node', a['node']),
                                            phase='release', label='split', job=j))
                    self.events.append(dict(t=rec['t'], kind='split', node=a['node'], job=j))
                    alive[a['id']] = (a, rec['t'], a['free'], None)
        for bid, (b, tc, ti, gr) in alive.items():
            self.glyphs.append(dict(t0=ti, t1=H, units=[u[0] for u in b['units']], shape='row', at=('node', b['node']),
                                    phase='idle', label='', job=None))
        if any(e['ev'] != 'job' for e in run['replay']):
            self.issues.append('split_idle records present (lazy=False): not drawn')
        self.check_cover()
        self.check_continuity()
        return self

    def check_cover(self):
        """Every unit is in exactly one glyph at every time in [0, horizon]."""
        units = sorted({u[0] for b in self.run['init_bodies'] for u in b['units']})
        for uid in units:
            iv = sorted((g['t0'], g['t1']) for g in self.glyphs if uid in g['units'] and g['t1'] > g['t0'] + EPS)
            c = 0.0
            for a, b in iv:
                if abs(a - c) > 1e-5:
                    self.issues.append(f'unit {uid}: coverage gap/overlap at {c:.3f} vs {a:.3f}')
                c = max(c, b)
            if abs(c - self.w.horizon) > 1e-5:
                self.issues.append(f'unit {uid}: coverage ends at {c:.3f}')

    def check_continuity(self):
        """No teleporting: for every unit, each glyph starts at the node where its previous glyph ended (first / last
        node of a path; node glyphs at their node)."""
        def ends(g):
            if g['at'][0] == 'node':
                return g['at'][1], g['at'][1]
            segs = g['at'][1]
            return segs[0][0], segs[-1][1]
        units = sorted({u[0] for b in self.run['init_bodies'] for u in b['units']})
        for uid in units:
            gs = sorted((g for g in self.glyphs if uid in g['units'] and g['t1'] > g['t0'] + EPS),
                        key=lambda g: g['t0'])
            for g0, g1 in zip(gs, gs[1:]):
                if ends(g0)[1] != ends(g1)[0]:
                    self.issues.append(f'unit {uid}: jumps from node {ends(g0)[1]} to {ends(g1)[0]} at '
                                       f'{g1["t0"]:.1f} s ({g0["phase"]} -> {g1["phase"]})')

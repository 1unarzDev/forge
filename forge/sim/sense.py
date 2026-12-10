"""Visibility plug-in (D0023, critic F6): what the cameras and lidars of a body can see, by ray cast.

SENSORS  (parameters from catalogue v1; the pose convention is this file's and is stated here)
  core  : fixed front camera, 87 x 58 deg (the 58 deg and the 3 m range are ASSUMED equal to the V-sense camera; the
          catalogue gives 87 deg only).  Optical axis = module +x.  Lens at the top front edge of the cube
          (0.05, 0, 0.05): a camera at the centre of the front face would be covered by anything mated there, and
          the catalogue lets the core camera serve a front-mounted chain (ASSUMED position).
  cam   : V-sense camera, 87 x 58 deg to 3 m.  Optical axis = module +x (away from its port), lens on the front
          plate, image up = module +z.  On a vertical mast it looks up: it needs a bend joint or a hub side port to
          look sideways.
  lidar : 360 deg planar, 1 deg thick, to 12 m.  Spin axis = module +x, so on a vertical mast it scans horizontally.
  A sensor works when its module is on a live bus that has a controller (PowerModel.powered); without a power
  model, when its body holds a core.

VISIBLE  a point (with an optional outward normal) is seen by a sensor when it is within range, inside the field of
  view, at an incidence of at most `max_incidence_deg` (60, the F8 success criterion) and the straight ray from the
  lens to it meets no collision geometry first.  Rays ignore the sensor's own module only.

LATCH RULE (can_latch)  catalogue s2: 'a fiducial on every face and blank, read by the fixed core camera or a V-sense'.
  Each face and blank carries four tags at the middle of its edges (45 mm from the centre, on the rim outside the
  80 mm pad; ASSUMED layout).  A latch between port A and port B is allowed when
    (1) a working camera on the body of A sees at least `tags_needed` tag(s) of B, or one on the body of B sees
        A's.  The test is made at the PRE-DOCK STANDOFF: the watched face is placed `standoff` (0.10 m, ASSUMED: one
        lattice pitch) further out along the watching body's port normal, which is where visual servoing hands over
        to the mechanical capture (inside the 6 mm acceptance zone each face hides the other from any camera).  The
        two modules being joined do not occlude; every other part of both bodies and the environment does, as it
        stands.  A camera of a third body (`shared`) tests both faces where they are; or
    (2) `proprioceptive_loops` and both units already belong to one mated body (closing a loop: the relative pose is
        known from joint encoders; stated alternative), or
    (3) the pair is listed in `known` (a fixture with a surveyed pose, e.g. a rack cradle the body is registered to).
  Lidar does not read fiducials.

  D0062 rulings (sense-rule definitions, on by default):
    HELD PART   a part held in a gripper has no sensing of its own: for (1) the cameras of the HOLDER's body count as
        the cameras of the held part's side, and they need the same line of sight to the target's tags at the
        standoff.  `holder_of(d)`: a body holds another when two or more parts of one of its gripper modules touch
        it (both fingers; a gripper that merely leans on a part does not hold it).
    SURVEYED    racks and rail plates are surveyed infrastructure: a dock to one needs no fiducial sight, but the
        docking body (or the body holding the part being docked) still needs a working camera for its own pose; the
        powered path is the power model's own question.  Rail plate: a unit of a coreless assembly with a hub bolted to
        the world (Scene.fixed; the rule of forge.sim.power.rail_plates, what Depot.plate builds).  Racked part: a unit of a coreless free body that rests on fixture geometry,
        i.e. touches a world geom declared through env.Raw (forge.sim.assembly.depot builds its cradles that way;
        terrain objects of forge.sim.env are not fixtures) and is not held.  `surveyed=False` switches both off.

VIEWPOINT (coverage)  share of target patches seen by the body's sensors, for task family F8.

PLUG-IN INTERFACE:  s = SenseModel(power=p); s.attach(compiled); s.step(model, data) (stores `data`, no cost);
  s.can_latch(a, pa, b, pb); s.coverage(points, normals).  As a hook of forge.sim.episode.Episode: rebind / post."""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
import numpy as np
import mujoco

TAG_R = 0.045      # m, tag centre from the face centre


@dataclass(frozen=True)
class Sensor:
    uid: str
    kind: str          # 'camera' | 'lidar'
    pos: tuple         # lens in the module frame
    fov_h: float       # rad
    fov_v: float
    range: float


def _limits(type_):
    try:
        from forge.spec.catalog_v1 import CATALOG
        return {n: v for n, v, *_ in CATALOG.variant(type_).limits}
    except Exception:
        return {}


def patch_grid(centre, u, v, nu=5, nv=5):
    """nu x nv patch centres on the rectangle centre +- u +- v (u, v = half-edge vectors). Returns (points, normal)."""
    c, u, v = (np.asarray(x, float) for x in (centre, u, v))
    a = (np.arange(nu) + 0.5) / nu * 2 - 1
    b = (np.arange(nv) + 0.5) / nv * 2 - 1
    pts = np.array([c + x * u + y * v for x in a for y in b])
    n = np.cross(u, v)
    return pts, n / np.linalg.norm(n)


class SenseModel:
    def __init__(self, power=None, max_incidence_deg=60.0, tags_needed=1, proprioceptive_loops=True, shared=False,
                 known=(), standoff=0.10, surveyed=True, holder=True):
        """power: a PowerModel (sensors on a dead bus see nothing). shared: any working camera in the scene may
        serve a latch (radio-shared pose), not only those of the two bodies. known: {frozenset({(uid, port),
        (uid, port)}), ...} pairs that need no view."""
        self.power = power
        self.cos_inc = math.cos(math.radians(max_incidence_deg))
        self.tags_needed = tags_needed
        self.loops = proprioceptive_loops
        self.shared = shared
        self.standoff = standoff
        self.known = {frozenset(k) for k in known}
        self.surveyed, self.holder = bool(surveyed), bool(holder)      # D0062 rulings (module docstring)
        self.c = self.data = None
        self.why = ''
        self.rays = 0

    def identity(self):
        """The settings that change outcomes, for Episode.identity / Episode.hash (D0056 (3), SIME.md s5.3)."""
        return dict(cos_inc=float(self.cos_inc), tags_needed=self.tags_needed, loops=bool(self.loops), shared=bool(self.shared),
                    standoff=float(self.standoff), known=sorted(sorted(map(repr, k)) for k in self.known),
                    surveyed=self.surveyed, holder=self.holder, tag_r=TAG_R, powered=self.power is not None)

    # ------------------------------------------------------------------------------------------------ set-up
    def attach(self, c):
        self.c, m = c, c.model
        morph = c.scene.morph
        self.sensors = {}
        for u, t in morph.units.items():
            sp = c.spec(u)
            lim = _limits(sp.type)
            if sp.family == 'X-core' or sp.type == 'core':
                self.sensors[u] = Sensor(u, 'camera', (0.05, 0.0, 0.05), math.radians(lim.get('camera_fov_deg', 87.0)),
                                         math.radians(58.0), 3.0)
            elif sp.type == 'lidar':
                self.sensors[u] = Sensor(u, 'lidar', (sp.envelope[0] / 2 if sp.envelope else 0.03, 0.0, 0.0),
                                         math.radians(lim.get('fov_h_deg', 360.0)), math.radians(lim.get('fov_v_deg', 1.0)),
                                         lim.get('range', 12.0))
            elif sp.camera or sp.type == 'cam':
                self.sensors[u] = Sensor(u, 'camera', (sp.envelope[0] / 2 if sp.envelope else 0.03, 0.0, 0.0),
                                         math.radians(lim.get('fov_h_deg', 87.0)), math.radians(lim.get('fov_v_deg', 58.0)),
                                         lim.get('range', 3.0))
        self.body_of = {}
        for i, comp in enumerate(morph.components()):
            for u in comp:
                self.body_of[u] = i
        self.has_core = {i: False for i in set(self.body_of.values())}
        for u in morph.units:
            sp = c.spec(u)
            if sp.family == 'X-core' or sp.type == 'core':
                self.has_core[self.body_of[u]] = True
        # geoms of every unit (all its parts); geoms that take no part in collision never occlude
        self.unit_geoms = {u: set() for u in morph.units}
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            u = name.rsplit('/p', 1)[0]
            if u in self.unit_geoms:
                self.unit_geoms[u].add(g)
        self.ghost = {g for g in range(m.ngeom) if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0}
        # D0062: who can hold, and what is surveyed infrastructure
        self.geom_unit = {g: u for u, gs in self.unit_geoms.items() for g in gs}
        self.grippers = {u for u in morph.units if c.spec(u).family == 'G-grip'}
        comps = [set(comp) for comp in morph.components()]
        self.plates = set()
        for comp in comps:
            if (any(u in c.scene.fixed and str(morph.units[u]).startswith('hub') for u in comp)
                    and not any(self.has_core[self.body_of[u]] for u in comp)):
                self.plates |= comp
        names = set()
        for e in c.scene.env:
            w = getattr(e, 'world', None)
            if isinstance(w, str):
                names |= set(re.findall(r'<geom[^>]*\bname="([^"]+)"', w))
        self.fixture_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom(g).name in names}
        return self

    # ------------------------------------------------------------------------------------------------ D0062
    def _touch(self, d):
        """(body index -> {gripper uid -> set of its parts touching that body}, body indices resting on fixture geometry)."""
        m = self.c.model
        grip, rest = {}, set()
        for i in range(d.ncon):
            k = d.contact[i]
            if k.dist > 0:
                continue
            g1, g2 = int(k.geom1), int(k.geom2)
            for g, o in ((g1, g2), (g2, g1)):
                u = self.geom_unit.get(g)
                if u is None:
                    continue
                if o in self.fixture_geoms:
                    rest.add(self.body_of[u])
                uo = self.geom_unit.get(o)
                if uo in self.grippers and self.body_of[uo] != self.body_of[u]:
                    grip.setdefault(self.body_of[u], {}).setdefault(uo, set()).add(int(m.geom_bodyid[o]))
        return grip, rest

    def holder_of(self, d=None):
        """{held body index: holder body index}: two or more parts of one gripper module of the holder touch the body."""
        d = self.data if d is None else d
        out = {}
        if not self.holder or not self.grippers:
            return out
        for body, by in self._touch(d)[0].items():
            for g, parts in by.items():
                if len(parts) >= 2:
                    out[body] = self.body_of[g]
        return out

    def is_surveyed(self, uid, d=None):
        """'' or why the pose of this unit is known without a view: 'rail plate' | 'racked part'."""
        if not self.surveyed:
            return ''
        if uid in self.plates:
            return 'rail plate'
        d = self.data if d is None else d
        b = self.body_of[uid]
        if self.has_core[b] or not self.fixture_geoms:
            return ''
        if b in self._touch(d)[1] and b not in self.holder_of(d):
            return 'racked part'
        return ''

    def step(self, model, data):
        self.data = data
        return []

    def rebind(self, ep):                 # forge.sim.episode.Episode hook: recompiled scene
        self.attach(ep.c)
        self.data = ep.d

    def post(self, ep):
        self.data = ep.d

    # ------------------------------------------------------------------------------------------------ geometry
    def working(self, uid):
        if uid not in self.sensors:
            return False
        if self.power is not None:
            return self.power.powered(uid)
        return self.has_core[self.body_of[uid]]

    def pose(self, d, uid):
        """(lens position, 3x3 rotation whose columns are the module axes) of sensor `uid` in the world."""
        b = self.c.model.body(f'{uid}/p0').id
        R = d.xmat[b].reshape(3, 3)
        return d.xpos[b] + R @ np.array(self.sensors[uid].pos), R

    def _clear(self, d, p0, p1, skip):
        """True when the segment p0 -> p1 meets no collision geometry outside `skip` (a set of geom ids)."""
        m = self.c.model
        vec = p1 - p0
        L = float(np.linalg.norm(vec))
        if L < 1e-9:
            return True
        vec = vec / L
        gid = np.zeros(1, np.int32)
        start, done = p0.copy(), 0.0
        for _ in range(64):
            self.rays += 1
            t = mujoco.mj_ray(m, d, start, vec, None, 1, -1, gid)
            if t < 0 or done + t >= L - 2e-3:          # nothing, or the hit is the target surface itself
                return True
            if int(gid[0]) not in skip:
                return False
            done += t + 1e-5
            start = p0 + done * vec
        return False

    def visible(self, points, normals=None, sensors=None, exclude=(), radius=0.0, data=None):
        """(bool array [n_sensors, n_points], sensor uids of the rows); default sensors: every working one.
        normals: one outward normal or one per point (None = no incidence test). exclude: unit ids whose geometry
        does not occlude. radius: patch radius, used only for the thickness of a lidar's scan plane."""
        d = self.data if data is None else data
        pts = np.atleast_2d(np.asarray(points, float))
        nrm = None if normals is None else np.broadcast_to(np.asarray(normals, float), pts.shape)
        names = [s for s in self.sensors if self.working(s)] if sensors is None else list(sensors)
        out = np.zeros((len(names), len(pts)), bool)
        for i, u in enumerate(names):
            if not self.working(u):
                continue
            s = self.sensors[u]
            o, R = self.pose(d, u)
            skip = set(self.unit_geoms[u]) | self.ghost
            for x in exclude:
                skip |= self.unit_geoms.get(x, set())
            rel = (pts - o) @ R                       # points in the sensor (module) frame
            dist = np.linalg.norm(rel, axis=1)
            ok = (dist <= s.range) & (dist > 1e-6)
            if s.kind == 'camera':
                ok &= rel[:, 0] > 0
                ok &= np.abs(np.arctan2(rel[:, 1], rel[:, 0])) <= s.fov_h / 2
                ok &= np.abs(np.arctan2(rel[:, 2], rel[:, 0])) <= s.fov_v / 2
            else:                                     # planar scan about module x
                ok &= np.abs(rel[:, 0]) <= dist * math.tan(s.fov_v / 2) + radius
            if nrm is not None:
                ray = (pts - o) / np.maximum(dist, 1e-9)[:, None]
                ok &= -(ray * nrm).sum(1) >= self.cos_inc
            for j in np.where(ok)[0]:
                out[i, j] = self._clear(d, o, pts[j], skip)
        return out, names

    def coverage(self, points, normals=None, sensors=None, need=0.9, data=None):
        """Viewpoint read-out (F8): dict(frac = share of patches seen by at least one sensor, seen = bool per patch,
        by = {sensor uid: share}, ok = frac >= need)."""
        vis, names = self.visible(points, normals, sensors, data=data)
        seen = vis.any(0) if len(names) else np.zeros(len(np.atleast_2d(points)), bool)
        return dict(frac=float(seen.mean()), seen=seen, by={u: float(vis[i].mean()) for i, u in enumerate(names)},
                    ok=bool(seen.mean() >= need))

    # ------------------------------------------------------------------------------------------------ fiducials
    def tags(self, d, uid, port):
        """(4 x 3 tag centres in the world, outward normal) of the fiducial of a face or blank."""
        sid = self.c.model.site(f'{uid}:{port}').id
        R, p = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
        pts = np.array([p + TAG_R * R[:, 1], p - TAG_R * R[:, 1], p + TAG_R * R[:, 2], p - TAG_R * R[:, 2]])
        return pts, R[:, 0].copy()

    def face_seen_by(self, uid, port, sensors=None, exclude=(), data=None, shift=None):
        """Camera uids that see at least `tags_needed` tags of the face (moved by the vector `shift` if given)."""
        d = self.data if data is None else data
        cams = [s for s in (self.sensors if sensors is None else sensors)
                if self.sensors[s].kind == 'camera' and self.working(s)]
        if not cams:
            return []
        pts, n = self.tags(d, uid, port)
        if shift is not None:
            pts = pts + shift
        vis, _ = self.visible(pts, n, cams, exclude=exclude, data=d)
        return [u for i, u in enumerate(cams) if vis[i].sum() >= self.tags_needed]

    def can_latch(self, a, pa, b, pb, data=None):
        d = self.data if data is None else data
        assert d is not None, 'SenseModel.can_latch needs data: call step(model, data) first or pass data='
        if frozenset({(a, pa), (b, pb)}) in self.known:
            self.why = 'known pose'
            return True
        if self.loops and self.body_of[a] == self.body_of[b]:
            self.why = 'same body: pose from joint encoders'
            return True
        held = self.holder_of(d)                                  # D0062 (1): the holder's cameras serve the held part
        side = {u: {self.body_of[u]} | ({held[self.body_of[u]]} if self.body_of[u] in held else set()) for u in (a, b)}
        bodies = side[a] | side[b]
        cams = [u for u, s in self.sensors.items() if s.kind == 'camera' and self.working(u)
                and (self.shared or self.body_of[u] in bodies)]
        for u, o in ((a, b), (b, a)):                             # D0062 (2): surveyed infrastructure needs no view
            sv = self.is_surveyed(u, d)
            if sv:
                own = [s for s in cams if self.body_of[s] in side[o]]
                if own:
                    self.why = f'{u} is a {sv} (surveyed pose); own pose from {own[0]}'
                    return True
                self.why = f'{u} is a {sv} (surveyed pose), but the docking body has no working camera for its own pose'
                return False
        if not cams:
            self.why = 'no working camera on either body' + (' or its holder' if held else '')
            return False
        for (u, p), (o, po) in (((a, pa), (b, pb)), ((b, pb), (a, pa))):
            # face u:p watched from the body of the other unit o (and from the body that holds it), backed off along
            # o's port normal
            mine = [s for s in cams if self.body_of[s] in side[o]]
            back = self.standoff * self.tags(d, o, po)[1]
            seen = self.face_seen_by(u, p, mine, exclude=(a, b), data=d, shift=back) if mine else []
            other = [s for s in cams if self.body_of[s] not in bodies]
            seen += self.face_seen_by(u, p, other, exclude=(a, b), data=d) if other else []
            if seen:
                self.why = f'{u}:{p} seen by {seen[0]}' + (' (camera of the holder)' if self.body_of[seen[0]] != self.body_of[o]
                                                           and self.body_of[seen[0]] in side[o] else '')
                return True
        self.why = 'fiducials of neither face in view of ' + ','.join(cams)
        return False

    def can_release(self, a, b):
        return True

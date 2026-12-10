"""Procedural CAD from the same ModuleSpec objects the simulator compiles: one visual mesh per rigid part.

    .venv-cad/bin/python -m forge.sim.cad            # build123d (OCC): filleted bodies + F-100 face pads with hook bores
    .venv-scout/bin/python -m forge.sim.cad --trimesh # fallback without a CAD kernel: plain primitives

Output: forge/sim/assets/<type>_p<k>.stl in millimetres (the compiler loads them with scale 0.001) and
assets/manifest.json with volume / bounding box per part, so geometry consistency is checkable.
build123d is a build-time dependency only; simulation never imports it."""
from __future__ import annotations
import json, os, sys
import numpy as np
from .spec import catalog, ModuleSpec, SHRINK

ASSETS = os.path.join(os.path.dirname(__file__), 'assets')
MM = 1000.0


def _b123(spec: ModuleSpec, part: int):
    import build123d as bd
    rot = {'x': bd.Rot(0, 90, 0), 'y': bd.Rot(-90, 0, 0), 'z': bd.Rot(0, 0, 0)}
    solid = None
    for s in spec.shapes:
        if s.part != part:
            continue
        g = SHRINK * MM                               # visual solids fill the envelope the collision shapes are shrunk from
        if s.kind == 'box':
            o = bd.Box(*[2 * (x * MM + (g if x * MM > 9 else 0)) for x in s.size])
            r = min(4.0, 0.2 * min(o.bounding_box().size.X, o.bounding_box().size.Y, o.bounding_box().size.Z))
            o = bd.fillet(o.edges(), r) if r > 0.5 else o
        elif s.kind == 'cylinder':
            o = rot[s.axis] * bd.Cylinder(s.size[0] * MM, 2 * s.size[1] * MM + 2 * g)
            if s.size[0] * MM > 10:
                o = bd.fillet(o.edges(), min(3.0, 0.3 * s.size[1] * MM))
        elif s.kind == 'capsule':
            o = rot[s.axis] * bd.Cylinder(s.size[0] * MM + g, 2 * (s.size[1] + s.size[0]) * MM + 2 * g)
        else:
            o = bd.Sphere(s.size[0] * MM)
        o = bd.Pos(*[x * MM for x in s.pos]) * o
        solid = o if solid is None else solid + o
    for p in spec.ports:                               # F-100 face: 80 x 80 x 8 pad, four hook bores on a 56 mm square
        if p.part != part:
            continue
        n = np.array(p.out)
        ax = 'xyz'[int(np.argmax(np.abs(n)))]
        dims = [80.0, 80.0, 80.0]; dims['xyz'.index(ax)] = 8.0
        c = np.array(p.pos) * MM - n * 4.0
        pad = bd.Pos(*c) * bd.fillet(bd.Box(*dims).edges().filter_by(getattr(bd.Axis, ax.upper())), 6.0)
        for u in (-28.0, 28.0):
            for v in (-28.0, 28.0):
                off = [u, v]; q = [0.0, 0.0, 0.0]
                for i in range(3):
                    if i != 'xyz'.index(ax):
                        q[i] = off.pop(0)
                pad = pad - bd.Pos(*(c + np.array(q) + n * 2.5)) * (rot[ax] * bd.Cylinder(4.0, 5.0))
        solid = pad if solid is None else solid + pad
    return solid


def _tri(spec: ModuleSpec, part: int):
    import trimesh
    T = trimesh.transformations
    rot = {'x': T.rotation_matrix(np.pi / 2, [0, 1, 0]), 'y': T.rotation_matrix(-np.pi / 2, [1, 0, 0]), 'z': np.eye(4)}
    out = []
    for s in spec.shapes:
        if s.part != part:
            continue
        if s.kind == 'box':
            o = trimesh.creation.box(extents=[2 * x * MM for x in s.size])
        elif s.kind == 'cylinder':
            o = trimesh.creation.cylinder(s.size[0] * MM, 2 * s.size[1] * MM, sections=48); o.apply_transform(rot[s.axis])
        elif s.kind == 'capsule':
            o = trimesh.creation.capsule(2 * s.size[1] * MM, s.size[0] * MM); o.apply_transform(rot[s.axis])
        else:
            o = trimesh.creation.icosphere(radius=s.size[0] * MM)
        o.apply_translation(np.array(s.pos) * MM)
        out.append(o)
    for p in spec.ports:
        if p.part != part:
            continue
        n = np.array(p.out); i = int(np.argmax(np.abs(n)))
        dims = [80.0, 80.0, 80.0]; dims[i] = 8.0
        o = trimesh.creation.box(extents=dims); o.apply_translation(np.array(p.pos) * MM - n * 4.0)
        out.append(o)
    return trimesh.util.concatenate(out) if out else None


def generate(cat=None, backend='build123d', out=ASSETS):
    cat = cat or catalog()
    os.makedirs(out, exist_ok=True)
    man = {}
    for t, spec in cat.items():
        for k in range(spec.nparts):
            path = os.path.join(out, f'{t}_p{k}.stl')
            if backend == 'build123d':
                import build123d as bd
                solid = _b123(spec, k)
                if solid is None:
                    continue
                bd.export_stl(solid, path, tolerance=0.05, angular_tolerance=0.3)
                bb = solid.bounding_box()
                man[f'{t}_p{k}'] = dict(volume_cm3=solid.volume / 1e3, bbox_mm=[bb.size.X, bb.size.Y, bb.size.Z],
                                        mass_spec_kg=spec.part_mass(k), backend=backend)
            else:
                mesh = _tri(spec, k)
                if mesh is None:
                    continue
                mesh.export(path)
                man[f'{t}_p{k}'] = dict(volume_cm3=float(mesh.convex_hull.volume) / 1e3, bbox_mm=mesh.extents.tolist(),
                                        mass_spec_kg=spec.part_mass(k), backend=backend)
    json.dump(man, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
    return man


if __name__ == '__main__':
    import time
    t = time.time()
    man = generate(backend='trimesh' if '--trimesh' in sys.argv else 'build123d')
    print(f'{len(man)} part meshes in {time.time() - t:.1f} s -> {ASSETS}')

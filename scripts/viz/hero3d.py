"""3D hero stills from physically simulated MuJoCo runs (the reference twin of forge.crane_ac; headless EGL).

  MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/viz/hero3d.py gap step stack arm [--mp4 gap]

Every image is a rendered MuJoCo state of the scenarios used in the validation suite (forge/crane_ac/validate):
  gap    cap_check B3 set-up: catalogue-v2 Bm312 bases at 0.2 m/s (speed loop) over a trench of the width of seed 3's
         rubble-entry gap (0.169 m). One base (R6 limit 0.07 m) drops in; a latched row of 2 (R6 0.28 m) crosses.
  step   step_check set-up: Bm312 bases crawling at 0.1 m/s onto a 12.1 mm step (seed 3's detour step field) at
         dusty mu 0.45. MuJoCo: one base climbs 10.9 mm and fails at 12.1 mm; a row of 2 climbs 13.0 mm.
  stack  s3_stack (catalogue-v1 twin): an M-base carries a second M-base on an L-lin lifter and raises it the full
         100 mm stroke. v1 modules: the executor's v2 lifter (0.30 m scissor stroke, R11b) has no MuJoCo model.
  arm    s4_arm (catalogue-v1 twin): a 2-joint arm with a 2 kg payload on two M-bases latched side by side, held at
         reach; then the same arm pose on one base (it tips; the merged body holds). v1 modules.
Outputs: results/viz/hero_<scene>.png (+ hero_<scene>.mp4 with --mp4) and results/viz/hero3d.json (outcomes).
"""
import argparse
import json
import math
import os
import subprocess
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco                                                          # noqa: E402
import numpy as np                                                     # noqa: E402

from forge.crane_ac import params as P                                 # noqa: E402
from forge.crane_ac import v2                                          # noqa: E402
from forge.crane_ac.validate import cap_check as CC                    # noqa: E402
from forge.crane_ac.validate import common as C                        # noqa: E402
from forge.crane_ac.validate import step_check as SC                   # noqa: E402
from forge.spec.catalog_v2 import BASES                                # noqa: E402

OUT = 'results/viz'
FFMPEG = '/usr/bin/ffmpeg'
B = BASES['Bm312']
R_W = B.wheel.radius
BM312_RGB = (0x5f / 255, 0xa8 / 255, 0xa0 / 255)      # replay.py BASE_COL['Bm312'] (mid mecanum)
LOOK = """<asset><texture name="vz_sky" type="skybox" builtin="gradient" rgb1=".96 .97 .99" rgb2=".72 .77 .84"
 width="256" height="256"/><texture name="vz_grid" type="2d" builtin="checker" rgb1=".84 .82 .78" rgb2=".76 .74 .70"
 width="512" height="512"/><material name="vz_floor" texture="vz_grid" texrepeat="10 10" texuniform="true"/></asset>
<worldbody><light pos="0.6 -1.2 2.5" dir="-0.2 0.4 -1" diffuse=".55 .55 .55" castshadow="true"/></worldbody>"""


class look:
    """Visual-only additions to the MuJoCo model (skybox, floor texture, one light): no effect on the dynamics."""

    def __init__(self, extra=''):
        self.extra = extra

    def __enter__(self):
        from forge.crane_ac import mjcf
        self.mjcf, self.orig = mjcf, mjcf.build

        def build(*a, **k):
            k['extra_xml'] = k.get('extra_xml', '') + LOOK + (f'<worldbody>{self.extra}</worldbody>' if self.extra
                                                              else '')
            return self.orig(*a, **k)
        mjcf.build = build
        return self

    def __exit__(self, *e):
        self.mjcf.build = self.orig


MOD_COL = [(0.23, 0.51, 0.77, 1), (0.37, 0.66, 0.63, 1), (0.85, 0.47, 0.23, 1), (0.54, 0.42, 0.75, 1)]


class Cam:
    """Offscreen renderer with a fixed free camera; colours chassis geoms per module, floor neutral."""

    def __init__(self, mj, size=(960, 640), lookat=(0, 0, 0.1), distance=1.4, azimuth=135, elevation=-22,
                 base_rgb=None):
        self.m, self.d = mj.model, mj.data
        self.base_rgb = base_rgb        # one colour for every chassis (the replay's colour for that base type)
        self.m.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
        self.m.vis.headlight.diffuse[:] = (0.6, 0.6, 0.6)
        self.m.vis.quality.shadowsize = 4096
        self.m.vis.map.znear = 0.02 / max(self.m.stat.extent, 1e-6)      # near plane ~2 cm (large terrain boxes)
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, size[0])
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, size[1])
        self.r = mujoco.Renderer(self.m, size[1], size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.opt = mujoco.MjvOption()
        self.paint()

    def paint(self):
        m = self.m
        mods = []
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ''
            if m.geom_bodyid[g] == 0 and not (nm.startswith('ground') or nm == 'floor'):
                continue                                   # visual-only scenery keeps its own colour
            if nm.startswith('ground') or nm == 'floor':
                m.geom_rgba[g] = (0.86, 0.9, 1.0, 1) if nm == 'ground_b' else (1, 1, 1, 1)
                mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, 'vz_floor')
                if mid >= 0:
                    m.geom_matid[g] = mid
                continue
            mod = bn.split('/')[0] if '/' in bn else bn.split('_')[0]
            if mod not in mods:
                mods.append(mod)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and self.base_rgb is not None:
                f = 1.0 if mods.index(mod) % 2 == 0 else 0.82          # alternate shade so the seams read
                m.geom_rgba[g] = tuple(min(1.0, c * f) for c in self.base_rgb) + (1,)
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                m.geom_rgba[g] = MOD_COL[mods.index(mod) % len(MOD_COL)]
            else:
                m.geom_rgba[g] = (0.15, 0.15, 0.17, 1)

    def shot(self):
        self.r.update_scene(self.d, self.cam, self.opt)
        return self.r.render().copy()


def run_capture(tw, T, ctrl, cam_kw, every_s=1 / 25, grav=None):
    cam = Cam(tw.mj, **cam_kw)
    frames, times = [], []
    k_every = max(1, int(round(every_s / tw.dt)))
    tw.tilts = []

    def post(t_, t, k):
        if k % k_every == 0:
            frames.append(cam.shot())
            times.append(t)
            q = tw.mj_q()
            tw.tilts.append((float(np.degrees(C.tilt_of(q[None, 3:7]))[0]), float(q[2])))
    tw.run(T, ctrl, grav=grav, every=10 ** 9, engines=('mujoco',), post=post)
    return frames, times


def label(img, lines, color=(20, 20, 20)):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype('/usr/share/fonts/noto/NotoSans-Bold.ttf', 24)
        f2 = ImageFont.truetype('/usr/share/fonts/noto/NotoSans-Regular.ttf', 19)
    except OSError:
        f = f2 = ImageFont.load_default()
    y = 10
    for i, s in enumerate(lines):
        dr.rectangle([8, y - 2, 8 + dr.textlength(s, font=f if i == 0 else f2) + 8, y + (26 if i == 0 else 21)],
                     fill=(255, 255, 255))
        dr.text((12, y), s, fill=color, font=f if i == 0 else f2)
        y += 30 if i == 0 else 24
    return np.asarray(im)


def caption(img, text):
    from PIL import Image, ImageDraw, ImageFont
    h = 34
    out = np.full((img.shape[0] + h, img.shape[1], 3), 251, np.uint8)
    out[:img.shape[0]] = img
    im = Image.fromarray(out)
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype('/usr/share/fonts/noto/NotoSans-Regular.ttf', 16)
    except OSError:
        f = ImageFont.load_default()
    dr.text((10, img.shape[0] + 8), text, fill=(60, 60, 60), font=f)
    return np.asarray(im)


def save(img, path):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img).save(path)


def mp4(frames, path, fps=25):
    frames = iter(frames)                 # streamed: a generator keeps memory flat (shared machine)
    first = next(frames)
    h, w = first.shape[:2]
    h, w = h - h % 2, w - w % 2
    p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                          '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', path],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(first[:h, :w]).tobytes())
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f[:h, :w]).tobytes())
    p.stdin.close()
    p.wait()


# ------------------------------------------------------------------------------------------------ scenes
GAP = 0.169                      # rubble-entry gap of the replay seed (--seed sets it from generate_v2(seed, ...))
SEED = 3
GAP_X0 = 0.5


def gap_scene(n):
    x_front = (n - 1) * B.pitch + B.wx
    asm = v2.row(n, 'Bm312', x0=GAP_X0 - 0.10 - x_front)
    bottom = (f'<geom type="box" size="{GAP / 2} 20 0.005" pos="{GAP_X0 + GAP / 2} 0 -0.5" contype="0" '
              'conaffinity="0" rgba=".09 .09 .09 1"/>')        # visual only: the trench floor colour (open in physics)
    with look(bottom):
        tw = CC.twin(asm, gap=(GAP_X0, GAP_X0 + GAP))
    wl = v2.wheel_links(tw.comp)
    nb = len(tw.comp.links)
    T = (0.10 + GAP + (n - 1) * B.pitch + 2 * B.wx + 0.10) / CC.GAP_V + 1.5

    def ctrl(t):
        r = np.zeros(nb)
        r[wl] = CC.GAP_V / R_W * min(1.0, max(0.0, (t - 0.1) / 0.5))
        return r
    # low, close, nearly side-on: the trench shows as a cut in the floor and the base's nose-down pitch is visible
    cam_kw = dict(lookat=(GAP_X0 + GAP / 2 - 0.05, 0, 0.03), distance=1.0, azimuth=90, elevation=-14,
                  base_rgb=BM312_RGB)
    frames, times = run_capture(tw, T, ctrl, cam_kw)
    w = v2.wheel_xy(tw.comp, tw.mj_q())
    crossed = bool(w[:, 0].min() > GAP_X0 + GAP + 0.02)
    sunk = float(-w[:, 2].min() + R_W) if (w[:, 2].min() < R_W / 2) else 0.0
    return frames, times, dict(n=n, gap_m=GAP, crossed=crossed, min_wheel_z=float(w[:, 2].min()),
                               dropped=bool(w[:, 2].min() < R_W / 2)), tw.tilts


STEP_H, STEP_MU = 0.0121, 0.45   # detour step field of the replay seed (--seed sets STEP_H), dusty


def step_scene(n):
    x_front = (n - 1) * B.pitch + B.wx
    asm = v2.row(n, 'Bm312', mu=STEP_MU, x0=SC.X_STEP - 0.05 - R_W - x_front)
    with look():
        tw = SC.twin_step(asm, STEP_H)
    wl = v2.wheel_links(tw.comp)
    nb = len(tw.comp.links)
    T = (0.05 + R_W + (n - 1) * B.pitch + 2 * B.wx + R_W + 0.10) / SC.V + 2.0

    def ctrl(t):
        r = np.zeros(nb)
        r[wl] = SC.V / R_W * min(1.0, max(0.0, (t - 0.1) / 0.5))
        return r
    cam_kw = dict(lookat=(SC.X_STEP + 0.05, 0, 0.03), distance=0.75, azimuth=62, elevation=-7, base_rgb=BM312_RGB)
    frames, times = run_capture(tw, T, ctrl, cam_kw)
    w = v2.wheel_xy(tw.comp, tw.mj_q())
    ok = bool((w[:, 0] > SC.X_STEP + R_W).all() and (w[:, 2] > STEP_H + R_W / 2).all())
    return frames, times, dict(n=n, step_mm=STEP_H * 1e3, mu=STEP_MU, climbed=ok)


def stack_scene():
    from forge.crane_ac.validate import s3_stack as S3
    with look():
        tw = C.Twin(S3.make_stack())
    nb = len(tw.comp.links)
    li = tw.link['L/rod']

    def ctrl(t):
        row = np.zeros(nb)
        row[li] = P.LIN_V0 if S3.T_SETTLE <= t < S3.T_SETTLE + S3.T_RAISE else 0.0
        return row
    cam_kw = dict(lookat=(0, 0, 0.25), distance=1.3, azimuth=135, elevation=-12)
    frames, times = run_capture(tw, S3.T_SETTLE + S3.T_RAISE, ctrl, cam_kw, every_s=0.4)
    qa = tw.comp.arrays['qadr'][0, li]
    return frames, times, dict(lift_mm=float(1e3 * tw.mj_q()[qa]), stroke_mm=P.LIN_STROKE * 1e3)


def arm_scene(pose=None):
    from forge.crane_ac.validate import s4_arm as S4
    pose = pose or S4.POSE_HOLD
    with look():
        tw = C.Twin(S4.make(*pose))
    nb = len(tw.comp.links)
    cam_kw = dict(lookat=(0.15, -0.1, 0.25), distance=1.5, azimuth=200, elevation=-15)
    frames, times = run_capture(tw, 2.0, lambda t: np.zeros(nb), cam_kw, every_s=0.5)
    q = tw.mj_q()
    tilt = float(np.degrees(C.tilt_of(q[None, 3:7]))[0])
    return frames, times, dict(pose=list(pose), tilt_deg=tilt)


def side_by_side(a, b):
    h = min(a.shape[0], b.shape[0])
    sep = np.full((h, 6, 3), 251, np.uint8)
    return np.concatenate([a[:h], sep, b[:h]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--mp4', default='')
    ap.add_argument('--seed', type=int, default=None, help='take gap / step sizes from this dev seed')
    a = ap.parse_args()
    res = {}
    fn = os.path.join(OUT, 'hero3d.json')
    if os.path.exists(fn):
        res = json.load(open(fn))
    if a.seed is not None:
        from forge.mission.world import generate_v2
        global GAP, STEP_H, SEED
        w = generate_v2(a.seed, n_bases=8, load=4, scale=3)
        SEED = a.seed
        GAP = round(next(e.gap for e in w.edges if {e.a, e.b} == {13, 14}), 3)       # ramp top - rubble 1
        STEP_H = round(next(e.step for e in w.edges if {e.a, e.b} == {13, 17}), 4)   # ramp top - detour
        print('seed', SEED, 'gap', GAP, 'step', STEP_H)
    os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)
    if 'gap' in a.scenes:
        runs = []                     # rows of 1, 2, ... bases until one crosses
        for n in range(1, 5):
            runs.append((n,) + gap_scene(n))
            print('gap', runs[-1][3], flush=True)
            if runs[-1][3]['crossed']:
                break
        res['gap'] = [r[3] for r in runs]
        res['gap_seed'] = SEED
        picks = []
        for n, f, t, r, tl in runs:
            if n == 1 or not r['crossed']:
                # falls: the first frame where the pitch reaches 25 deg (or 80 % of its max)
                tmax = max(x for x, z in tl)
                i = next(i for i, (x, z) in enumerate(tl) if x >= min(25.0, 0.8 * tmax))
            else:
                # crosses: the frame where the row's middle is over the gap
                L = (n - 1) * B.pitch + 2 * B.wx
                i = int(np.argmin(np.abs(np.array(t) - ((0.10 + L / 2 + GAP / 2) / CC.GAP_V + 0.35))))
            picks.append(i)
            what = 'crosses' if r['crossed'] else ('drops in' if r['dropped'] else 'fails')
            name = '1 base' if n == 1 else f'{n} bases latched (row)'
            save(f[i], os.path.join(OUT, 'raw', f'gap_{n}.png'))
            r['frame_t'] = round(t[i], 2)
            r['label'] = f'{name}: {what}'
        panels = [label(f[i], [r['label'], f'gap {GAP * 100:.1f} cm, t = {t[i]:.1f} s'])
                  for (n, f, t, r, tl), i in zip(runs, picks)]
        img = panels[0]
        for pnl in panels[1:]:
            img = side_by_side(img, pnl)
        save(caption(img, f'MuJoCo, catalogue-v2 Bm312 bases, 0.2 m/s speed loop. Trench = seed {SEED} rubble-entry '
                     'gap. Limits (cap_check B3, MuJoCo): 1 base 0.07 m, row of 2 0.275 m, row of 3 0.37 m.'),
             os.path.join(OUT, 'hero_gap.png'))
        if 'gap' in a.mp4:
            k = min(len(r[1]) for r in runs)

            def gen():
                for j in range(k):
                    im = label(runs[0][1][j], [runs[0][3]['label']])
                    for n, f, t, r, tl in runs[1:]:
                        im = side_by_side(im, label(f[j], [r['label']]))
                    yield caption(im, f'MuJoCo, t = {runs[0][2][j]:.1f} s (real time)')
            mp4(gen(), os.path.join(OUT, 'hero_gap.mp4'))
        del runs
    if 'step' in a.scenes:
        f1, t1, r1 = step_scene(1)
        f2, t2, r2 = step_scene(2)
        res['step'] = [r1, r2]
        res['step_seed'] = SEED
        print('step', r1, r2, flush=True)
        k = min(len(f1), len(f2))
        i = int(k * 0.5)
        r1['label'] = '1 base: ' + ('climbs' if r1['climbed'] else 'stalls')
        r2['label'] = '2 bases latched: ' + ('climb' if r2['climbed'] else 'stall')
        L = label(f1[i], [r1['label'], f'step {STEP_H * 1e3:.1f} mm, dusty, t = {t1[i]:.1f} s'])
        R = label(f2[i], [r2['label'], f'step {STEP_H * 1e3:.1f} mm, dusty, t = {t1[i]:.1f} s'])
        save(caption(side_by_side(L, R), f'MuJoCo, Bm312 bases at 0.1 m/s, mu {STEP_MU}. Step = seed {SEED} detour '
                     'step field. MuJoCo limits (step_check): 1 base 10.9 mm, row of 2 13.0 mm.'),
             os.path.join(OUT, 'hero_step.png'))
        save(f1[i], os.path.join(OUT, 'raw', 'step_1.png'))
        save(f2[i], os.path.join(OUT, 'raw', 'step_2.png'))
        if 'step' in a.mp4:
            mp4((caption(side_by_side(label(x, [r1['label']]), label(y, [r2['label']])),
                         f'MuJoCo, t = {t:.1f} s (real time)') for x, y, t in zip(f1[:k], f2[:k], t1[:k])),
                os.path.join(OUT, 'hero_step.mp4'))
    if 'stack' in a.scenes:
        f, t, r = stack_scene()
        res['stack'] = r
        print('stack', r, flush=True)
        img = side_by_side(label(f[1], ['lifter stack: start']), label(f[-1], [f'raised {r["lift_mm"]:.0f} mm']))
        save(caption(img, 'MuJoCo, catalogue-v1 twin (s3_stack): M-base + L-lin lifter carrying a second M-base. '
                     'v1 modules (100 mm stroke), not the v2 0.30 m lifter.'), os.path.join(OUT, 'hero_stack.png'))
    if 'arm' in a.scenes:
        f, t, r = arm_scene()
        res['arm'] = r
        print('arm', r, flush=True)
        img = label(f[-1], ['arm at reach on a merged body', f'2 kg payload, base tilt {r["tilt_deg"]:.1f} deg'])
        save(caption(img, 'MuJoCo, catalogue-v1 twin (s4_arm): 2-joint arm, 2 M-bases latched side by side. '
                     'v1 modules.'), os.path.join(OUT, 'hero_arm.png'))
    json.dump(res, open(fn, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())

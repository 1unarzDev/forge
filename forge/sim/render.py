"""Headless PNG renders an agent can open. MUJOCO_GL=egl must be set before mujoco is imported (done here if unset)."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco


def frame(model, data, path=None, lookat=(0, 0, 0.2), distance=1.6, azimuth=120, elevation=-20, size=(640, 480),
          camera=None, groups=None):
    r = mujoco.Renderer(model, size[1], size[0])
    opt = mujoco.MjvOption()
    if groups is not None:
        opt.geomgroup[:] = 0
        for g in groups:
            opt.geomgroup[g] = 1
    if camera is None:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat; cam.distance = distance; cam.azimuth = azimuth; cam.elevation = elevation
    else:
        cam = camera
    r.update_scene(data, cam, opt)
    img = r.render().copy()
    r.close()
    if path:
        from PIL import Image
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(img).save(path)
    return img


def strip(images, path):
    from PIL import Image
    img = np.concatenate(images, 1)
    Image.fromarray(img).save(path)
    return img

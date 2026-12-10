"""Label controllers are specified on catalogue v1 (as the task families are)."""
import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['FORGE_CATALOG'] = 'v1'

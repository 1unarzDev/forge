"""tests/tasks run on catalogue v1 (the task spec is written on v1) and keep the sealed-access log out of the repo."""
import os
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['FORGE_CATALOG'] = 'v1'
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import pytest


@pytest.fixture(autouse=True)
def _sealed_log(tmp_path, monkeypatch):
    monkeypatch.setenv('FORGE_SEALED_LOG', str(tmp_path / 'sealed_access.jsonl'))
    yield

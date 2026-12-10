"""Persistent mechanics cache across processes. Keyed by a hash of every source file that can change a capability
number (catalogue, capability layer, executor constants, world surfaces), so a model change invalidates it."""
import hashlib
import os
import pickle

from forge.exec import fleet

SRC = ('forge/spec/catalog_v1.py', 'forge/spec/catalog_v2.py', 'forge/cap/body.py', 'forge/cap/mech.py',
       'forge/exec/fleet.py', 'forge/mission/world.py')
KNOBS = ('CONNECTOR', 'FACE_LOAD_FRAC', 'K_GAP', 'A_BRAKE', 'TIP_MARGIN', 'V_OPS', 'CLEAR', 'OVERHANG')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _path():
    h = hashlib.sha1()
    for f in SRC:
        with open(os.path.join(ROOT, f), 'rb') as fh:
            h.update(fh.read())
    from forge.cap import mech                      # runtime knobs swept by the benches are part of the key
    h.update(repr(tuple(getattr(mech, k, None) for k in KNOBS)).encode())
    return os.path.join(ROOT, 'results', '.cache', f'mech-{h.hexdigest()[:12]}.pkl')


def load():
    p = _path()
    if os.path.exists(p):
        with open(p, 'rb') as f:
            d = pickle.load(f)
        fleet.EDGE_CAP.update(d['edge']); fleet.REACH.update(d['reach']); fleet.TOTES.update(d['totes'])


def save():
    p = _path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        pickle.dump(dict(edge=fleet.EDGE_CAP, reach=fleet.REACH, totes=fleet.TOTES), f)

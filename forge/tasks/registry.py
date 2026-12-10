"""Family registry: id -> Family (ranges, builder, reference controllers and the reference feasible / must-fail pairs)."""
from __future__ import annotations
from dataclasses import dataclass, field
import importlib

MODULES = dict(F1='f01_shelf', F2='f02_aperture', F3='f03_relocate', F4='f04_grasp', F5='f05_terrain', F6='f06_mechanism',
               F7='f07_lift', F8='f08_viewpoint', F10='f10_insert', F11='f11_upend', F12='f12_hoist', F13='f13_shuttle')
ORDER = list(MODULES)


@dataclass
class Ref:
    """One reference run: an instance (hand-set parameters in an open region), a body and a scripted controller."""
    label: str
    kind: str                    # 'feasible' | 'must_fail' | 'probe' (outcome recorded, no expectation)
    params: dict
    body: str
    subtype: str | None = None
    controller: str = 'default'
    why: str = ''
    tier: str | None = None
    kw: dict = field(default_factory=dict)


@dataclass
class Family:
    id: str
    name: str
    group: str
    horizon: object              # seconds, or {subtype: seconds}
    subtypes: tuple
    ranges: object               # f(subtype) -> {param: range spec} (splits.draw)
    build: object                # f(inst, body, tier=None, **kw) -> Task
    controllers: dict
    refs: list
    tier: str = 'T1'
    guards_doc: str = ''
    notes: str = ''
    sealed_note: str = ''

    def T_h(self, subtype=None):
        return self.horizon[subtype] if isinstance(self.horizon, dict) else self.horizon

    def draw_subtype(self, rng):
        return self.subtypes[int(rng.integers(len(self.subtypes)))] if self.subtypes else None


_REG = {}


def register(fam):
    _REG[fam.id] = fam
    return fam


def get(fid):
    if fid not in _REG:
        importlib.import_module(f'forge.tasks.{MODULES[fid]}')
    return _REG[fid]


def all_families():
    return [get(f) for f in ORDER]

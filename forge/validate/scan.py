"""Static scan for the three things a rollout must not do outside sanctioned code: write applied forces
(qfrc_applied / xfrc_applied), write model settings after compilation, and write the constraint rows of a step
(any `efc_` array of MjData: reference acceleration, Jacobian, regularisation; D0064 condition 1)."""
from __future__ import annotations
import os
import re

# an optional subscript with balanced brackets (two levels), then an assignment operator.  The S2 pattern took any
# text up to the LAST ']' of the line as the subscript, so a read such as `x[int(m.body_rootid[b])] = ...` counted as a
# write to the model (two false positives in forge/sim/assembly/sim.py and forge/tasks/guards.py, S3E).
_SUB = r'(?:\[(?:[^\[\]\n]|\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\])*\])'
ASSIGN = _SUB + r'*\s*(?:\+=|-=|\*=|/=|=(?!=))'
PATTERNS = {
    'qfrc_applied': re.compile(r'\bqfrc_applied\b' + ASSIGN),
    'xfrc_applied': re.compile(r'\bxfrc_applied\b' + ASSIGN),
    'model.opt': re.compile(r'\.opt\.\w+' + ASSIGN),
    'model array': re.compile(r'(?:\b(?:m|M|model|self\.m|\w+\.model)\.(?:geom|body|jnt|dof|actuator|eq|site|pair)_\w+'
                              r'|\bgetattr\(\s*(?:m|M|model|(?:\w+\.)+(?:m|model))\s*,[^()\n]*\))' + ASSIGN),
    'efc row': re.compile(r'\.efc_\w+' + ASSIGN + r'|\b(?:np\.)?(?:copyto|put|place|putmask)\(\s*[\w.]*\.efc_\w+'),
}
# file (relative, posix) -> kinds it may write, with the reason
SANCTIONED = {
    'forge/sim/connector.py': ({'xfrc_applied'}, 'Latch draw-in wrench, equal and opposite at the port, capped'),
    'forge/sim/control.py': ({'xfrc_applied'}, 'SkidDrive thrust (rejected track model, S0 only)'),
    'forge/sim/episode.py': ({'model array', 'xfrc_applied', 'efc row'}, 'Episode.latch takes a carried latch wrench out after a recompile (AS2 #4); Overrides: journalled, reversible, fingerprinted overrides of actuator '
                             'force/ctrl ranges, gains and contact enable; the only run-time model writes (S3E); Episode._convective completes efc_aref of contact '
                             'friction rows with the velocity-product term, after the ledger check of the mid slot (T13b, D0074)'),
    'forge/sim/grasp.py': ({'efc row'}, 'PadStiction.mid completes efc_aref of the two friction rows of a gripper pad contact with the velocity-product '
                           'term (SIM-C, D0064); the episode ledger checks at run time that nothing else in the constraint rows moved'),
    'forge/sim/stiction.py': ({'xfrc_applied', 'qfrc_applied'}, 'XfrcSource and JointStiction joint-space term (JointStiction, and PadStiction in grasp.py through it): presliding '
                              'spring to a dragged anchor, an equal and opposite pair clamped inside the friction limit of the '
                              'joint / pad; mirrored in `_x` so the audit can subtract it (S3)'),
    'forge/sim/topology.py': ({'model array', 'xfrc_applied'}, 'WeldPool retargets eq_obj1id/eq_obj2id of its own slots; '
                              'transfer() copies the external wrenches already applied onto the recompiled model (S2)'),
}


def scan_file(path):
    hits = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            code = line.split('#', 1)[0]
            for kind, rx in PATTERNS.items():
                if rx.search(code):
                    hits.append(dict(line=n, kind=kind, text=line.strip()[:160]))
    return hits


# Skipped by default: validation harnesses, which build their own reference scenes and may set model options or apply
# forces on purpose -- forge/validate, and forge/crane_ac/validate (the CRANE engine's MuJoCo reference scenes).
SKIP = ('forge/validate', 'forge/crane_ac/validate')


def scan_tree(root, sub='forge', skip=SKIP, sanctioned=SANCTIONED):
    """Returns (violations, sanctioned_hits): lists of dict(file, line, kind, text)."""
    bad, ok = [], []
    for dp, dn, fn in os.walk(os.path.join(root, sub)):
        dn[:] = [x for x in dn if x != '__pycache__']
        for f in sorted(fn):
            if not f.endswith('.py'):
                continue
            rel = os.path.relpath(os.path.join(dp, f), root).replace(os.sep, '/')
            if any(rel.startswith(s) for s in skip):
                continue
            for h in scan_file(os.path.join(dp, f)):
                h['file'] = rel
                (ok if h['kind'] in sanctioned.get(rel, (set(),))[0] else bad).append(h)
    return bad, ok

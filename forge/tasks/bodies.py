"""Reference bodies of the task families, by name (T0 s0): B2c = core + E pack + 2 wheels + caster, B4 = core +
E pack + hollow hub + 4 wheels, BT = core + E pack + 2 tracks.  A name is a base followed by options joined by '+':

  bal            ballast hub on the pack's top face (T0: 'ballast hub behind', +2.98 kg)
  omni           omni wheels instead of rubber wheels (mu 0.6)
  blade, hook, fork, foot        that tool on the core's front face; the blade (and a fork between tracks) on a
                 standoff beam `fs` (B100 ahead of wheels, B200 ahead of tracks), because bolted straight to the face
                 it is drawn 25 mm inside the wheels / 55 mm inside the tracks (16.5 mm for the fork) and the
                 simulator refuses such a body (D0069)
  hiblade        mast B300 + hollow hub on the core's top face, B300 + blade on the hub's front face: blade centre
                 0.50 m up, 0.36 m ahead of the core (a box tipped to its balance point leans h w / H back over the base)
  loblade        the same on a B100 mast with a B200 reach: blade centre 0.30 m up, 0.26 m ahead
  jib            crane: mast B300 + corner hub + B400 jib + winch at the tip + hook on the winch line (F12)
  top:<a-b-c>    a chain of module types on the core's top face (zero pose straight up)
  hubtop:<a-b-c> a chain on the top face of a B4's rear hub (an arm there reaches forward over the deck without
                 putting its own weight ahead of the front axle);  pktop:<a-b-c> the same on the pack
  front:<a-b-c>  a chain on the core's front face
  rear:<a-b-c>   a chain on the rearmost module's rear face (pack, or hub of a B4): outrigger / counterweight

A type may carry a mate roll: 'hook@2' (the hook's tooth then points down on a level arm).

Unit ids: core, pk, hub, wl.., tl/tr, cs (bodies.rover), bal, f0.. (front; fs = standoff of f0), t0.. (top), h0.. (hubtop), k0.. (pktop), r0.. (rear)."""
from __future__ import annotations
from forge.sim.morph import chain
from forge.sim.bodies import rover, STANDOFF

BASES = dict(B2c='W2', B4='W4', BT='T2')


def _chain(prefix, spec, root, port, m):
    """chain() with an optional mate roll per unit: 'hook@2' latches the hook rolled by 2 x 90 deg."""
    types, rolls = [], {}
    for i, t in enumerate(spec.split('-')):
        if '@' in t:
            t, r = t.split('@'); rolls[i] = int(r)
        types.append(t)
    return chain(prefix, types, root=root, root_port=port, m=m, rolls=rolls)


def morph(name, cat):
    parts = name.split('+')
    m = rover(BASES[parts[0]], cat=cat)
    for opt in parts[1:]:
        if opt == 'bal':
            m.add('bal', 'hubB', to=('pk', 'z+', 'z-'))
        elif opt == 'omni':
            for u, t in list(m.units.items()):
                if t == 'wheel':
                    m.units[u] = 'wheelO'
        elif opt in ('blade', 'hook', 'fork', 'foot'):
            if opt == 'blade' or (opt == 'fork' and BASES[parts[0]] == 'T2'):      # wider than the gap between the drive units:
                m.add('fs', STANDOFF[BASES[parts[0]][0]], to=('core', 'x+', 'x-'))   # on a standoff (bodies.front_tool, D0069)
                m.add('f0', opt, to=('fs', 'x+', 'x-'))
            else:
                m.add('f0', opt, to=('core', 'x+', 'x-'))
        elif opt == 'hiblade':
            m.add('t0', 'B300', to=('core', 'z+', 'x-'))
            m.add('t1', 'hubH', to=('t0', 'x+', 'z-'))
            m.add('t2', 'B300', to=('t1', 'x+', 'x-'))
            m.add('t3', 'blade', to=('t2', 'x+', 'x-'))
        elif opt == 'loblade':
            m.add('t0', 'B100', to=('core', 'z+', 'x-'))
            m.add('t1', 'hubH', to=('t0', 'x+', 'z-'))
            m.add('t2', 'B200', to=('t1', 'x+', 'x-'))
            m.add('t3', 'blade', to=('t2', 'x+', 'x-'))
        elif opt == 'jib':                 # crane: mast B300, corner hub, B400 jib, winch at the tip, hook on its line
            m.add('t0', 'B300', to=('core', 'z+', 'x-'))
            m.add('t1', 'hubH', to=('t0', 'x+', 'z-'))
            m.add('t2', 'B400', to=('t1', 'x+', 'x-'))
            m.add('t3', 'winch', to=('t2', 'x+', 'x-'))
            m.add('lh', 'hook', to=('t3', 'line', 'x-'), roll=2)        # hanging, the tooth points forward (+x)
        elif opt.startswith('top:'):
            _chain('t', opt[4:], 'core', 'z+', m)
        elif opt.startswith('hubtop:'):
            _chain('h', opt[7:], 'hub', 'z+', m)
        elif opt.startswith('pktop:'):
            _chain('k', opt[6:], 'pk', 'z+', m)
        elif opt.startswith('front:'):
            _chain('f', opt[6:], 'core', 'x+', m)
        elif opt.startswith('rear:'):
            _chain('r', opt[5:], 'hub' if 'hub' in m.units else 'pk', 'x-', m)
        else:
            raise ValueError(f'unknown body option {opt!r} in {name!r}')
    return m


def mass(name, cat):
    m = morph(name, cat)
    return sum(cat[t].mass for t in m.units.values())


def n_modules(name, cat):
    return len(morph(name, cat).units)

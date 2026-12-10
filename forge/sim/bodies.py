"""A few reference embodiments used by the S0 / S1 experiments and tests (not a body library; that is forge.analytic)."""
from __future__ import annotations
from .morph import Morph, chain
from .spec import catalog as _catalog, default_version


def _default_cat():
    return _catalog()


def rover(drive='W4', arm=(), arm_port='z+', m=None, p='', hub='hubH', cat=None):
    """core + pack (+ hub) with 4 wheels ('W4'), 2 wheels ('W2'; v1: + rear caster, 'W2f' = pad foot instead) or
    2 tracks ('T2', 'T2t' = pack on top); optional arm chain on a core port.
    Unit ids: core, pk, hub, wl/wr/wl2/wr2 or tl/tr, cs, a0.. ; all prefixed by `p`.
    Port names are read from the catalogue, so the same call builds the v0 and the v1 body."""
    cat = cat or _default_cat()
    v1 = bool(cat['core'].v)
    wp = cat['wheel'].ports[0].name
    m = m or Morph()
    m.add(p + 'core', 'core')
    if drive == 'T2t':          # pack on top: no rear overhang to ground on a step
        m.add(p + 'pk', 'packE', to=(p + 'core', 'z+', 'x-'))
        arm_port = 'x+' if arm_port == 'z+' else arm_port
    else:
        m.add(p + 'pk', 'packE', to=(p + 'core', 'x-', 'x+'))
    if drive in ('T2', 'T2t'):
        m.add(p + 'tl', 'track', to=(p + 'core', 'y+', 'y-'))
        if v1:                  # the v1 track has a raised nose and one inboard port: the right unit is the mirror
            m.add(p + 'tr', 'trackR', to=(p + 'core', 'y-', 'y+'))
        else:
            m.add(p + 'tr', 'track', to=(p + 'core', 'y-', 'y-'))
    else:
        m.add(p + 'wl', 'wheel', to=(p + 'core', 'y+', wp))
        m.add(p + 'wr', 'wheel', to=(p + 'core', 'y-', wp))
        if drive == 'W4':
            m.add(p + 'hub', hub, to=(p + 'pk', 'x-', 'x+'))
            m.add(p + 'wl2', 'wheel', to=(p + 'hub', 'y+', wp))
            m.add(p + 'wr2', 'wheel', to=(p + 'hub', 'y-', wp))
        elif v1 and drive in ('W2', 'W2f'):
            m.add(p + 'cs', 'caster' if drive == 'W2' else 'foot', to=(p + 'pk', 'x-', 'x-'))
    if arm:
        chain(p + 'a', list(arm), root=p + 'core', root_port=arm_port, m=m)
    return m


STANDOFF = dict(W='B100', T='B200')      # by drive (wheels / tracks): what carries a front tool wider than the core's face


def front_tool(tool, drive='W4'):
    """Arm chain that puts `tool` on the core's front face ('x+') of a rover with that drive.  A blade is 0.30 m
    wide and 0.15 m high; the wheels on the core's side faces reach 25 mm ahead of the front face (radius 75 mm on a
    100 mm core) and the raised nose of a track 100 mm, so a blade bolted straight to the face is drawn inside them
    (25 mm; tracks 55 mm; a fork between tracks 16.5 mm): such a body cannot be put together and the simulator
    refuses it (compile.Unbuildable, D0069).  The tool therefore stands on a beam, the shortest of the catalogue that
    clears the drive: B100 ahead of wheels (plate 75 mm clear), B200 ahead of tracks (100 mm clear; on a B100 the
    plate would touch the nose roller at 0.0 mm).  Cost: +0.29 / +0.32 kg, the tool 0.10 / 0.20 m further ahead."""
    return [STANDOFF[drive[0]], tool]


def ride_height(cat=None):
    """Height of the core centre of a rover standing on the ground [m] (v1: the 100 mm datum)."""
    cat = cat or _default_cat()
    return 0.1005 if cat['core'].v else 0.0755


def boom(m, base, base_port, anchor, anchor_port, p='bm', side='z-'):
    """Boom on a pivot (catalogue v1, E17): free hinge `A` + hub `H` in the load line, and a strut pivot `B` - L-lin `L`
    - pivot `C` from the hub's `side` port, perpendicular to the boom, to `anchor`:`anchor_port`, which must sit
    0.50 m from the hub side port on the strut line and face it.  Lever arm of the strut about the hinge = 0.10 m.
    A closed loop: the last mate is outside the spanning tree and compiles to a weld equality.  With the strut
    perpendicular to the boom all three pivots are at 0 deg in the nominal pose (a strut laid parallel to the boom
    puts B and C at their +-90 deg stops, S1 REPORT).  Returns the hub uid (its x+ port carries the arm)."""
    m.add(p + 'A', 'pivot', to=(base, base_port, 'x-'))
    m.add(p + 'H', 'hubH', to=(p + 'A', 'x+', 'x-'))
    m.add(p + 'B', 'pivot', to=(p + 'H', side, 'x-'))
    m.add(p + 'L', 'lin', to=(p + 'B', 'x+', 'x-'))
    m.add(p + 'C', 'pivot', to=(p + 'L', 'x+', 'x+'))
    m.attach(p + 'C', 'x-', anchor, anchor_port)
    return p + 'H'


def boom_rig(m=None, p='bm'):
    """Bench rig for the boom: core (to be fixed in the world) with the boom on its x+ port and a tower below it that
    offers the strut anchor: core z- -> B400 -> B100 -> hub -> B100 -> hub (anchor, z+ up, 0.20 m ahead of the core).
    Returns (morph, hub uid)."""
    m = m or Morph()
    m.add('core', 'core')
    m.add('t0', 'B400', to=('core', 'z-', 'x-')); m.add('t1', 'B100', to=('t0', 'x+', 'x-'))
    m.add('t2', 'hubH', to=('t1', 'x+', 'z+'))
    m.add('t3', 'B100', to=('t2', 'x+', 'x-')); m.add('t4', 'hubH', to=('t3', 'x+', 'x-'))
    return m, boom(m, 'core', 'x+', 't4', 'z+', p)


def drives(c, p=''):
    """Unit ids (and drive indices) of the locomotion drives of a rover."""
    out = []
    for (uid, k), (aid, sign, mode) in c.acts.items():
        if mode == 'vel' and uid.startswith(p):
            out.append((uid, k))
    return out


def drive(c, d, v, p='', yaw=0.0):
    """Command ground speed v [m/s] (+x of the root) on every wheel / track roller; yaw adds a left-right split."""
    for uid, k in drives(c, p):
        dr = _spec(c, uid).drives[k]
        r = dr.radius or (0.075 if dr.axis[0] else 0.05)
        side = 1.0 if uid[len(p):].endswith('l') or uid[len(p):].startswith(('wl', 'tl')) else -1.0
        c.ctrl(d, uid, (v - side * yaw) / r, k)


def _spec(c, uid):
    cat = c.cat or c.scene.cat or _default_cat()
    return cat[c.scene.morph.units[uid]]

"""Contact friction rule of the simulator (S2, V0-5): the lower declared friction governs.

MuJoCo takes the larger of the two geom frictions unless the geoms differ in `priority`, in which case the geom with
the higher priority supplies the contact parameters.  Every surface that declares a friction coefficient is therefore
given a priority that falls with its coefficient, so in any contact between two declared surfaces the slipperier one
governs: mu_contact = min(mu_a, mu_b).  A surface that declares nothing (module shells, plain terrain) has priority
0 and takes the other surface's value; two undeclared surfaces meet at SimOptions.env_mu.

  rubber wheel 0.9 on plain ground          -> 0.9   (as before)
  rubber wheel 0.9 on a floor declared 0.1  -> 0.1   (before S2: 0.9, the max rule)
  caster 0.03 / frictionless handle 0       -> governs against anything
  gripper pad 0.5 on a box declared 0.2     -> 0.2   (before S2: 0.5)

All geoms share one solref / solimp / condim, so the priority changes nothing but the friction of the pair."""
from __future__ import annotations

MU_CAP = 4.0          # coefficients above this are treated as equal (priority 1)


def priority(mu):
    """Geom priority of a declared sliding friction coefficient (None = undeclared -> 0)."""
    if mu is None:
        return 0
    return 1 + int(round((MU_CAP - min(max(float(mu), 0.0), MU_CAP)) * 1000))


def attr(mu):
    """MJCF attributes of a geom that declares sliding friction `mu` ('' when it declares none)."""
    return '' if mu is None else f' friction="{mu} 0.005 0.0001" priority="{priority(mu)}"'


def pair_mu(mu_a, mu_b, env_mu):
    """The coefficient the rule above gives a contact (for tests and analytic checks)."""
    d = [m for m in (mu_a, mu_b) if m is not None]
    return min(d) if d else env_mu

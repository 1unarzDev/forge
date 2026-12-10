"""Frozen copy of the GEN body grammar, for the G1 random-body canary (forge.validate.probes_g1, SIM-D, D0056 (6)).

Source: forge/gen/{bodyspec,grammar,canon}.py of the gen-rep work tree (GEN-REP, D0052/D0053), copied unchanged on
2026-12-02 18:07 CST while those files were still uncommitted on branch gen-rep.  sha1 at the copy:
    bodyspec.py  4365c0f5023e0e0a792fbebaccc9e2e13d2232db
    canon.py     43c783c6597cb54fea0fb15e0a8101fe00410d30
    grammar.py   4ba7943c65fb36bfb9c7260fb0c5c4bad19a2daf
The canary imports forge.gen when that package exists (after the gen branch is merged) and this copy otherwise, and
records which one it used and the sha1 of the three files in its result.  Delete this directory once forge.gen is on
the branch the gate runs from.  Nothing here is edited by SIM-D."""

# Solo 2 accelerating phase spline

Between 406.5 and 438.15 s, after its original entry blend and before
braking, the stored Solo 2 palette phase is the 60 Hz trapezoidal integral
of a seventh-degree eased rate. `recover_solo2_phase_polynomial.py` derives
its degree-8 polynomial by symbolic summation of that exact discrete
operation, not by fitting frames. It matches 1,900 approved samples within
5.33e-14 unwrapped cycles.

The source-bound editor keeps the original endpoint values and times fixed.
Interior points edit a piecewise quintic C2 correction relative to the
original polynomial; correction velocity and acceleration vanish at each
node, so the actual phase retains its source derivatives there. The
unchanged plan is bit-exact. A SciPy `BPoly` interior-node trial matches
within 2e-11 across the source interval. These editable nodes are new
authoring decisions, not claims about historical nodes.

The baseline uses recorded studio features and a future-estimated endpoint.
The caller must bind source/score hashes, reject conflicting phase edits
until those operations are composed, and keep the frozen offline footage
and export separate.

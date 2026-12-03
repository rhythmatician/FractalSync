# Swing seed spline nodes

The 371–377 s seed trajectory is the original authored quintic smoothstep
between the two fixed complex source endpoints, not a fitted output curve.
The editable representation can add ordered interior complex nodes; each
segment uses the source's first and second derivatives at its endpoints.
These derivatives are shared at adjacent nodes, preserving C2 joins.
The endpoints and endpoint times stay fixed, so the following seed and Human
handoff remain as before.

An independently computed SciPy `BPoly` midpoint edit matches the Rust
evaluator across all 360 frames within 2e-12. No nodes or nodes on the
original source reproduce the approved score without changing stored values.
Interior nodes are new authoring controls, not claimed historical decisions.
The caller must bind source/score hashes, reject overlapping seed edits and
make clear that the timed camera remains independently authored; the frozen
offline insert and export are separate.

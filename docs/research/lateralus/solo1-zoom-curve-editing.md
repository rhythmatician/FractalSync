# Solo 1 camera zoom nodes

From 250.0833 through 271.7 seconds, the original Solo 1 camera zoom and
its generator rotation-gate input are exactly 3.4× across 1,298 samples;
the camera center is zero. Fixed-endpoint interior nodes edit physical zoom
through piecewise quintic C2 interpolation in log zoom. An independent
SciPy midpoint trial matches within 2e-12 and the unchanged plan is exact.

Edited nodes and frames must stay at or above 2.75×, preserving the original
fully open rotation gate. This keeps the source rotation independent;
overlapping zoom edits are rejected. The preceding chorus handoff and
following post-chorus transition remain locked. Source/score hashes and
frozen offline insert/export are separate concerns for the caller.

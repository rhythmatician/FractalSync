# Solo 2 camera zoom nodes

From 406 to 437.5 seconds, the original Solo 2 camera zoom and its
pre-spline rotation-gate input are 3.7×. Both match the captured source
across 1,891 frames within 1.34e-15. The fixed-endpoint interior nodes use
physical zoom values, with piecewise quintic C2 interpolation in log zoom.
The unchanged plan is bit-exact, and an independent SciPy midpoint trial
matches within 2e-12. Interior nodes are new authoring choices.

The runtime requires nodes and resulting frames to stay at or above 2.75×,
where the original rotation gate is fully open. This leaves the source
rotation state unchanged and permits a separately edited Solo 2 rotation
to compose; a second overlapping zoom edit is rejected. Endpoints stay at
3.7×, preserving the Human entrance and finale time-warp handoffs. The
caller must bind score and both source hashes; frozen footage and offline
export remain separate.

# Finale palette phase source line

From 445 to 499.65 seconds, the original generator's unwrapped palette
phase ramp and the middle of the normalized finale sweep are each linear.
Their sum matches all 3,280 approved samples within 1.78e-14 cycles. The
endpoint is before the separate audio-influenced Spiral out transition.

The existing C2 phase-node evaluator can edit interior values as smooth
corrections to this original line, keeping endpoint values and source slopes
fixed. The default is bit-exact. A SciPy `BPoly` interior edit independently
matches the Rust evaluator within 2e-11. The inserted nodes are new
authoring decisions, not historical nodes.

The caller must bind the approved score and source hashes and reject
overlapping phase changes until those paths are composed. The phase source
represents a pinned studio performance; the frozen offline insert/export and
later audio-driven transition remain separate.

# Intro zoom hold nodes

The original intro camera holds 0.82× zoom with zero rotation from 30.0
to 73.1333 seconds, the last sampled frame before the guitar swell. Both
properties match all 2,589 approved samples exactly. The preceding zoom
ramp and the next sampled swell frame remain outside this editable span.

Fixed endpoint nodes preserve those neighbors. New interior nodes express
physical zoom values, interpolated by piecewise quintic C2 corrections in
log zoom; an independent SciPy midpoint trial matches within 2e-12. The
original plan is bit-exact. Interior nodes are new authoring choices.

The runtime requires positive zoom of at least 0.01× and the original zero
rotation throughout the edited span; it rejects overlapping zoom edits. The
caller binds the approved score/source bytes. Later frozen footage and
offline export remain separate.

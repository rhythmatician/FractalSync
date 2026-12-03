# Post 2 input-scale interaction

`audit_post2_gain_interaction.py` reruns the recovered original Post 2 source
and subsequent cardioid route using the SHA-bound studio inputs and saved
historical replays. It scales one smoothed input to 0×, 1× and 2× while
holding the other input at its recorded value. As a diagnostic, it compares
the actual 2× seed with `2 × seed(1×) − seed(0×)`, the prediction obtained
by linearly scaling the recorded contribution.

The largest discrepancy is approximately 0.000664 in complex `c` for low
input scaling and 0.193585 for high input scaling. These are numerical
parameter-space differences for the tested studio recording, not a visual
quality score. The high-input test may pass values outside the original
signal range; the original source's clipping and nonlinear operations are
part of the experiment. Scaling the smoothed input is not identical to
changing every possible downstream gain.

The result reinforces the source-level requirement: a changed input must
be passed through the original ordered trajectory, clipping, `tanh`,
symmetric Gaussian wobble and cardioid route. A stored component multiplied
by a new gain is not a general substitute. The Gaussian uses future studio
frames, so this replay is an offline choreography operation, not a causal
live controller. Input and recovery-script identities are retained in the
recovered evidence and `post2-gain-interaction.json`.

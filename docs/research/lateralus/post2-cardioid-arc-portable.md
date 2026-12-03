# Post-chorus 2 cardioid arc

The original studio choreography traces the exterior main-cardioid boundary
from 281.6 to 288.9667 seconds using a 10,000-point arc-length table. Its
source progression is `u^2.1`; the radius includes a tanh of a symmetric
Gaussian high-pass of the preceding seed's imaginary component. The path
then snaps to the bridge in two 60 Hz frames. Capturing the original table and
radius in `post2-cardioid-source.json` reproduces all 443 arc frames exactly
in the Python source replay. The Rust reconstruction matches within 1e-12.

The keyed runtime power defaults to 2.1 and is bounded to 1–8. It preserves
the first and last arc frames and does not edit either snap frame when the
endpoint remains unchanged. It rejects
sampled progress that moves backward and checks each edited point against
the main-cardioid inequality in floating point. These checks do not constitute
a formal proof, and a varying power is not guaranteed to accelerate at every
instant. Default playback is exact.

The original endpoint angle is 0.18 radians and can also be changed as a
constant within nominal bounds 0.05–1.0. The same evaluator rebuilds the
arc-length table, evaluates power jointly, and updates the halfway snap
frame while retaining the bridge target at 289 seconds. The exterior guard
still applies: for the approved source, 0.05 is rejected, so the bounds do
not guarantee admissibility. An independent NumPy probe at angle 0.35 and
power 3 matches all 443 Rust arc frames and the snap within 2e-12; its
reproducible evidence is `post2-endpoint-probe.json`. Existing power-only
plans omit the new fields and retain the original 0.18 endpoint.

The source SHA-256 is
`ffe20dd144506659963b7f3591cc70ce08c76c9a6279f1a627d9b0e3d86b953e`.
Caller must verify the source and score bytes and guard overlapping seed
changes: the captured radius depends nonlinearly on the preceding c path.
The Gaussian uses future studio samples and is not a causal live controller.

The original radius controls are a base of 1.012 and a noise gain of 0.004.
`apply_post2_joint` evaluates one pair of radius settings across the approach
and arc, together with join timing, arc power and endpoint, and updates the
first snap frame while preserving the bridge target. It rejects nonpositive
exterior radius or an arc point inside the cardioid, and applies both pieces
atomically. An independent NumPy probe changing all five parameters matches
216 join frames, 443 arc frames and the snap within 2e-12. Its SHA-256 is
`dc4b7c0bce1647f8533992cf9c1c4c452e0fa3c1eb6a6ae3585acf5eb1ca7348`.
The original radius samples are fixed studio evidence: changing their
upstream seed or replacing the audio still requires a new source replay.

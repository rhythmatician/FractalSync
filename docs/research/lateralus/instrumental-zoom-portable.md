# Instrumental chorus camera push

The source-backed zoom from the first full-band crash through the first
verse entrance is `1.35 * (1.72 / 1.35)^push`. The first-measure rise and
the 0.85-second release both use quintic smoothstep envelopes. The source
begins at frame 4426 (73.7667 seconds) and ends before frame 5931 (98.85
seconds). Its 1,505 frames reproduce the approved camera zoom within
1.1e-16; original camera center and rotation are zero in this interval.

`choreography_instrumental_zoom.rs` makes the 1.72× target source-time
keyable while preserving the original 1.35× handoffs. Default target is an
exact no-op. The caller must verify the score and source bytes: the SHA-256
of `opening-camera-components.json` is
`4974d3091af5de4d2f8b1e31a96fdcbf5f56d7ca7eb549aa0f35c60a310061c5`.
Other overlapping zoom or rotation changes need explicit composition and
validation. This recovered time curve is not an audio-reactive detector.

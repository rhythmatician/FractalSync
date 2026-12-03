# Pre-chorus 2 guitar camera zoom

From 203.55 to 231.02 seconds, the recorded studio camera zoom is
`1.35 * (1 + 0.21 * guitar_follow * fade) * kick_multiplier`. The original
fade is the product of two quintic 0.45-second ramps at the entrance and
exit. The guitar-follow trace and separately retained low-kick multiplier
are in `pre2-post2-camera.json`; they reconstruct all 1,649 approved frames
exactly in the captured floating-point data. The kick continues through
the chorus entrance and is not reduced when the guitar gain changes.

`choreography_pre2_guitar_zoom.rs` replaces the 0.21 coefficient using
source-time keyed gains while retaining the rest of each frame, including
the kick. The caller must authenticate the actual score and source bytes;
the camera source SHA-256 is
`d732abf9fa8c3b4305a5c82a20b7f147b1c7e24c7fdd43cff40a2e9422e2a503`.
The guitar trace comes from a separated studio stem and is not a live
guitar detector. It may compose with an independent kick multiplier, but
other overlapping camera zoom or rotation edits need explicit ordering and
validation.

The artifact's `prechorus2.final_zoom` is a scalar, not the claimed zoom
trace: the recovery script overwrote the local variable during its later
Post 2 rotation loop. The two multiplier arrays and the independent score
comparison above are the evidence used here; do not consume that scalar as
the pre-chorus frame sequence.

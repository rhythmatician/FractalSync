# Chorus 2 to Solo 1 zoom timing

The accepted source holds 20× from 3:54.55, then uses a seventh-degree
smoothstep in log zoom from 20× to 3.4× over 4:06.98–4:09.38. It holds
3.4× through 4:31.71. The earlier zoom can include kick modulation before
the verified 20× plateau; the later Post 2 transition is a separate source.
Camera center follows/recenters a landmark, and camera rotation is a
separately recorded stateful result.

`runtime-core/src/choreography_chorus2_solo_zoom.rs` exposes the original
transition's start and end times within the verified plateau interval
`234.55 ≤ start < end ≤ 271.71` seconds.
The same septic source curve has zero velocity, acceleration, and jerk at
both endpoints, so its joins to those plateaus preserve those derivatives.
The same source supports optional 20× peak and 3.4× solo target edits: the
peak propagates through the preceding push and recorded kick response, while
the solo target propagates through the Post 2 fade. The compact studio kick
input and full chain are documented in `chorus2-zoom-chain.md`. Old timing-only
plans default to the original endpoint values.

Rust tests check the original formula against every sampled frame on both
plateaus and the transition, exact neutral output, changed timing, atomic
rejection, and rejection of a changed output that rotates below 2.5×. The
caller must bind the approved score identity, hash-check the actual kick
input bytes when endpoint values change, and reject conflicting zoom
replacement or unsupported rotation edits. The saved camera center and
rotation are not recalculated by this control; any changed framing still
needs visual review. The offline deep-zoom footage is separate.

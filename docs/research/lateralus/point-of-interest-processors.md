# Recovered point-of-interest processors

`runtime-core/src/point_of_interest.rs` provides algebraic landmark evaluation
and anchored camera displacement. It is an isolated processor; merely adding
it does not alter the rehearsal or replace the recorded reference.

The historical Chorus 2 camera follows the principal-root fixed point
`(1 - sqrt(1 - 4c))/2`, blended with the authored camera using the original
tracking weight. `point_of_interest_recording.rs` reconstructs every one of
the 957 recovered frames exactly with the approved c and stored weight.

During the Human held vocal the historical camera adds the displacement of
the principal-root period-two point `(-1 - sqrt(-3 - 4c))/2` from the old c
to the new c. The same test reproduces all 117 held-vocal centers within
`1.25e-16`. `human-held-camera.json` retains both the source and resulting
seed/center samples, bound to the source and approved score hashes. This
proof does not cover the subsequent 0.4-second runaway release.

The processor takes an explicit landmark and minimum permitted radicand
magnitude. It returns invalid for nonfinite inputs or a branch point below
that threshold. Radicand magnitude is a conditioning indicator, **not** a
perceptual confidence or a guarantee of a visible feature. The optional
nearest-root continuation follows an algebraic branch across a square-root
cut; reset it on seek or rebinding. Principal-root evaluation remains
available to reproduce the historical calculations exactly. A discontinuous
seek, ambiguous branch selection, missing landmark, or visually empty frame
must be handled explicitly by the caller rather than silently implying that
tracking worked.

The spiral reveal follows a much deeper sequence of inverse branches and is
not implemented by this two-branch landmark processor. Its separate captured
input and verifier remain in `live-spiral-inputs.json` and
`verify_live_spiral_inputs.py`.

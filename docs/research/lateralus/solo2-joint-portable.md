# Guitar Solo 2 and pit-stop source replay

The original Solo 2 seed uses low-band cyan 0.0014, high-band magenta 0.005,
and low-band radial 0.004. The later pit-stop choreography depends on that
seed through a one-second source-clock advance, two nearest-shore selections,
two route blends, fixed-point directions and an 18-step cardioid limiter.
The generator's final 42 source frames after 439 seconds evaluate the prior
solo view at `439 − 1e-7` seconds. Keyed gain must be sampled at that frozen
time before the clock advance interpolates the seed.

`recover_solo2_joint_source.py` checks the original input and historical
replay hashes, captures the 2,084 generator frames and three gain responses,
and runs the original pit-stop source for independent changed-input probes.
Source-time keyed gains reproduce the generator within 3.33e-16; frozen
source probes match within 4.44e-16. The generator changes no camera channels
for these gain probes. The source SHA-256 is
`c200daaae571c07a30a24479a1a4563f812c8cda909282dad55d595f037109b4`.

`apply_solo2_joint` replays the source gains and existing pit-stop cyan and
magenta gains together, recomputing both nearest points, directions and the
limiter. Each Solo 2 source gain is keyed in the range 0–2× its original
coefficient. Runtime tests verify an independent all-three-doubled probe
with changed pit-stop gains and a source-time varying-gain probe over all
420 pit-stop output frames within 2e-12. The unchanged score is bit-exact;
the original standalone pit-stop edit agrees within 2e-12. Frame 439 and
the advanced finale entrance remain unchanged. The evaluator rejects an
output left inside the main cardioid, but this is a floating-point check,
not a formal containment proof. Nearest-grid selection can change abruptly
as settings change, so edited choreography still requires visual review.

The caller must authenticate the score and captured source bytes and guard
other unverified overlapping seed edits. The pit-stop low/high signals were
captured using symmetric Gaussian filters, so this is a studio replay rather
than a causal live controller. Do not also apply the older standalone
pit-stop gain operation after this joint evaluator.

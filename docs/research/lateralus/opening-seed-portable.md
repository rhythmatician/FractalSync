# Opening seed evidence

`verify_opening_seed_portable.py` sums the captured intro and instrumental
chorus counterfactual terms against the SHA-256-bound approved score. All
5,931 frames match exactly in this replay. The intro's original radial
request uses `1.88 + 0.19 × low / 1.5` as its orbit radius, followed by the
timed swell landing; the original source and replay hashes are documented in
`opening-chorus2-seed-recovery.md` and the component artifact.

In this particular captured decomposition, the separately labeled cyan and
cymbal differences are zero throughout, while the interaction residual
reaches 0.0243 in a coordinate. This does not prove the original chorus had
no cyan or cymbal response: it means these specific counterfactual runs do
not isolate those effects into nonzero standalone terms. The crash-detected
entrance timing and coupled response are retained in the original operations.
Do not present these saved traces as independent editable gains; recompute the
actual source and its coupled operations, and verify the handoff when a
setting changes. The captured studio inputs are not a live detector.

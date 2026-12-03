# Post-chorus 1 gain across handoffs

The incoming chorus handoff is a later retiming of the original generator.
Its 50 captured frames use `source_time = t − smooth7((t − 166.2)/4.6)`;
the saved source clock matches this formula exactly. The original operation
linearly interpolates the historical source frames at that clock. Therefore
an edited incoming low gain must be evaluated at both neighboring source
frames and interpolated with the rest of the retimed seed. Applying an
output-time gain fade to the stored final frames is a different operation.
The already captured counterfactuals include an interaction term with the
outgoing chorus; recompute their ordered source operations for general edits.

`post1-entry-source.json` now retains the 51 neighboring historical source
frame differences needed by that entry, bound to the original `base` and
`low` diagnostic SHA-256 values. `verify_post1_entry_source.py` interpolates
those source differences using the captured clock and reproduces all 50 saved
incoming-low terms within 9.1e-17. This checks this studio counterfactual;
it does not alone prove what happens with the other original sources enabled.

An additional replay leaves all other original sources enabled and disables
only Post 1 low. Its default run has the identical historical default hash;
the low-disabled replay, generator executable, and generator source hashes
are recorded in `post1-full-input.json`. `verify_post1_full_input.py` finds
that its 51 source-frame differences agree with the isolated differences to
1.11e-16, and that its 50 retimed differences agree with the approved entry
contribution to 1.53e-16. This validates removing the original Post 1 low
contribution in this studio replay even with the other sources enabled; it
does not by itself certify arbitrary new audio or all possible gain values.

The outgoing Verse 2 transition uses a different construction. During the
42 frames beginning at 178.6833 seconds, the Post 1 orbit angle is frozen
at `0.8 × (178.68 − 1e−7 − 168.97)` while the orbit radius still uses the
current frame's low RMS. Its 0.09 low-band contribution is weighted by
`1 − smooth((t − 178.68)/0.7)` as Verse 2 takes over. Against the original
low-disabled diagnostic replay, `verify_post1_handoffs_portable.py` checks
that formula within 2.4e-16. The captured low samples and diagnostic
differences in `post1-exit-inputs.json` are bound to the original historical
replay and feature hashes.

Together with `post1-orbit-portable.md`, this covers the stable orbit and
the immediately adjacent historical handoff evidence. The recorded studio
features are not live detection, and seed changes may affect camera tracking.

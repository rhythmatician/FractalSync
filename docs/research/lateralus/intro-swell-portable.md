# Intro radial gain through swell entry

At the 73.1467-second swell start, the intro's low-band radial response
continues through the same seed calculation recovered in
`intro-orbit-portable.md`. Its contribution is multiplied by one minus the
original seventh-degree approach envelope and reaches zero at the
73.3867-second real-axis landing. The recorded baseline-plus-radial
diagnostic difference agrees with a fresh evaluation of the original orbit
with gain 0.19 minus gain zero across all 16 affected frames, within
2.22e-16. The source audio and both diagnostic runs are SHA-256-bound in
`intro-swell-inputs.json`; `verify_intro_swell_portable.py` performs the
portable check.

The generator then blends in the planned chorus seed; that seed has its own
radial audio response. The shared historical radial diagnostic enables both
responses, so its later nonzero samples must not be mistaken for a revival
of the intro gain. The intro radial contribution is already zero before that
chorus blend begins. An implementation may stop changing this contribution
at the landing while leaving the chorus's separately authored response
untouched. The original crash-selected clock and studio samples are recorded
inputs; editing timing or replacing audio requires reevaluating those inputs
and the chorus handoff.

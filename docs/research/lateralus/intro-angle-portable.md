# Intro orbit angle

The source begins at angle 1.06 radians and brakes toward π before landing
at c = −1.7 during the guitar swell. The 4,389 pre-swell input samples and
16 swell samples replay all 4,405 original positions within 3e-16. The
keyed source-angle control preserves the original braking and landing and
requires angles strictly between 0 and π, so the approach remains in the
upper half-plane. The original default is unchanged.

The caller must hash-check the approved score and both source files:
`intro-orbit-inputs.json` SHA-256
`aeba1697be514b01d07b785ad95255542c4e97a55b32cc3a3084044f55662150`, and
`intro-swell-inputs.json` SHA-256
`e8b5178be71812aee87e4abed3d6954d9e9f4652e57b5b2f09ab07a048569b12`.
These are recorded studio RMS samples and a fixed detected crash clock.
Concurrent angle and radial changes use `apply_intro_joint`, which samples
both source-time curves and recomputes their polar-to-Cartesian interaction.
Tests verify the radial-only result against the previous radial evaluator,
show that separately added changes miss a nonzero interaction, and check the
original landing. Other overlapping c edits still require explicit ordering.
The joint path rejects a nonpositive radius.

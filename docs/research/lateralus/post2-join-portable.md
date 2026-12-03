# Post 2 cardioid approach

The original c route begins a quintic blend at 280 seconds and reaches the
fixed cardioid-arc entry at 281.6 seconds. The blend uses the prior studio c
and the same radius/wobble as the exterior arc. Captured source frames from
278 to 281.6 seconds reproduce the approved path within 7.22e-15.

The runtime exposes the source start time from 278 to 281.5 seconds, with
280 as the exact unchanged default. The 281.6-second entry remains fixed;
tests verify that this control composes in either order with the separate
arc progression and endpoint controls, preserving the bridge target. This
is the original approach blend: it is not certified outside the cardioid
until the separately guarded exterior arc begins.

`post2-join-source.json` SHA-256 is
`ec18fc9482060f29cf89fe87e6c2a49264a75531a05c7c00746c4c170fc8e59a`.
Caller must authenticate source and score bytes and guard edits to the prior
seed or its wobble until jointly recomputed. The wobble is a noncausal
studio capture, not a live signal.

The atomic `apply_post2_joint` entry point also accepts the same original
radius base and noise gain for both join and arc; see
`post2-cardioid-arc-portable.md` for its validation and independent probe.

# Song-wide saturation baseline

The source generator uses a 0.78 saturation baseline, with separate 1.0
post-chorus and 0.83 bridge overrides. It blends the source values across
their original cue transitions. Historical edit 39272 time-warps the whole
score over 166.2–170.8 s; later edits 39746 and 39776 replace Human saturation
with the original 0.78 scaled by the recovered fade and return. See
`saturation-recovery.md` for the independently checked operation order.

`choreography_saturation_base` replays these source operations for a fixed
baseline. It reproduces all 33,856 approved saturation frames within 2e-12,
and leaves the approved score bit-exact at 0.78. Source generator probes at
0.6 and 0.9 bracket the original and have affine residual below 1.4e-15;
no other generator channel changes. The respective full replay SHA-256s are
`2ab5f81df114861d081ca226d0d5bbfec8cf24939aab30dbe47e794ce452092d`
and `04662ee388ee64e8341f2f00b5985fc1ce33de3e90d56d4e051a64733a162abd`;
the default replay is `dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6`.

The tested control range is 0.6–0.9. A varying generator probe
`0.75 + 0.1 sin(0.2 t)` matches the keyed source-clock reconstruction over
all 33,856 generator frames, including the previous cue's frozen view. The
later time warp samples this reconstructed source at its original retimed
clock. For editing, the Human fade and return multiply the baseline sampled
at output time; this is an explicit extension of the recovered fixed-baseline
formula. Separate Human curve edits compose additively as changes relative to
their original reference curves; the combined value must remain in range.
The browser's verse color filter and separately rendered deep-zoom footage
are independent presentation layers.

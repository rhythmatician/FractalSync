# Guitar Solo 2 palette phase

The approved studio phase accelerates from 6:45.3, brakes at 7:18.15,
holds from 7:19 to 7:20, then eases into its next rate by 7:23. The
original operation integrates a seventh-degree eased rate at 60 Hz. Its
amplitude is computed to reach a target ten additional cycles beyond the
underlying finale phase, adjusted for the estimated restart rate. A smooth
1.2-second entry blends the accelerated motion with the prior source.

`verify_solo2_phase_portable.py` reconstructs this operation from the pinned
`solo2-phase-components.json` baseline. Against the SHA-256-bound approved
score it reproduces all 2,263 frames within 7.11e-15 cycles. It also checks
that changing the extra-cycle setting changes the result. The source is
`recover_solo2_phase.py`; the baseline depends on recorded studio mid/high
features and the endpoint rate is estimated using future 7:21–7:23 values.

The extra-cycle target is a candidate editable parameter, but it changes
the carried unwrapped phase after the hold and therefore must propagate into
the following finale phase. A matching modulo-one color at one point does not
establish smooth phase-rate continuity. This offline studio reconstruction
does not establish a causal live-performance tracker.

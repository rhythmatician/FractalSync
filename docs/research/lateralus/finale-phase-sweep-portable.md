# Finale palette phase sweep

The approved studio score adds one cycle of palette phase from 7:23 to
8:37. Its rate eases in for two seconds and eases out over the last three
seconds using seventh-degree smoothstep curves. The historical operation
integrates those rates with the trapezoidal rule at 60 Hz, normalizes by the
area over the full fixed interval, and carries the resulting cycle forward.
It is an added phase contribution, not a replacement for the prior palette
phase. The original operation is recorded in `recover_finale_phase.py`.

`verify_finale_phase_sweep_portable.py` independently reconstructs the
sweep from its settings and checks it against the captured source and the
SHA-256-bound score. It matches all 4,443 stored frames: zero sweep error
and at most 7.11e-15 cycles total phase error. Changing cycle count scales
the sweep, which is a source-backed editable control; attack, release, and
interval are additional candidates once their joins are handled.

This verification uses the captured underlying phase, which includes the
original Spiral out phase and studio mid-band response. The operation uses
the known end of the whole interval for normalization, so it does not by
itself establish a causal live-performance behavior. Editing the sweep must
preserve or intentionally update its carried cycle after the interval.

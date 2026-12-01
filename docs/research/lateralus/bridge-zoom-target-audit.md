# Bridge zoom target counterfactual

The original generator uses a bridge zoom baseline of 1.35. A trial changing
that source value to 1.45 reproduces the generated 4:49–6:11.2 zoom change
within 6.7e-16. The first bridge transition lasts **0.05 s**. The earlier
`bridge-zoom-baseline.json` records a 0.7 s transition weight there, but the
unmodified target and incoming value are equal, so both weights reproduce the
reference. The original generator and changed-source trial distinguish them.
Later bridge transitions use their original 0.7 s geometric joins.

The original 6:11.2 log-zoom spline obtains its start value from the prior
shot. Re-running historical command 39672 using its exact SciPy `BPoly`
construction and the changed generator input agrees with the changed-start
Hermite reconstruction within 2.23e-15. Its endpoint samples and fitted
derivatives are unchanged in this particular trial.

The changed baseline also alters the pre-spline gate zoom over 6:12–6:13.2.
Reconstructing the geometric gate input matches the instrumented original
generator within 6.7e-15; rerunning its complete stateful rotation recurrence
through 8:47 matches the changed generator exactly. Consequently a safe zoom
control must carry this angle change through the Human retimes, finale warp,
live spiral camera center/roll and closing branch, and account for competing
CycleBank/Swing controls and offline boundaries. No new control is exposed
by this audit.

`recover_bridge_zoom_gate_probe.py` reproduces the source-bound trial and
writes `bridge-zoom-gate-probe.json`. The latter stores one counterfactual,
not a tested general parameter range or a live CycleBank selector.

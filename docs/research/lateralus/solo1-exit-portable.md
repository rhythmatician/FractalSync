# Solo 1 responses through the Post 2 entrance

The original generator evaluates the outgoing Solo 1 geometry at the frozen
time `271.71 − 1e−7` seconds, while using the current frame's raw low and
high RMS. It fades each outgoing contribution by
`1 − smooth((t − 271.71)/0.7)`. The fixed inverse-response cyan and magenta
basis is the same one used in Solo 1; the orbit-radial direction freezes at
the outgoing geometry's angle. Their original source gains remain 0.0014
low/cyan, 0.005 high/magenta, and 0.004 low/radial.

`verify_solo1_exit_portable.py` reconstructs each source counterfactual
against the bound original generator diagnostics. All 42 transition frames
match within 1.35e-16 per complex contribution. The captured RMS and four
diagnostic identities are recorded in `solo1-exit-inputs.json`.

This verification covers the original generator before later Post 2 edits.
Those edits recompute the route and use a symmetric Gaussian filter; see
`post2-seed-components-portable.md`. Consequently, an implementation must
pass the changed source through the ordered later operations rather than
adding these 42 saved vectors directly to the final score. The captured
features are recorded studio evidence, not live detection.

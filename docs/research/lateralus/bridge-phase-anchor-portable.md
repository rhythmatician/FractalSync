# Bridge palette-phase anchor gain

The original bridge freeze anchors the phase to the smoothed studio mid-band
value at 300 s, with gain `0.05`. The same anchor feeds the Swing phase and
Human held vocal. The fill uses an integer-wrapped offset back to its original
phase; that offset fades out by 402.2 s.

`recover_bridge_phase_anchor.py` independently rebuilds 6,978 approved phase
samples from the captured bridge, Swing and Human operations. Its maximum
reference error is 1.78e-15 cycles. The Rust source processor matches two
counterfactual gains and rejects a changed or ambiguous fill-wrap branch.
The control changes Human color alignment; the browser overlay and frozen
offline footage remain separate. The value at 300 s is a **recorded future
studio sample**, not a causal live audio mapping.

Callers must bind the approved score and exact source hash, reject competing
phase edits in the affected interval until their composition is verified, and
keep offline export separate. The allowed gain range is 0–1.5; it is not a
claim that every value looks good.

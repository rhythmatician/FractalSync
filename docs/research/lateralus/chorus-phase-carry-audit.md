# Chorus phase carry through later sections

The three original chorus sweeps each add 2.5 unwrapped cycles, with their
offsets carried forward. The recovered downstream bridge phase uses the
resulting 7.5 cycles in both its running baseline and its 300-second anchor.
Swing and Human inherit that anchor. At the Human drum-fill handoff, the
wrapped offset is calculated from the difference between the outgoing phase
and an incoming baseline that includes the same carried cycles.

`verify_chorus_carry_downstream.py` perturbs the carried studio phase by
0.37 and 1.2 cycles and reevaluates the recovered bridge freeze, Swing
source, Human held polynomial and wrapped fill, Solo 2 integration, finale
addition, and pinch/outro baseline. The outputs shift by the same constant
within 4.56e-15 cycles in these trials. The Human fill's **relative** offset
is unchanged because both sides move together. The verifier checks the saved
reference phases for the bridge, Swing and Human before perturbing them.

This does not preserve the Human passage's deliberately selected **absolute**
blue arrival for a noninteger carry change: the shader and page overlays
receive a shifted phase. An editor must make that creative consequence clear;
preserving blue would need an explicit compensating automation, not a silent
change to the chorus sweep. The fixed high-resolution offline spiral footage
is a separate asset and cannot inherit an edited phase without its own
identity and handoff/render handling. These numerical studio trials do not
certify all parameter combinations or a causal live score tracker.

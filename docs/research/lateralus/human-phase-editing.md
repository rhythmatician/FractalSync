# Editing the Human phase slowdown

The stored phase from 396 to 399 seconds is a degree-8 Bernstein polynomial:
the integral of the historical septic slowdown from 0.2 to 0 cycles per
second. The source matches 180 stored samples exactly in its independent
verifier. It is not replaced by a lower-degree approximation.

Endpoint times stay fixed, while endpoint values and interior keys may be
edited in unwrapped cycles. The evaluator adds a quintic-Hermite correction to
the source; neighboring correction segments share first and second
derivatives. A one-second visible handoff on each side takes an endpoint
correction to zero with matching first and second derivatives. Unedited
playback is bit-exact, and the rest of the stored channels are unchanged.

The bridge anchor, separate browser hue/stretch treatment, and offline insert
remain separate. The server verifies the score and source evidence before
accepting an edit. Overlapping edited scene phase curves are rejected rather
than silently reinterpreted. The distinct Swing phase correction remains an
independent additive layer.

```powershell
.venv/Scripts/python.exe scripts/lateralus/test_human_phase_slowdown.py
cargo test -p runtime_core --lib choreography_human_phase
node scripts/lateralus/check_human_phase_edit_http.mjs http://127.0.0.1:3268
```

# Shared Human saturation curves

`global-saturation-splines.json` records two source-backed curves in the
stored rehearsal score. The fall from 0.78 to 0 runs from 397.2 to 400.95 s;
the return from 0 to 0.78 runs from 400.95 to 401.5 s. Both use septic
smoothstep. The 399 s scene tag does not add a node. The shared point at
400.95 s is the actual change from falling to returning.

The source reconstruction matches all 258 score samples to within 1.9e-14.
The preview applies edited-minus-reference values only to saturation, so
unchanged curves reproduce the approved score exactly. Endpoints are locked;
interior nodes can be added and use septic interpolation with zero first,
second and third derivatives at each node. Editing the recorded saturation
does not change the separate rehearsal-page palette overlay or offline render.

The server checks the approved score and saturation evidence hashes, rejects
forged reference nodes and overlapping edited scene saturation curves, and
does not overwrite the score. The editor should preserve an existing user
edit and report the conflict rather than silently replacing it.

```powershell
.venv/Scripts/python.exe scripts/lateralus/recover_global_saturation.py
cargo test -p runtime_core --lib choreography_global_brightness
node scripts/lateralus/check_global_saturation_http.mjs http://127.0.0.1:3247
```

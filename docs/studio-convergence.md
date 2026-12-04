# Studio convergence

The next milestone is a new song authored from an empty native project. In the
GUI, import audio, arrange timing and automation, route an audio signal, frame
a landmark, seek, save, reopen, and export. Use Lateralus to check historical
replay, and a different song to check that the workflow needs no song-specific
scripts or recovery data.

## One authored performance

The native editor edits a versioned project. Rust compiles it to
`CompiledProject` and evaluates it at musical transport time for preview,
seeking and export. Keep authored controls and persistent routing in that
project. Reuse the continuous trajectory and retargeting work in #355 and #358
through this path. A separate performance score can remain a reproducible
experiment without becoming a second Studio format.

Scale and Twist express the desired change to a marked Julia return. The Map
Surface metric determines route shape and pace. The executed trajectory
determines the instrument state at any instant. Keep these separate when
integrating #364 and #308. Preserve the saved meaning of earlier projects.

The 2026-12-03 owner decision adopts sensitivity for new native choreography.
Native v6 makes it the default and integrates the authored/routed Shore
permeability limit with the shared Scale/Twist path. Metric changes recompile
that path, keep authored arrivals, and reconcile coupled handles as one document
transaction. Prepared audio, point-of-interest tracking, seeking and export use
the same compiled performance. Earlier saved paths keep their geometry until an
explicit adoption edit. Camera-aware pixel pacing is not a prerequisite for this
workflow. The next acceptance task is authoring the new song in this editor.

## Retirement order

| Area | What can go | Evidence needed for the next deletion |
| --- | --- | --- |
| Debug Cockpit | The standalone browser entry is retired. | Port any diagnostic still needed in Studio to the relevant native inspector, or keep it as an offline check. Check the shared debug snapshot and parity consumers before removing those contracts. |
| Legacy Physics | Retire force-driven authoring as the Studio workflow. | Native Map paths and splines still import manifold code. Extract shared geometry and preserve old project replay before deleting force-only code from their dependency chain. |
| Legacy controllers | Keep them outside the Studio workflow. | Trace live React, WASM, Python training and parity consumers before changing a controller version or deleting bindings. |
| Python ML | Defer new training work while the instrument and action space settle. | Resume against the same typed instrument interface used by the GUI. |

## Integration and compression

Use #320, #326, #327 and #328 to make one editor for routing and automation.
Use #295, #312 and #313 to verify authoring and export. Treat #342 and #308 as
integration work against that editor, with explicit compatibility for old
projects. Keep 3D research independent of the new-song milestone.

Land compression work where a saved or transferred representation can be
smaller and still reproduce the performance. Compare size, seek cost and output
fidelity against the existing representation. For landmark checkpoints, use
the identity, refusal and arbitrary-seek checks from #354 before generalizing
to other project state.

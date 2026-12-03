# Portable choreography project: proposal

The implemented [native project workflow](../../project-format.md) now covers
ordinary authored projects, New/Open/Save/Save As, portable/performance/video
export, lazy media preparation and recovery. It reuses the typed Rust routing
document and does not require the Lateralus evidence described below. This older
proposal remains scoped to preserving/reproducing the recovery environment; it
is not the native `.fractalsync` specification.

This is a design proposal, not a description of an implemented file format.
The goal is to reopen the same editable choreography and preview it with the
same performance and evidence on another machine.

## What exists

- `Automation` version 1 in `runtime-core/src/choreography.rs` is an edits
  overlay. It has reference-score and optional audio/bands hashes, timed scenes,
  lanes, routes, crossovers and a few recovered special controls. Its scene
  objects have time ranges but no persistent names or cue identifiers.
- The rehearsal score is a separate JSON document with a frame clock, cues,
  and recorded frame values. Some recovered controls currently rely on that
  recorded reference or separate hash-bound evidence traces.
- `scripts/lateralus/serve.mjs` receives the score, studio audio and band
  file as separate command-line paths and exposes other evidence from local
  repository locations. A v1 `offline_render` special case records a time
  range and an asset ID but does not itself resolve the asset or describe
  its synchronization.
- The editor downloads the v1 overlay as JSON and autosaves it in browser
  localStorage keyed by the reference, band and audio hashes. That is useful
  for recovery on one browser, but it is not a portable project.

## Suggested first format

Use an ordinary directory containing a versioned JSON manifest and referenced
files. Make a single-file archive an import/export option after the directory
form works; both should represent the same manifest and asset identities.
Keep the existing v1 overlay as a child document while its controls migrate,
instead of inventing a second competing representation for the same edits.

```text
My project/
  project.json
  choreography/edits.json
  reference/score.json
  evidence/...
  media/...                 # optional files the user chose to include
  cache/...                 # optional regenerable analysis
```

The manifest needs, at minimum:

1. A format identifier and version, project ID and title. Version the project
   container separately from the child Automation schema and analysis data.
2. A performance entry: audio asset ID, content hash, time origin and
   duration, plus cue IDs, names and times. A studio performance and a live
   take must not share one timing map merely because they are the same song.
3. References to the editable Automation document and the immutable recorded
   score, including exact-byte SHA-256 hashes. Until recovery is complete,
   the recorded score is required to reproduce this project; do not call it a
   disposable cache. Record the frame rate and time units explicitly.
4. An asset table mapping stable IDs to role, SHA-256, byte size, media type
   and a relative location when bundled. An external location can be absent
   or unresolved; the user can locate a matching file by content hash. Hashes
   identify bytes, not a particular path or filename. Preserve referenced
   JSON bytes when validating existing hashes; reformatting changes them.
5. Explicit provenance for recorded evidence layers and their dependencies:
   reference hash, source audio/features hash where relevant, algorithm and
   version, frame range and whether the result is recorded, recomputed or
   noncausal. A selected CycleBank phase is performance-specific; it must not
   silently become a live input when a different take is loaded.
6. Renderer and analysis compatibility information sufficient to reproduce
   the result: engine/feature versions, relevant shader or processor version,
   and analysis recipe and parameters. Caches should be keyed by source hash,
   algorithm/version, parameters and timebase. A cache is disposable only if
   its source and recipe are available; otherwise identify it as required
   evidence rather than promising it can be regenerated.
7. Optional offline-render entries by asset ID, including the score time
   interval, media start/timebase, renderer characteristics and handoff
   metadata needed to match the surrounding shot. An ordinary live preview
   can explicitly omit the clip; an export configured to use the offline shot
   must have its matching asset. Do not present a missing deep-zoom clip as a
   successfully reproduced export.

The project should carry authored values, routing and editable curves as
controls become recoverable. It should also be able to retain an explicitly
labeled recorded layer when the original control is not known. A project must
never infer a gain from final frame values and present the guess as original.

## Loading and saving

On load, validate the format version and asset identities, resolve relative
paths within the project, and report which required assets or optional
capabilities are unavailable. Do not silently substitute a different audio
take or a cache for a different reference. Preserve unknown supported-version
fields when round-tripping, or refuse a write that would discard them. Reject
unsupported newer major versions and use explicit migrations for older ones.

Save a new manifest and child documents atomically, keeping the previous
project recoverable if a write fails. Autosave is a convenience, separate from
the explicit project save/export. Keep the original recording and recovered
reference immutable; edits should remain reversible and attributable.

For an initial implementation, import the current v1 edit JSON plus the
existing score and studio audio into the directory form, reopen it, and verify
an unchanged full-score preview against the current reference. Then test a
changed control, missing/relinked audio, mismatched hash, absent offline clip,
and a project moved to a different directory. A model-free runtime and ONNX
inference should consume the same underlying Rust control semantics, but this
project file need not prescribe how the Player learns a song.

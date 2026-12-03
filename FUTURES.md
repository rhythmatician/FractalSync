# Preserved Futures

These are plausible future paths recorded for later review. They are context for
architectural checkpoints, not active backlog items or requirements to build
speculative abstractions. Promote a path into implementation work only when its
trigger is real.

| Future path | Classification | Trigger | Resolution |
| --- | --- | --- | --- |
| Switchable side-panel views | deferred capability | Editors need to switch between lane controls and another workspace view without losing context. | Let the user choose the side-panel view while preserving the selected lane and each view's state. Keep view choices separate from the choreography document and playback. |
| Reuse live score following across the setlist | deferred capability | A visualization or performance tool needs to follow live renditions of songs in the setlist. | Train and validate score following on multiple performances of each song, starting with Lateralus. At runtime, follow causal audio against the score for the song selected from the setlist. Expose song position, section and repeat occurrence, beat phase, and tracking confidence independently of the renderer so Julia choreography, other visualizers, and performance tools can use them. Evaluate tracking on held-out performances separately from the cues it drives. |
| Human VJ and collaborative performance | deferred capability | A live VJ wants to perform with FractalSync, or playability research (#186) establishes a concrete need for performance-oriented input. | Preserve the canonical Controls seam between performer and instrument. Mandelbrot Pro Skater (#111/#121) is the existing manual-control precedent. Consider MIDI/OSC adapters for manual performance and human artistic direction with PlayerPolicy handling finer-scale choreography. Resolve control ownership/arbitration only when collaboration is needed; reuse authoritative Physics and Julia presentation. Recorded human performances may also support imitation/preference learning and artistic evaluation (#187). No new adapter, abstraction, or training requirement now. |
| Live performance-aware choreography | deferred capability | A studio-authored project is used with a live rendition. | Follow the setlist performance using causal audio and bind selected choreography cues to estimated song position, beat phase, repeat occurrence, and confidence. Define which processors require live inputs and evaluate timing on held-out performances. |

# FractalSync glossary

One concept, one name. These terms are fixed; use them identically in code, docs, and
discussion.

| Term | Meaning |
|---|---|
| **The Map** | The Mandelbrot set, the connectedness atlas of the quadratic Julia family `z² + c`. |
| **Map Surface** | Geometry over the complex parameter plane whose metric measures motion cost and informs routes or timing. It includes regions Inside and Outside The Map. It does not prescribe a force law. |
| **c** | The current position on The Map; selects which Julia set fills the screen |
| **Inside** | c within The Map → the Julia set is connected |
| **Outside** | c beyond The Map's edge → the Julia set is disconnected dust |
| **The Shore** | The infinitely detailed edge of The Map; the richest visual structure |
| **Section** | A stretch of song with consistent character |
| **Transition** | The moment one Section hands off to another; listeners sense it 1–2 s early |
| **Energy** | Loudness of the music |
| **Brightness** | High-frequency wash (cymbals, high guitar) vs low-frequency dominance (floor toms, low Drop D) |
| **Momentum** | The persistence of a motion phrase. In legacy Physics this means velocity carried by the force integrator; trajectory execution preserves derivative state without requiring that mechanical model. |
| **Acceleration** | The second time derivative of an executed trajectory. Its continuity is part of the motion contract; musical Energy need not act through an acceleration force. |
| **Jerk** | The third time derivative of an executed trajectory. New continuous performance paths preserve it at joins and retargets. |
| **Jitter** | Historical name for fast, small, note-level articulation. It must compose continuously with the executed phrase and does not permit instantaneous displacement. |
| **Player** | The model; has super-human reaction time and a control surface unconstrained by human hardware |
| **Controls** | Performer or Player inputs selecting destinations, gestures, timing, and modulation. Throttle, steering, and impulses belong to legacy control versions. |
| **Trajectory executor** | Rust authority that evaluates continuous motion and preserves position, velocity, acceleration, and jerk when an active trajectory is retargeted. |
| **Physics** | Legacy force-based execution, including friction, inertia, and the Manual Flight log bowl. It remains available for historical replay and unmigrated consumers; it is not required for new trajectory execution. |
| **Hands off** | No new performance commands. The active execution policy continues or settles the phrase continuously; silence and signal loss can select that policy. |
| **Signal processor** | A choreography component that converts input signals into output signals. A crossover outputs bands and an RMS detector outputs a level envelope. |
| **Modulation route** | A connection that maps a signal to a contribution on a destination control. Its input gain sets the amount sent to that destination. |
| **Base automation** | The authored curve for a choreography control before modulation contributions are applied. |
| **Visual brightness** | The rendered image intensity controlled by choreography. |

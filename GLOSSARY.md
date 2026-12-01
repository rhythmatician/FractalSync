# FractalSync glossary

One concept, one name. These terms are fixed; use them identically in code, docs, and
discussion.

| Term | Meaning |
|---|---|
| **The Map** | The Mandelbrot set — the atlas of every possible Julia set |
| **Map Surface** | The position–scale surface over the complex parameter plane, with the intrinsic metric that measures the Player's motion. It includes regions Inside and Outside The Map. |
| **c** | The current position on The Map; selects which Julia set fills the screen |
| **Inside** | c within The Map → the Julia set is connected |
| **Outside** | c beyond The Map's edge → the Julia set is disconnected dust |
| **The Shore** | The infinitely detailed edge of The Map; the richest visual structure |
| **Section** | A stretch of song with consistent character |
| **Transition** | The moment one Section hands off to another; listeners sense it 1–2 s early |
| **Energy** | Loudness of the music |
| **Brightness** | High-frequency wash (cymbals, high guitar) vs low-frequency dominance (floor toms, low Drop D) |
| **Momentum** | c's built-up velocity; the product of sustained acceleration; slow to build, slow to stop |
| **Acceleration** | Driven by Energy; directionless — a magnitude, not a heading |
| **Jitter** | Fast, small, note-level displacement layered on top of Momentum; expresses individual notes without disturbing inertia |
| **Player** | The model; has super-human reaction time and a control surface unconstrained by human hardware |
| **Controls** | The inputs a human could plausibly operate in real time (throttle, steering, taps) |
| **Physics** | The world's default behavior: friction, attractors, Momentum carry |
| **Hands off** | Silence; the Player stops pressing, Physics runs its defaults |
| **Signal processor** | A choreography component that converts input signals into output signals. A crossover outputs bands and an RMS detector outputs a level envelope. |
| **Modulation route** | A connection that maps a signal to a contribution on a destination control. Its input gain sets the amount sent to that destination. |
| **Base automation** | The authored curve for a choreography control before modulation contributions are applied. |
| **Visual brightness** | The rendered image intensity controlled by choreography. |

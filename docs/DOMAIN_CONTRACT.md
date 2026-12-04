# FractalSync — Visualizer Domain Contract

> Confirmed 2026-08-24 with the Domain Expert; motion architecture amended by the
> repository owner on 2026-12-02. This document is the design authority for the
> visualizer's behavior. Implementation must serve this contract, not replace it.
> The December amendment makes continuous trajectory execution the destination
> architecture and removes force simulation as a prerequisite. Historical replay
> remains versioned and unchanged. See [ADR 0005](adr/0005-trajectory-execution.md).

## Purpose

FractalSync is a live music visualizer that performs as a **fifth member of the band**.
It renders morphing Julia sets driven by a learned model ("the Player") that listens to
the music in real time and steers the visual world in response. The intended experience
for the audience: a sober acid trip — the song's gloom lands as visual gloom, the song's
transcendence lands as euphoria and weightlessness. Built for live performance by a
Tool tribute band.

## Glossary

The domain vocabulary is defined in [GLOSSARY.md](../GLOSSARY.md).

## The world (facts)

- The Map is the Mandelbrot set, the connectedness atlas of the quadratic family
  `z² + c`. Selecting c selects the Julia set in that family.
- Inside The Map, the Julia set is **connected**. Outside, it is **disconnected dust**.
- The Shore holds the richest structure and is infinite — the visual wealth lives there.
- The Map Surface gives motion a geometric cost. Its metric, signed Shore
  semantics, trajectory planning, and trajectory execution have distinct roles.
- Continuous trajectory execution owns motion. The Player or authored score can
  choose destinations, gestures, timing, and modulation; the executor preserves
  the required continuity when those choices change.
- Force, gravity, friction, and inertial energy accounting are optional models,
  not obligations of the instrument. The current Manual Flight log bowl and
  force integrator remain legacy consumers during migration.
- There is no universal `|c| < 2` playable-domain limit. A geometry provider or
  local chart may have a smaller declared validity domain; the approved
  Lateralus choreography includes the far-exterior target `c = -10`.
- The music has two axes: **Energy** (loudness) and **Brightness** (spectral character).
- Songs are built from Sections; a Transition is the handoff between them, and
  listeners feel it coming a second or two before it lands.

## Obligations (the visualizer shall…)

1. **Perform live** off the band's sound, amplifying the song's emotion: gloom lands as
   gloom, transcendence lands as euphoria and weightlessness.
2. **Brightness governs realm**: bright music → c Outside (disconnected dust); dark
   music → c Inside (connected).
3. **Energy governs distance from The Shore**: loud → c near The Shore; quiet → c far
   from it. The exterior has no mandatory radius-two resting orbit.
4. **Energy shapes motion and phrasing.** Sustained builds can accumulate motion
   and carry a phrase across The Map. This need not be implemented by acceleration
   forces, stored mechanical momentum, or friction.
5. **Note-level articulation remains continuous.** Fast, small gestures may express
   individual notes while preserving the longer phrase. Their composition must
   preserve the continuity required of the executed output.
6. **Hands off has a continuous execution policy.** An active trajectory may
   complete, continue a chosen phrase, or settle through a planned transition.
   Silence does not require a force integrator, an instantaneous stop, or a fixed
   attractor. The policy remains part of the instrument's authored or learned
   behavior.
7. **The Player anticipates Transitions** from the information available so far and
   steers c across The Shore so the connected↔disconnected change lands on the
   musical Transition. The morphology may change dramatically while the executed
   parameter trajectory remains continuous.
8. **The Player is super-human**: reaction time beyond human, control surface
   unconstrained by human hardware, and knowledge of the band's style, having studied
   live and studio recordings of the set list.
9. **Signal loss is hands off.** The world recovers within seconds of the signal
   returning, matching the audience's own recovery.
10. **New continuous performance paths are C³.** Position, velocity, acceleration,
    and jerk remain continuous at joins and live retargets. This applies to the
    final composed motion, including its clock and modulation, and to continuous
    presentation controls. Initialization and offline seeking are separate
    operations. Continuity does not impose a universal derivative-magnitude limit
    or a requirement that rendered pixels remain similar across a bifurcation.

## Migration status

The first trajectory implementation provides a Rust-owned, versioned Cartesian
parameter path and causal retargeting, exposed through shared bindings and an
explicit rehearsal audition. It does not establish C³ behavior for all existing
consumers. Live Patchbay, Manual Flight, audio modulation, camera, and other
presentation paths migrate separately. The approved Lateralus replay remains the
default historical reference; a new path must be selected explicitly for comparison.

The Map Surface remains available for costs, route selection, and timing. Scale
and Twist should describe one shared intrinsic path when the planner is developed;
independent coordinate splines do not by themselves satisfy that requirement.

## Design discipline

Every Control must have a useful real-time interpretation for a performer. A
destination, gesture, timing curve, or modulation amount can meet that requirement
without being a throttle, impulse, or gravity control. The learned Player and human
authoring tools share the same execution semantics.

## Open technical decisions (deliberately black-boxed here)

These were set aside during the domain session and need full technical treatment:

- How the Player learns **anticipation** (reading the song ahead)
- How Brightness selects and times transitions between Inside and Outside
- The exact control surface exposed to the Player
- The reward/loss design that encodes this contract for training

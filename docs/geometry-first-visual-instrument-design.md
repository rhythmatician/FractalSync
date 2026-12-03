# Geometry-First Visual Instrument Design

## Foundational philosophy

A visual instrument is defined by the organized space of visual phenomena it can produce and the meaningful transformations available within that space.

Rather than mapping audio measurements directly onto rendering parameters, we investigate the intrinsic geometry, topology and dynamics of a generative system, making its expressive possibilities accessible to a performer.

Musical visualization then becomes the composition of trajectories through this space, allowing musical relationships to be expressed through corresponding visual relationships.

The objective is to create instruments capable of visual phrasing, thematic development, anticipation, transformation and resolution, with sufficient coherence to be performed by either a human or a learned Player.

This is a design philosophy motivated by FractalSync's development and the authored Lateralus rehearsal. It is not a new runtime contract, a replacement for the [Domain Contract](https://github.com/rhythmatician/FractalSync/blob/main/docs/DOMAIN_CONTRACT.md), or a claim that all successful visualizers must use this approach.

The motion architecture was amended on 2026-12-02: continuous trajectory
execution is the destination for the instrument, and force simulation is optional.
[ADR 0005](adr/0005-trajectory-execution.md) defines that decision and its staged
implementation. Existing force-driven consumers and the approved recorded
Lateralus replay retain their historical behavior during migration.

## The generator is only half the instrument

A rendering equation tells us how to produce a visual object at a particular configuration. The family of objects it generates, and the relationships between those objects, tell us what a performer can express.

An arbitrary audio-to-parameter mapping can make a rendering respond to music without understanding what the resulting change means. It can move quickly through a sensitive region, barely change the image in an insensitive region, destroy a recognizable motif, or cross a qualitative transition accidentally. Smoothing the parameter values does not by itself solve these problems. A smooth trajectory in arbitrary numerical coordinates need not be a perceptually smooth or musically coherent trajectory.

Geometry-first design begins by studying the generative family. Where are its characteristic phenomena? Which configurations are related? Which transformations preserve an identity, and which change it? How does a small movement affect the visible result? What paths are available between meaningful destinations?

The aim is to expose useful, repeatable expressive actions rather than merely a collection of adjustable parameters. Direct modulation remains valuable when it articulates a chosen visual idea.

## Why the quadratic Julia family is such a good instrument

For $f_c(z)=z^2+c$, the complex parameter $c$ selects a dynamical system, and $z$ is a point in its dynamical plane. The Map (the Mandelbrot set) is a connectedness locus and a structural atlas for this particular family, not the space of every possible fractal. Its hyperbolic components organize attracting periodic behavior; the Shore is the boundary between connected and disconnected Julia sets. Component relationships, conjugation symmetry and nested structures supply natural material for composition.

FractalSync treats $c$ as a location on the Map Surface with a shared geometric
meaning. The metric measures movement cost and attempts to condition visual
sensitivity across scales. Trajectory planning can use it to select routes or
timing, while the executor preserves continuity of the motion actually performed.
Controls let the Player choose destinations, gestures, and phrasing. Persistence
and continuous hands-off behavior can be encoded in those trajectories without
requiring a force integrator. The metric is a geometrically motivated candidate,
not an established exact perceptual metric. Both its sensitivity eigenvalues and
its playability remain empirical questions.

The distinction between the Map and the Julia dynamical plane is equally important. A camera can follow a marked point of interest while $c$ changes. Recentring, zooming and rotating the view can preserve composition without freezing morphology. The landmark's continuation, its artistic framing and its perceptual identity are distinct problems. This exposes an additional expressive capability: the performer can change the underlying system while retaining the focus of a visual phrase.

## Structural atlas, expressive metric, execution and landmarks

A general visual generator can be described locally as $F:\mathcal P\to\mathcal V$, where $\mathcal P$ is its configuration space and $\mathcal V$ is an observable visual space. Several different kinds of structure matter:

- **Structural atlas:** regimes, qualitative transitions, symmetries, hierarchies, recognizable configurations and relationships between them. This answers what can be expressed.
- **Expressive geometry:** local direction-dependent sensitivity, distance and path length. This answers how much a movement changes the result and in which way.
- **Execution and reachability:** admissible controls, continuity, constraints, costs, time scales and feasible paths. This answers what can be performed, and how. A system with genuine physical state may require dynamics; an authored parameter trajectory need not.
- **Landmark identity:** marked features, correspondence across configurations and framing relative to those features. This answers what can remain recognizable through change.

These need not be four separate software modules. They are distinct questions that should not be collapsed into one arbitrary parameter distance.

If $F$ is differentiable and visual changes have a local positive-semidefinite weighting $W$, a candidate pullback tensor is

$$
G(p)=DF_p^{\mathsf T}W(F(p))DF_p,\qquad
v_{\mathrm{visual}}=\sqrt{\dot p^{\mathsf T}G(p)\dot p}.
$$

$F$ may encode selected visual observables rather than pixels. The tensor measures their infinitesimal weighted changes. Its meaning depends on the representation, weighting, presentation and observer. It can be anisotropic or degenerate; it defines a Riemannian metric only under suitable positive-definiteness and regularity hypotheses. A scalar normalization cannot in general correct unequal directional sensitivities. Singularities and discontinuities may call for local charts, stratified models or explicit transition rules rather than a single smooth metric.

An expressive metric does not identify interesting destinations, establish that a
chosen execution policy can reach them, or decide the artistic meaning of a
trajectory. A useful visual instrument needs enough of all these structures to
support intentional motion.

## Choreography as correspondence between relationships

The musical objective is not simply to make each isolated sound produce a visible change. Musical material has relationships across time: recurrence, phase, hierarchy, symmetry, contrast, variation, tension and resolution. Seek visual relationships that can carry the corresponding musical structure.

| Musical relationship | Candidate visual realization |
| --- | --- |
| Periodicity and polymeter | Recurrent gestures and interacting cycles |
| Motif and thematic development | Recognizable configuration and controlled deformation |
| Transformed reprise | Symmetry-related or otherwise recognizable return |
| Modulation | Movement between structural regimes |
| Anticipation and resolution | Preparation, traversal and arrival at a meaningful target |
| Hierarchy | Nested structure and progressive revelation |

These are hypotheses for composition and perceptual evaluation, not universal correspondences. The strongest opportunities occur where both systems already possess a relevant mathematical structure. A correspondence can be mathematically real without being perceptually legible; that distinction must be tested.

A useful special case separates the geometric gesture from its execution clock. If $\gamma:[0,1]\to\mathcal P$ is a path and $s(t)$ is its progress, then

$$
p(t)=\gamma(s(t)).
$$

The path specifies the visual development; the time parameterization specifies
its phrasing, speed, pauses and arrival. A reprise can reuse the gesture with
another clock or a structure-preserving transformation. The continuity contract
applies to the composed motion $p(t)$, including changes of clock and live
modulation. A C³ retarget preserves the current position, velocity, acceleration,
and jerk. Smooth coordinate lanes, sampled positions, or a smooth spatial metric
do not independently establish that guarantee.

In a stateful generator, a geometric path alone may be insufficient: a gesture
may instead be a feedback policy with state, phase and termination conditions.
Such a generator can impose additional dynamic constraints. FractalSync's direct
parameter executor does not acquire a force law merely because its planner uses
a metric. Scale and Twist should describe one shared intrinsic path; the initial
Cartesian execution kernel is a foundation for that planner, not a replacement
for the geometry or a claim of geodesic optimality.

Regularization modulation also depends on how the metric is consumed. Changing
the regularization floor changes the measured cost of a fixed trajectory. It
changes motion only when a planner or timing policy uses that cost to select
future execution. Such a replan must preserve the executed jet. Mechanical work
terms derived for a particular time-dependent Lagrangian do not automatically
apply to this kinematic contract.

Music can select the destination, shape the trajectory, articulate its execution, or provide the context that makes a transition meaningful. Audio-reactive accents and slower thematic organization are compatible and should reinforce each other.

## Lateralus: the concrete reference

The [authored studio choreography](https://github.com/rhythmatician/FractalSync/blob/main/docs/research/lateralus/choreography.md) ([PR #287](https://github.com/rhythmatician/FractalSync/pull/287)) gives a specific example of these principles:

- Fibonacci phrase sizes select period lobes. Rests provide time for travel along approximate Map Surface geodesics.
- The conjugate sequence in the second verse and pre-chorus is a transformed reprise with a natural symmetry of the quadratic family: conjugating $c$ conjugates its Julia set.
- The instrumental gestures use audio to articulate chosen motion, including the scored 5-against-6 bridge pulse, bass-driven scaling and a four-bar gesture over slower drift.
- The finale begins from a desired compositional reveal and works backward to a smaller eye on the arm of a larger spiral. The subsequent pullback reveals the enclosing structure.
- The sparse-dust ending reaches `c = -10` and frames two clusters as a balanced composition. It establishes an authored exterior destination; a legacy local chart's radius-two limit is not an instrument-wide limit.

The rehearsal is evidence of what deliberate human choreography can express with
this family. It is not a controlled comparison against other visualization
methods, proof of audience-wide perceptual effects, or proof that the causal
Player can already reproduce it. Its approved recorded replay remains unchanged.
The new continuous seed-path audition is a separate comparison, not a claim that
all recorded motion, camera commands, or audio modulation already satisfy C³.
Live alignment and adoption by the learned Player remain open.

The [landmark continuation research](https://github.com/rhythmatician/FractalSync/blob/6331c0936337c903f62406833cba104397ff8c38/docs/research/julia-poi-tracking.md) ([PR #288](https://github.com/rhythmatician/FractalSync/pull/288)) demonstrates another benefit of studying intrinsic structure. Periodic points and noncritical preimages admit local analytic continuation under the stated simple-root conditions; a period-two branch near the rehearsal seed has a finite certified motion budget. Branch collisions and monodromy obstruct universal tracking guarantees, and camera similarities do not freeze changing return multipliers. The smaller visual eyes are not yet identified with certified dynamical landmarks. Positional stability and recognizable morphology require separate evidence.

## Beyond fractal geometry

The general object is the organized space of controllable visual behavior. It need not be a two-dimensional parameter plane, a smooth manifold, or a fractal.

For a stateful generator, a more appropriate model is

$$
\dot x=f(x,p),\qquad \dot p=g(x,p,a),\qquad V=R(x,p),
$$

where $x$ is internal state, $p$ is configuration, $a$ is a control and $V$ is the rendered observable. Discrete, stochastic and hybrid systems have analogous formulations. Memory, initial conditions, attractor basins, hysteresis and finite transition times can matter. A parameter regime diagram alone may not describe the reachable visual behavior. The relevant atlas may include state, branch identity and history.

| Candidate instrument | Structural organization to investigate | Potential gestures |
| --- | --- | --- |
| Reaction-diffusion | Pattern regimes, attractors, history dependence | Branching, splitting, propagation, dissolution |
| Coupled oscillators | Synchronization regimes, phase relationships, coupling graph | Phase-locking, interference, rhythmic competition |
| Resonant surfaces | Eigenmodes, symmetry, degeneracies, nodal structure | Mode continuation, modal transitions, deformation |
| Fluid and particle systems | Flow regimes, coherent structures, collective states | Vortex tracking, aggregation, dispersion |
| Procedural architecture and tessellation | Shape grammars, symmetry, hierarchical adjacency | Recursive reveal, growth, traversal, transformation |
| Learned generators | Validated latent semantics, reachability, correspondence | Semantic variation and motif recurrence |

These are candidates, not proposed implementation commitments. Each needs its own mathematical and perceptual investigation. Some may be best represented by a graph of admissible transformations rather than continuous coordinates. No assumption is made that they share the Map Surface metric or the Julia camera.

## Design discipline

1. Choose a generative system for the richness and organization of its behavior, not just the appearance of individual outputs.
2. Investigate its structural atlas before freezing the control surface. Find transitions, landmarks, symmetries, scales and reusable transformations.
3. Measure local effects and reachable transitions. Condition control where necessary, retaining genuine singularities and qualitative changes.
4. Develop persistent, composable gestures and test them by human performance before relying on learned choreography. A useful test is whether a performer can intentionally develop a visual theme without any audio mapping.
5. Connect musical relationships to visual relationships. Test matched and mismatched performances, recognizability, controllability and timing with human listeners/viewers.
6. Use validated instrument semantics to design the causal Player. Preserve the distinction between musical intelligence, selection of expressive gestures, their continuous execution and rendering. Where the generator has physical state, include its actual dynamic constraints.

Keep the interface as small as the expressive tasks allow. A sophisticated internal map does not require thousands of performer-facing controls. Conversely, a compact control surface is useful only if it makes the relevant visual behavior reachable. Complexity belongs where it improves the instrument's expressivity or reliability.

For FractalSync, retain Rust authority for shared runtime behavior under [ADR 0001](https://github.com/rhythmatician/FractalSync/blob/main/docs/adr/0001-rust-first-parity.md). Human-authored scores and learned performance may share the instrument without requiring identical control policies. Broader reuse of musical intelligence is a design opportunity, not a requirement to introduce premature abstractions or split repositories.

## Related work in FractalSync

- [#235](https://github.com/rhythmatician/FractalSync/issues/235): revelatory choreography and thematic development.
- [#186](https://github.com/rhythmatician/FractalSync/issues/186), [#190](https://github.com/rhythmatician/FractalSync/issues/190), [#191](https://github.com/rhythmatician/FractalSync/issues/191): playability, aesthetic vocabulary and visual legibility.
- [#161](https://github.com/rhythmatician/FractalSync/issues/161), [#171](https://github.com/rhythmatician/FractalSync/issues/171): metric conditioning and visual sensitivity.
- [#279](https://github.com/rhythmatician/FractalSync/issues/279): Fibonacci/Farey structural correspondence benchmark.
- [#289](https://github.com/rhythmatician/FractalSync/issues/289): interoperable musical intelligence, visual instruments and choreography.
- [#291](https://github.com/rhythmatician/FractalSync/issues/291)–[#296](https://github.com/rhythmatician/FractalSync/issues/296): landmark tracking, relative camera, discovery, visual stability, authored replay and recursive reveal.

The transferable contribution is the methodology: understand the generative system as an expressive world, make its intrinsic relationships playable, and compose musical relationships through the resulting instrument. The quadratic Julia family is our first concrete instance of that methodology.

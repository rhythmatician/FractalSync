# Established 3D fractal families: rendered interior screening

Research for [issue #283](https://github.com/rhythmatician/FractalSync/issues/283).
This follows the chamber and recursive-vault probes in drafts #336 and #338.
Those experiments established a useful first-person flight, but their geometry
did not meet the desired visual richness. This experiment starts from established
fractal formulas and published example cameras, then screens actual interiors.

**Current result:** Mandelbox is the strongest demonstrated candidate for detail
that survives approaching a surface. The pseudo-Kleinian/Menger hybrid gives the
most varied enclosing space among these selected scenes, but its iteration knobs
did not provide a detail-only refinement. Box/Surf and Box/Menger3 are useful
rounded and angular alternatives. These are judgments about the rendered scenes,
not a ranking of everything their formula families can produce.

![Four actual shader-rendered interiors](preview/candidates.jpg)

The directory is an offline diagnostic experiment under ADR 0001's diagnostic
capability. No training, Player, production renderer, audio pipeline or Rust
domain contract imports it. It does not select a replacement for the Julia
instrument or promote a new morphology-space geometry into authority.

## The four candidates

| ID | Candidate | Selected geometry and motion | Assessment of this scene |
| --- | --- | --- | --- |
| A | Mandelbox / Amazing Box | Source `Inside 1` camera; 18 iterations; scale `2.39128 + .025 sin(2πt)`; 1.5-unit flight with a small lateral arc. | Strong enclosed architecture and the clearest measured evidence of multiscale geometric detail. |
| B | Amazing Box + Amazing Surf | Experimental alternating Box/Surf, 24 stages; spherical Surf variant; Surf scale `1.5 + .006 sin(2πt)`; .1-unit forward flight. | Rounded cavities and nested circular recesses. The useful tested morph interval is narrow. |
| C | Amazing Box + Menger3 | Experimental Box/Box/Menger3 schedule, 32 stages; Box scale `2 + .04 sin(2πt)`; .08-unit flight. | Dense angular galleries and repeated apertures, with more mechanical regularity. |
| D | Pseudo-Kleinian/Menger | Source `New` preset; 11 outer / 5 inner maximum iterations; 1.8-unit curved flight with four continuously changing parameters. | The most varied selected space, combining bent pierced walls, lattice structures and rounded clusters. Fine detail is not established at arbitrary scale. |

The different world-unit travel lengths are not comparable physical distances.
Each scene has its own local scale and proximity to surfaces. All four use the
same lighting/material implementation and temporal sampling. A/B/C/D keep their
formula schedules and iteration counts fixed during the movies; only floating
parameters and camera position/orientation change.

For D the changes, relative to its source preset, are:

```text
C.x     += .085 sin(πt)
C.z     += .022 sin(πt)
Size    += .140 sin(2πt)
CSize.x += .020 sin(πt)
```

See [presets.json](presets.json) and [flights.py](flights.py) for exact cameras,
parameters and trajectories. See [SOURCES.md](SOURCES.md) for pinned primary
sources, mathematical adaptations, attribution and licenses. In particular,
the B/C sequences are our experiments; they do not reconstruct the unpublished
settings of the artist reference images.

## Answering the four screening questions for each family

| Candidate | Visual richness | Explorable interior | Continuous morphology | Rendering optimization evidence |
| --- | --- | --- | --- | --- |
| A | Passes our initial visual screen; demonstrated smaller geometry over a selected 64× approach. | A short surrounding-space flight and separate close approach are rendered. Unrestricted traversal remains untested. | Selected small scale sweep retains recognizable architecture; sampled joint camera/morph states remain outside the hit threshold. | Cheapest stage structure of this group by inspection; low primary step counts in the sampled path. Target-GPU cost is unknown. |
| B | Passes as a rounded, cavity-rich alternative. | Short passage demonstrated; broader connected travel not established. | Gentle change works in the selected small range. Larger sweeps need new screening. | Short fixed formula schedule, sphere/box folds and source-backed scalar derivative accumulation are amenable to specialization. No hierarchical culling implementation is demonstrated. |
| C | Passes as an angular, densely layered alternative. | Short interior gallery demonstrated. | The selected ±.04 Box-scale sweep is usable; wider exploratory sweeps approached or crossed the numerical surface. | Lowest mean primary step count here, but each DE executes a longer hybrid sequence. Steps alone do not rank wall-clock cost. |
| D | Strongest selected spatial variety, with some visibly smooth patches. | Longest selected traversal relative to its initial nearby surfaces; camera and morph were screened jointly. | Clear local transformation works on this exact trajectory. Altering travel timing or morph direction can put geometry onto the camera. | Fixed short loops and a compact procedural representation are useful. It has the heaviest primary-ray tail in this sample and lacks a demonstrated detail-preserving iteration LOD. |

“Passes” is our screening judgment, offered for artistic review. The evidence
does not establish a global navigable parameter domain, topology preservation,
certified clearance, an audience preference or a production frame rate.

## Detail: one positive result and one important negative result

### Mandelbox: actual 64× physical approach

![Fixed-FOV camera positions approaching the same Mandelbox surface](preview/mandelbox-detail.jpg)

The camera moves toward a selected surface point with **fixed FOV and fixed
morphology**, reducing remaining camera-to-target distance through:

| Approach factor | Remaining target distance |
| ---: | ---: |
| 1× | .91197944 |
| 4× | .22799486 |
| 16× | .05699871 |
| 64× | .01424968 |

The selected views reveal smaller holes and nested channels. This is camera
translation through the rendered 3D field, not enlargement of a previously
rendered image. It is a local result: another tested target increasingly showed
smooth ridges and was rejected.

An 18-versus-22-iteration check at these four exact cameras changed depth by more
than 1% at approximately .0024%, .0071%, .0293% and .1836% of common-hit pixels,
respectively. Median absolute depth changes were about 10⁻⁶ world units. This
supports stability of the demonstrated geometry over this range, rather than
proving an unlimited zoom or convergence of every possible view. Shading can be
more sensitive than depth, and finite precision and hit tolerance still limit
detail.

[detail-target.json](detail-target.json) records the selected point and trace;
[detail-presets.json](detail-presets.json) records the four exact cameras.
`sample_detail()` produces the smooth eight-second approach used for the movie.

### Pseudo-Kleinian: more iterations can change the space

At two selected flight states (`t=.33` and `.66`), changing the outer maximum
count from 11 to 15 changed depth by more than 1% at about **88.4% and 75.4%**
of common-hit pixels. It introduced substantial foreground geometry. At `.33`
the camera DE fell from about `.10246` to `.002973`.

Changing only the Menger maximum from 5 to 7 was effectively invisible in those
views. No common-hit pixels changed depth by more than 1%; median depth change
was zero. Therefore neither tested knob supports the claim “increase iterations
to keep adding smaller wall detail while preserving this architecture.” The
selected movie holds these counts at 11 and 5. Its fine structure is procedural
geometry, but smooth patches and finite cutoffs remain.

Run `parameter_tests.py` to reproduce the iteration comparisons. This question
must remain a selection criterion, given the earlier feedback about plain walls.

## Numerical observations

`diagnostics.py` renders 121 states per candidate at 320×180, samples the camera
DE at 401 times, and checks normals/shading at nine times. The checked report is
[evidence/final-screening.json](evidence/final-screening.json).

| Candidate | Mean primary ray steps | Largest per-frame p95 | Worst unresolved fraction | Minimum sampled camera DE |
| --- | ---: | ---: | ---: | ---: |
| A | 57.69 | 151 | 0% | .054986 |
| B | 68.14 | 158 | .001736% | .004036 |
| C | 51.79 | 105 | 0% | .014987 |
| D | 73.90 | 204 | .026042% | .009655 |

Across these samples there were no nonfinite primary outputs, hits at camera
distance zero, nonpositive camera-center samples, invalid-normal fallbacks or
nonfinite shading. The four detail-approach states were also finite; four of
129,600 pixels remained unresolved in the 16× view.

An unresolved ray exhausts its work budget before finding a surface or escaping.
It is recorded separately from a background ray. The beauty shader displays it
darkly, so a dark pixel must not be assumed to represent a genuine cavity.

These fields are **artist distance estimators**, not certified signed distances.
Positive camera-center samples are heuristic observations. They do not prove a
camera-radius or near-plane clearance, a continuously collision-free swept
volume, exact first intersections or preservation of free-space topology.
The pseudo-Kleinian field contains an absolute value and has no signed
inside/outside interpretation. Flight and morphology must be evaluated together.

## What the optimization probe actually established

At five matched states per family, a 256-step primary-ray cap removed less than
1% of primary DE calls while increasing unresolved pixels:

| Candidate | Primary DE calls removed | Worst unresolved fraction at cap 256 |
| --- | ---: | ---: |
| A | .039% | .199% |
| B | .833% | 1.231% |
| C | .094% | .208% |
| D | .789% | 2.207% |

A blunt cap reduction is a poor observed trade for these paths. Difficult pixels
consume the tail and are precisely the pixels that this change loses.

Disabling secondary shadow rays preserved primary ray counts and hit statuses.
Warmed beauty times fell roughly 19–26% in the test environment. Other software
rendering ran concurrently, so those ratios are indicative observations, not an
isolated benchmark. Normals use four DE evaluations per hit and the AO heuristic
uses six. Shadow work is bounded at 32 additional calls per hit; the exact
executed shadow-call counts were not instrumented.

### Fixed-schedule specialization: a measured improvement

`specialization_probe.py` compiles B/C's fixed family, stage count and stage
schedule as constants and replaces their verified identity rotations with an
identity matrix. The two scale uniforms remain dynamic. Across five states per
candidate, the RGB8 beauty buffers and complete RGBA32F diagnostic buffers were
exactly equal to the generic shader, including depth, ray steps and final DE.

Fifty warmed timing pairs per candidate alternated execution order at 480×270:

| Candidate | Generic median | Specialized median | Ratio of medians |
| --- | ---: | ---: | ---: |
| B | 330.26 ms | 155.82 ms | 2.120× |
| C | 254.77 ms | 121.05 ms | 2.105× |

Every tested state improved. This is evidence for removing unused flexibility
from a known formula schedule while retaining morph controls. It is still a
software-rendering experiment with concurrent load and synchronous readback;
the gain is not a prediction for an integrated GPU. The exact-match statement
applies to the tested states. [evidence/specialization.json](evidence/specialization.json)
retains the pairs and source hashes. `render.py --specialize` is an opt-in way
to use the same specialization; it rejects any frame that changes a frozen
control. The baseline comparison movies use the generic path.

The useful next engineering tests are lighting tiers, adaptive internal
resolution and carefully validated reuse.
Coherent rays, analytic derivatives/normals where practical, and projected-size
termination may help, but none is claimed as implemented here. Temporal reuse
needs explicit invalidation under camera motion and morphology. Increasing or
decreasing recursion must not silently change physical geometry or observations.
The bounds proved for the earlier contractive construction in #284 do not
automatically apply to these folds and inversions.

## Run the experiment

The tested environment is Linux with Python, NumPy, Pillow, Mesa surfaceless
EGL/OpenGL and ffmpeg. `native.py` uses a narrow ctypes foreign-function boundary
and reports the actual GL renderer. This environment reported **Mesa llvmpipe,
LLVM 19.1.7, OpenGL 4.5**. It is software rendering. No browser or target laptop
GPU was exercised.

From this directory, using the project's Python environment when available:

```sh
python -m pip install -r requirements.txt
python render.py A --out out/A
python render.py B --out out/B
python render.py C --out out/C
python render.py D --out out/D
python render.py A --detail --seconds 8 --out out/detail
python render.py D --still .33 --width 1280 --height 720 --samples 4 --out out/still
python diagnostics.py
python parameter_tests.py
python specialization_probe.py
python render.py B --specialize --out out/B-specialized
```

The native harness requires system EGL/GL libraries; they are not Python
dependencies. ffmpeg is required only for movies. Default movies are 960×540,
300 frames at an **encoded** 30 FPS, with two spatial antialiasing samples per
pixel. Encoding at 30 FPS says nothing about rendering 30 frames per second.
Each movie has a JSON sidecar with observed render times, shader hash, driver
identity and selected full-resolution diagnostic frames. The eight-second detail
movie contains 240 frames. The renderer uses fixed per-movie frame states;
there is no temporal image accumulation or optical-flow interpolation.

`screen.py` can render a JSON list of named presets with the common shader and
make a contact sheet. `render.py` warms the shader before measuring frames;
its timing includes synchronous readback and spatial-AA processing and excludes
movie encoding. It is diagnostic infrastructure, not a low-latency runtime.

## Remaining decisions

The next artistic decision is whether the preferred visual direction is the
deeply perforated Mandelbox architecture, the more varied pseudo-Kleinian space,
or one of the rounded/angular hybrids. The user should not have to decide the
formula mechanics or answer sixteen binary engineering questions.

Before any live implementation is selected, the remaining technical gates are
broader navigable routes, locally predictable morphology controls, appropriate
clearance authority, sustained multiscale detail, and measurement on the actual
integrated-GPU laptop. Stable 30 FPS remains a target; 60 FPS remains desirable.
Neither has been demonstrated here. No audio/VJ/ML integration or new Lean proof
is part of this experiment.

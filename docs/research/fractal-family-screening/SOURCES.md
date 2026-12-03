# Formula sources and scope of reproduction

This is an offline formula-screening experiment for issue #283. The four labels
identify formula families; they do not identify reproductions of an artist's
finished scene. Camera paths, morphology sweeps, materials, lighting and
ray-marching settings are ours unless a source preset is specified below.

## Pinned primary sources

| Source | Upstream file and revision | Local reference |
| --- | --- | --- |
| Mandelbox, optimized Buddhi/Rrrola (Jan Kadlec) estimator | [Fragmentarium Mandelbox.frag](https://github.com/Syntopia/Fragmentarium/blob/f0ff279de356d8d429db98e038ad5e18d21e8945/Fragmentarium-Source/Examples/Historical%203D%20Fractals/Mandelbox.frag) | [Unmodified source](provenance/Mandelbox.frag) |
| Theli-at's pseudo-Kleinian/Menger construction, implemented by knighty | [Fragmentarium PseudoKleinianMenger.frag](https://github.com/Syntopia/Fragmentarium/blob/f0ff279de356d8d429db98e038ad5e18d21e8945/Fragmentarium-Source/Examples/Knighty%20Collection/PseudoKleinianMenger.frag) | [Unmodified source](provenance/PseudoKleinianMenger.frag) |
| Amazing Surf, proposed by Kali with additions by Luca GN/DarkBeam | [MB3D Amazing Surf.m3f](https://github.com/thargor6/mb3d/blob/26de069672c385e4c75e20b8a6cdfb21b3e86c82/M3Formulas/Amazing%20Surf.m3f) | [Readable description excerpt](provenance/AmazingSurf-description.txt) |
| Menger3 M3D, credited to Knighty | [Mandelbulber menger3_m3d.cl](https://github.com/buddhi1980/mandelbulber2/blob/ae4aa0002f76a8661b9c31376be320bec72eff14/mandelbulber2/formula/opencl/menger3_m3d.cl) | [Unmodified source](provenance/menger3_m3d.cl) |
| Amazing Box/Mandelbox, invented by Tom Lowe | [Mandelbulber mandelbox.cl](https://github.com/buddhi1980/mandelbulber2/blob/ae4aa0002f76a8661b9c31376be320bec72eff14/mandelbulber2/formula/opencl/mandelbox.cl) | Formula-stage cross-check |

[Fragmentarium's projection code](https://github.com/Syntopia/Fragmentarium/blob/f0ff279de356d8d429db98e038ad5e18d21e8945/Fragmentarium-Source/Examples/Include/3D.frag)
uses `FOV` as a projection-plane multiplier. With vertical image coordinates in
`[-1,1]`, the vertical angle is `2*atan(FOV)`. The values copied from its presets
are therefore neither degrees nor radians.

## What each candidate reproduces

| Candidate | Geometry and source preset | Deliberate differences |
| --- | --- | --- |
| **A: Mandelbox** | Fragmentarium's **Inside 1**: scale `2.39128`, minimum radius squared `.25`, identity rotation; source eye `(-1.16945,-1.12305,-2.79412)`, target `(6.16354,-1.00522,-2.00173)`, up `(-.619851,-.17831,.764193)`, FOV `.62536`. | The source preset uses **10** orbit iterations; this experiment uses **18**. The DE algebra is expanded from the source's packed `vec4` representation. Orbit coloring and rendering are ours; the flight adds camera translation and a scale sweep. |
| **B: Box + Surf** | Established Box and Surf stages, with the explicit experimental sequence **Box, Surf** repeated for **24 total stages** before any escape bailout. | Our parameters and camera path. Box scale `2.39128`, Surf scale `1.5`, minimum radius squared `.25`. Surf folds only `x,y`, uses **spherical** inversion, adds `c.yxz`, then rotates. The MB3D file offers spherical and cylindrical inversion and defaults to the cylindrical option. We use its spherical option without per-orbit-iteration scale variation and with identity rotation; the flight varies the Surf scale between frames. |
| **C: Box + Menger3** | Established Box and Menger3 stages, with the explicit experimental sequence **Box, Box, Menger3**, for **32 total stages** before any escape bailout. | Our parameters and camera path. Box scale `2`, Menger3 scale `3`, minimum radius squared `.25`, Menger translation factors `(1,1,1)`, zero pre-offset and identity rotations. The last incomplete three-stage cycle contains two Box stages. |
| **D: Pseudo-Kleinian/Menger** | Fragmentarium's **New** preset, including its original camera: eye `(3.31065,3.10625,1.5466)`, target `(3.30933,3.08269,1.55097)`, up `(-.0673774,.00207852,-.00917631)`, FOV `.4`. It retains maximum counts of **11** outer inversion/fold iterations and **5** inner Menger iterations. | Uniforms gain `PK_` prefixes; the source's vector-to-scalar cast is written explicitly as `z.x - MnOffset.x`; the inversion denominator is guarded by `1e-30`; loops are bounded at 32. The numerical formula and the preset's shape parameters remain intact at the baseline. The subsequent camera/morph trajectory and shading are ours. |

For B/C, every Box or Surf stage adds the original sample point (with the Surf
component swap); the Menger3 stage does not. Box/sphere fold scalars accumulate a
derivative magnitude estimate, with `+1` for point addition. The final B/C
rendering estimate is `length(z)/derivative`. These are formula-stage adaptations,
not ports of MB3D's full renderer, material system or every formula option.

D retains the source's infinity-norm outer bailout, squared-Euclidean inversion,
initial Menger z-fold at `1/3`, later z-folds at `MnOffset.z/3`, factor `0.5`, offset
and final absolute value. Its shell estimator is not interchangeable with an
ordinary signed distance. In particular, changing its iteration counts can
change the shape; the 11/5 counts are held fixed for the selected experiment.

All estimators are numerical rendering estimators. Neither their scalar values
nor positive sampled camera margins establish exact distance, collision freedom,
or topology preservation over an entire continuous morph.

## Artist references

[Lars Rotgers's 8K Fractals](https://8kfractals.com/) identifies **Forgotten Temple**
as Amazing Box, **Necropolis** as Box + Surf, and **Metal Dream/Hollow Cubes** as
Box + Menger3. The gallery supplied our visual targets and family names. It did
not supply the schedules, parameters or cameras used here, and none of its
images are included in this directory.

[Torsten Stier's Hybrid Pseudo-Kleinian gallery](https://www.imaginary.org/gallery/hybrid-pseudo-kleinian)
provided additional context. D uses the separately sourced Fragmentarium example,
not one of Stier's gallery presets. Their individual Creative Commons licenses
must not be conflated with the code licenses below.

## Licensing and attribution

The adapted `box.glsl`, `hybrid.glsl` and `pseudo.glsl` declare
`SPDX-License-Identifier: GPL-3.0-only`. The full GPLv3 text is retained in
[COPYING](COPYING). Preserve the authorship credits in the shaders and this file.

Fragmentarium's [upstream license note](provenance/Fragmentarium-LICENSE.README)
states LGPL 2.1 or GPL 3, with the Qt choice determining its application's license.
These standalone adaptations select GPL 3. The unmodified Fragmentarium snapshots
retain that source context. Mandelbulber's copied Menger3 source retains its
GPLv3 copyright/license header. MB3D's extracted description retains its original
[LGPL 2.1 license](provenance/MB3D-LICENSE.LGPL-2.1) and named authorship.

These notices apply to the identified research files and source material; they
do not change the license of FractalSync's other files. No production or training
code imports these experiments.

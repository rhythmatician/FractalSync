# Recursive chamber laboratory (#283)

Exploratory first-person rendering probe, not a production generator, a VJ control contract, or an accepted successor to the Julia renderer. Related to #283, #284 and the phyllotactic contact-map research in #333. The objective is to test inhabitable recursive space before investing in its formalization.

## Run

Open `index.html` in a local desktop browser with WebGL 2. No CDN, network, build, external libraries or model required. Play the guided journey, scrub it, disable continuous morphing to move the two parameters individually, switch between round and scalloped chambers, or compare full and reduced decorative detail. Free flight uses mouse drag to look, WASD, Q/E and Shift; it is deliberately **not** collision constrained. Press H to toggle the panel. Guided playback uses elapsed presentation time rather than a fixed advance per render; manual flight caps its update interval. This is a lab tool, not an audio-clock simulation. At the end of the finite journey the camera stops.

For deterministic offline evaluation, with Node 18+:

```sh
node export.mjs --check
```

Optional Linux Mesa desktop OpenGL/EGL harness (Python, NumPy, Pillow and Node):

```sh
python -m pip install numpy pillow
python render_native.py 960 540 24 --full-detail
python render_native.py 960 540 24
python render_native.py 640 360 300
ffmpeg -framerate 30 -i frames/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 19 flight.mp4
```

Use a fresh `frames/` directory or delete stale numbered PNGs before encoding a different frame count. `--round` renders the alternative round seed. `export.mjs` evaluates the geometry/mesh/shader portions of the local HTML and emits deterministic frames. The harness uses those exact meshes, instance transforms and shader bodies, changing only the GLSL version/precision syntax for desktop OpenGL. It is an offline developer diagnostic, not a browser substitute or a performance acceptance test. The Linux EGL script assumes a Mesa-compatible surfaceless context. Images and result JSON are generated locally and ignored by git.

## Construction

In local chamber coordinates, let four portal axes be

    beta_k = 0.30 + 0.47 k
    phi_k = k theta
    n_k = (sin(beta_k) cos(phi_k), sin(beta_k) sin(phi_k), cos(beta_k))
    q = 0.72 sqrt(1-r^2), s_k = q r^k, k = 0..3.

Child chambers are exact similarity instances with center `(1+s_k+0.15) n_k`, scale `s_k` and the local meridian frame as orientation. Each child enters through its south-pole cap of angular radius 0.52. Its parent portal radius is `a_k = s_k sin(0.52)`. The parent's cap is therefore at axial coordinate `sqrt(1-a_k^2)`; the child's entry plane is at `1+s_k+0.15-s_k cos(0.52)`. A finite hollow circular cylinder connects those rings. Each chamber has a spherical wall, optional inward scalloping (radial factor in [0.78,1] with a smooth zero-deformation neighborhood at the openings), and reusable rib/collar meshes. Apertures are fragment-shader cuts of triangulated shells; this is not a Boolean solid/void construction. At depth three the tree has 85 chambers and 84 connectors. Root entrance and leaf exits are closed. The probe uses four azimuthally phyllotactic directions with distinct polar angles, not the infinite spiral center sequence of #333. The four-branch sum of squared scales is at most the old countable area budget, but its contact map, Ford-circle limit and hyperbolic metric do **not** transfer automatically. This is an intentionally different interior construction inspired by the research.

The route follows address 1/2/0. Quadratic Bezier paths between inset points and chamber centers remain in the radius-0.6 ball by convexity. Straight passages follow the shared portal axis. Direction is continuous at the joins; the in-chamber frame uses minimal rotation from the incoming to current direction, with consistent transported initial up. Approximate intrinsic arc-length sampling uses 24 subintervals per segment, and a smoothly interpolated local scale controls fog/near plane through the connectors. It is not a formal C^3 trajectory contract. Morphology and route are evaluated together at the sample time; no prerecorded world-space trajectory or frame-to-frame simulation needed.

## Rendering and optimization

Four canonical meshes (wall, ribs, cylinder and toroidal collar) are reused through instanced indexed draws. All transforms are generated from the finite tree on the CPU. Frustum rejection uses conservative individual bounding spheres, not a hereditary subtree scheduler or occlusion culling. The ornament LOD skips rib instances when a projected-radius proxy is below 36 pixels; structural wall, connector and collar instances, camera, morphology and diagnostic state are unchanged. This is an experimental threshold, not a certified pixel error or continuous LOD transition. Scalloping modifies vertex positions and approximates normals by local centered differences in the vertex shader. No ray marching, path tracing, audio, training, or production code is involved.

## Clearance research: coarse bound versus hollow-shell bound

A solid capsule around the connector is conservative but unnecessarily excludes the hollow passage. For a sampled camera point with cylindrical coordinates `(rho,z)` relative to a connector of radius `a` and length `L`, its Euclidean distance to the ideal **lateral cylinder wall** is

    d_wall = hypot(rho-a, max(0,-z,z-L)).

The polygonal 28-sided cylinder lies within radial sagitta `a(1-cos(pi/28))` of that wall, so subtract that quantity for a lower bound on distance to the mesh. For a collar centered at axial endpoint `e`, its center circle distance is `hypot(rho-a,z-e)`. The torus mesh is contained in the `a(0.085+1-cos(pi/36))` neighborhood of the ideal center circle (minor radius plus major-circle chord sagitta). Subtract that quantity for a conservative collar lower bound. The refined diagnostic takes the minimum of these lower bounds over *all* connectors and collars, together with signed gaps to enclosing balls of chambers other than the currently traversed one(s), divided by the local camera scale. The original coarser capsule diagnostic is preserved as a comparison and excludes the active connector. The refined test includes the active connector. These bounds concern individual sampled camera points and ideal exact geometry assumptions, not all points between samples or certified IEEE arithmetic. Active chamber walls/ribs and shader-clipped apertures need separate clearance treatment. Negative capsule margin is failure of a sufficient test, not proof of a collision. Positive refined margin is not a complete camera clearance certificate.

## Evidence from local execution

`node export.mjs --check` evaluated 30 morphology combinations (r in {0.70,0.76,0.82,0.88,0.94}, theta in {60,90,110,137.5,165,175} degrees) at 201 path samples each:

| Diagnostic | Result |
| --- | ---: |
| Sampled camera states | 6,030 |
| Finite, unit, mutually perpendicular forward/up | all |
| Maximum pairwise overlapping nominal chamber balls | 0 |
| Minimum sibling cap angular gap | 12.8304 degrees |
| Minimum coarse unrelated-capsule margin / camera scale | -0.273221 |
| Minimum refined hollow-shell / other-chamber margin / camera scale | +0.257137 |

Matched 24-frame 960x540 sweep, scalloped geometry, all structural instances unchanged:

| Metric | Full ribs | Reduced ribs |
| --- | ---: | ---: |
| Total submitted triangles | 4,261,440 | 2,658,720 |
| Peak triangles in a sampled frame | 683,296 | 330,496 |

37.61% fewer submitted triangles, and the deterministic regression compares camera eye, projection/view matrix, portal directions, scale, stage and clearance diagnostics and non-rib instance data directly. No claim of equivalent pixel output. Warm median native software render times varied substantially between runs; operation counts are the useful portable result here. A 300-frame 640x360 journey was rendered and encoded as a 10-second 30-fps offline clip. Frame rate of the encoded movie is not live renderer throughput. Rendering was tested through native Mesa llvmpipe (LLVM 19.1.7); browser WebGL context creation was blocked by the managed environment, and browser interactive functionality still requires verification on a normal machine. The full JS module passed Node syntax checking. No full FractalSync build/test suite or Lean proof was run; no shared behavior changed.

## Research decision

The round chambers establish recursive interior travel and visible portal-to-portal transitions. The scalloped variant adds geometric morphing, but both are too repetitive and visibly simple compared with compelling Mandelbox/Kleinian artwork. Keep this as a control and experiment, not a selected generator. Four exits and a predetermined route do not demonstrate an architecturally rich world, unconstrained exploration, topology changes, arbitrary recursive descent or stable real-time performance on a stock iGPU. No navigation or perceptual metric has been validated. Abrupt ornament LOD, faceted holes and visible clipping seams need investigation. Prioritize more varied open chamber/vault/toroidal seeds, phyllotactic recurrence-driven arrangements and genuinely interconnected voids; compare a Klein inversion and Mandelbox baseline. Once a visually successful candidate exists, formalize local and swept clearance, hereditary bounds, rebasing and bounded-work scheduling. The hollow-shell bound is an example of a targeted mathematical shortcut motivated directly by the renderer experiment. The current Julia roadmap is unaffected.

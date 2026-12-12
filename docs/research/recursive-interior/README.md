# Multiscale perforated vaults (#283, follow-up to #336)

This experimental follow-up preserves the original 85-chamber tree, two morphology parameters, portal axes, connector placements and guided route, but replaces smooth chamber and connector surfaces with recursive geometry. Motivated by the owner's feedback on #336: the first-person travel felt right, but the small-scale walls lacked fractal detail. The earlier surface/ornament renderer is retained as a baseline toggle. No runtime, training, CI, formal-package, or production contract changes.

## Run / compare

Open `index.html` directly in a WebGL 2 desktop browser. No build, CDN, network or external assets required. Default: recursive vault walls, ordinary depth 4, adaptive depth. Toggle Recursive vault walls off for the earlier chamber geometry. Scrub or play the same guided flight; freeze morphology to vary scale ratio and twist separately. Select Micro-vault dive to approach a chosen wall recess in the terminal chamber, with eight extra generations along that address. This is a separately scripted close approach, not a route through an independently connected system of small habitable rooms. Free flight and the detail dive are unconstrained. The old-shell diagnostic is retained only as a baseline, not a clearance test for the replacement surfaces.

The isolated Node harness evaluates the same mesh and camera functions as the browser. For reproducible checks and optional Linux Mesa EGL rendering (Python + numpy + Pillow + Node + ffmpeg):

~~~sh
node export.mjs --check
python render_native.py 960 540 300 --depth=4 --output=flight-final
ffmpeg -framerate 30 -i flight-final/%04d.png -frames:v 300 -c:v libx264 -pix_fmt yuv420p -crf 19 flight.mp4
python render_native.py 960 540 180 --detail --output=focus-final
ffmpeg -framerate 30 -i focus-final/%04d.png -frames:v 180 -c:v libx264 -pix_fmt yuv420p -crf 19 detail.mp4
~~~

Optional `--baseline`, `--full-detail`, `--round`, `--depth=0..4`. Use fresh output directories for different configurations. `--resume` reuses existing PNGs of the correct size and verifies their PNG integrity; it assumes the **same source, configuration, frame count and sample times** as the interrupted render (not a content-addressed cache). Resumed frames have null timings. Browser WebGL is not verified in the managed environment; the tested EGL harness translates version/precision declarations to desktop GLSL and uses the same geometry and shader bodies. Node syntax and Python compilation checked.

## Recursive construction and counts

Start with a triangular planar chart A on an icosahedron face (20 root faces) or a triangulated cylindrical parameter domain (60 root triangles). Split by edge midpoints into three corner triangles and a central inverted triangle H. About its centroid contract H by 0.76 to B. Connect H to B with two actual triangulated reveal strips: a narrow outer bevel at 0.12 of the radial recess increment, then a sloping inner wall. Recurse on the three corner cells at the current radius and on the central inset cell at increased radius. At the terminal step, fill the three corners but leave the central inner opening uncapped. This is perforated geometry, not a bump/normal map or a texture. The central branch has exact planar similarity ratio 0.76/2 = 0.38; corner children have ratio 1/2. The radial increment multiplies by 0.4 per level. Starting at radius 0.82 with h = 0.16(1-0.4), the radial series is bounded above by 0.98. Normalize the planar chart onto the sphere or map it onto the cylinder only when emitting a vertex. The curved embedded surfaces are not exact Euclidean similarity copies; do not automatically transfer #333's hyperbolic metric, contact locus, or Ford-circle result. Morphology deforms the wall via a smooth latitude-dependent azimuthal rotation and radial relief, returning to the nominal shell near macro portals. Tunnel relief similarly fades at endpoints. Portal apertures remain shader clipping, not watertight CSG. Use derivative-based face normals and simple material variation based on radial depth and actual face orientation. The four portal arrangement is inherited phyllotactic geometry; the local recursive triangular tiling itself is not phyllotactic.

At ordinary depth d, one chart's triangle count satisfies T(0)=15, T(d)=4T(d-1)+12*2^d, hence T(d)=27*4^d-12*2^d. Boundary strips are split consistently with child boundaries; shared vertices are welded after float32 conversion (very small near-zero components snapped to zero). The cylindrical seam is canonicalized. A regular chart has 4^d terminal triangular apertures. Depth 4 across 20 faces yields 5,120 holes and 134,400 triangles. These are pre-shader mesh counts. Edge-incidence checks test the intended open boundaries, not manifoldness at vertices, self-intersection, physical thickness or complete continuous clearance.

### Localized refinement rather than global subdivision

In the close-approach mode the first spherical chart follows its central inset branch. At each of eight extra steps keep the ordinary depth d=4 on the selected central child; the three surrounding subtrees use d-1. This raises the deepest aperture count to 13 generations (ordinary d=4 has five), without applying the extra depth everywhere. The inner strip uses a 2:1 triangulation to match the deeper child's outer edge subdivisions. For fixed d>=1, each extra step adds 15*2^d+3*T(d-1) triangles to the focus chart, linear in the number of extra steps rather than exponential in whole-wall depth. At d=4 that is 5,136 triangles per additional step. The focused chamber contains 175,488 triangles (+41,088, 30.57% over the regular chamber) and 6,656 terminal apertures. That is a finite, precomputed selected-address prototype, not a general adaptive subtree-refinement scheduler. The guided close approach reduces its distance ruler from 0.65 to 0.00042 chamber radii (1547.62x), and aims down the nested central apertures. It stops before the end of the finite mesh. Subtract the world camera origin from instance translations before float32 GPU submission; use an origin-centered view and scale-sensitive near plane. This is translation rebasing for precision, not a full recursive similarity rebase or a guarantee of arbitrarily deep numerical accuracy.

### Adaptive wall/connector meshes

Precompute regular wall levels 0..4, one selected-address focus mesh, and connector levels 0..3, reusing indexed meshes through instancing. Per-chamber depth is chosen from a projected-radius proxy; inside or near the chamber retain maximum selected ordinary depth. Connectors use a distance-to-finite-axis proxy. Coarser levels replace geometry, including terminal opening sizes: this is an approximate render LOD with abrupt transitions, not a certified pixel-error bound or structural clearance authority. The detail route always uses the precomputed focused mesh at its selected chamber. Adaptive and full-detail comparisons preserve camera position, projection/view, morphology, portal directions, world placement of all structural instances, and baseline clearance diagnostics. No claim that pixel output is equivalent.

## Results

`node export.mjs --check` passes 6,030 original guided flight samples, the existing frame orthonormality and nominal chamber-ball overlap diagnostics, and a matched 24-frame sweep at 960x540. The baseline hollow-shell margin is **not** a clearance certificate for recursive replacement walls/tunnels. The test also checks vertex radius/axial bounds, index validity, positive triangle areas after float32 welding, expected edge incidence (including tube end edges), and absence of >2-face edges across all ten new canonical meshes. For wall depths 0..4 the boundary edge count is 60*4^d; focused wall has 19,968 boundary edges; tube level d has 180*4^d+40*2^d. Shader clipping, geometric intersections, vertex neighborhoods and continuous-time validity are separate issues.

| Matched 24-frame flight | Submitted triangles (sum) | Peak submitted triangles |
| --- | ---: | ---: |
| #336-style baseline, reduced ribs | 2,658,720 | not recomputed |
| Recursive vaults, full detail | 57,264,192 | 9,473,856 |
| Recursive vaults, adaptive depth | 11,927,472 | 885,156 |

Adaptive depth cuts recursive triangle submissions by 79.17%; the new adaptive renderer still submits about 4.49x as many triangles as the earlier baseline. Operation counts are not GPU timings. Actual 300-frame/10s matched flight and 180-frame/6s focused approach encoded at 960x540, 30 fps; the first render was interrupted by the tool timeout, then resumed with the same geometry/configuration. Both clips are generated artifacts rather than committed binaries. The focus mesh stays at 175,488 submitted triangles along the sampled detail route. Native Mesa llvmpipe is not the performance laptop. Frame rate of encoded clips is not measured live throughput.

## Evaluation and limitations

The architecture now has appreciable geometric fine structure on both chambers and tunnels, and the close-up traverses repeated scales rather than magnifying a texture. The result remains visibly triangular and repetitive, and the detail probe is a narrow, deliberately selected line of sight. The apertures of the surface lattice are not yet entrances to fully connected smaller chambers. The original route was preserved, but the old clearance argument does not automatically transfer to the inward vaults, perforated meshes or changed tunnel radius. There is no camera swept-clearance certificate or unconstrained navigation, no physically meaningful closed solid volume, no guaranteed pixel-continuous LOD, no arbitrary-depth precision proof, no validated visual metric, no laptop benchmark, no full project suite or Lean proof. Keep this as a rendering/geometry experiment, not the selected 3D family.

The linear-cost focus refinement is the promising mathematical result to extend: replace the one baked central address with screen-error-selected local branches, conservative bounds and camera-relative chart rebasing. Next compare more organic/curved or phyllotactic aperture seed families and recurse the actual habitable voids into macro/micro portals rather than only deepening wall relief. The underlying geometry should eventually admit the #283 four-way selection criterion; no current Julia roadmap change.

## Original #336 baseline reference

The following preserves the original prototype's geometry and evidence as a historical comparison; its older run commands and diagnostics describe that revision, not the new recursive renderer.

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

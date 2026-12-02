# Phyllotactic spiral geometry probes (#283)

Research-only Python experiments accompanying [issue #283](https://github.com/rhythmatician/FractalSync/issues/283) and its [mathematical research comment](https://github.com/rhythmatician/FractalSync/issues/283#issuecomment-7343065964). These are the original five standalone scripts from the exploration, preserved byte-for-byte. They do not participate in training, runtime geometry, CI, or the Julia renderer; no production authority or ADR change is proposed.

## Reproduction

From a shell in this directory, using a separate Python environment (the original scripts were written for Python 3.10+):

~~~sh
python -m pip install -r requirements.txt
python fractal_probe.py
python spiral_area_map.py
python render_spiral.py
python render_floral.py
python render_ribs.py
~~~

Run sequentially: the three original render scripts reuse temporary PNG names. Offscreen VTK rendering requires a compatible graphics context. Outputs are regenerated under the ignored output/ directory. The dependency list is not a lockfile; the smoke-test environment was Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, VTK 9.6.2 and Pillow 12.3.0.

| Script | Output | Purpose |
| --- | --- | --- |
| fractal_probe.py | spiral_contact_map.png | Fixed-thickness sibling-enclosure contact map and critical ratios |
| spiral_area_map.py | spiral_area_normalized_map.png | Area-normalized recurrence and contact map |
| render_spiral.py | spiral_branching_experiment.png | Thin branching seed |
| render_floral.py | spiral_floral_experiment.png | Conical buds, fixed q=0.37 |
| render_ribs.py | spiral_rib_experiment.png | Continuous tapered conical spiral ribs, fixed q=0.30 |

## Mathematical spine

Let the spiral step be $S_\zeta(x)=rR_\theta x$ and branch initiation be $B(x)=qQx+b$, where $r=e^{-s}$, $s>0$, $R_\theta$ rotates about a fixed local axis, and $Q$ tilts the branch. Then

$$T_k(x)=S_\zeta^k B(x)=qr^kR_{k\theta}Qx+r^kR_{k\theta}b.$$

With $\|b\|=1$, transverse magnitude $a$, and axial magnitude $h$, $a^2+h^2=1$. Enclose each immediate offspring at its center with radius $\tau r^k$. The normalized sibling center distance divided by the sum of their scale factors is independent of starting index $k$:

$$f_m^2=\tanh^2(ms/2)+a^2\operatorname{sech}^2(ms/2)\sin^2(m\theta/2),\qquad m\ge1.$$

Thus the enclosure gap is $\min_m f_m-\tau$ and the minimizing index records a dominant recurrence. Since $f_m\ge\tanh(ms/2)$, searching for contact needs only indices up to $2\operatorname{atanh}(\tau)/s$ when $0<\tau<1$. The same bound using an incumbent minimum permits pruning the minimization. The grid script's stopping condition is based on this bound, not interval arithmetic.

For the countable similarity family, an invariant parent ball of radius $1/(1-q)$ exists for $0<q<1$ and unit offset. The associated child ball has radius $qr^k/(1-q)$. The area-budget law

$$q=\gamma\sqrt{1-r^2},\qquad \sum_{k\ge0}(qr^k)^2=\gamma^2,\qquad \tau=\frac{q}{1-q}$$

keeps the sum of squared scale factors fixed and makes $\tau\sim\gamma\sqrt{2s}$ as $s\to0^+$. This is not the actual union area of a solid seed.

The local small-separation approximation is $4f_m^2\approx (ms)^2+a^2(m\theta-2\pi j)^2$, suggesting the marked lattice shape $w=(\theta+is/a)/(2\pi)$. Its Poincare metric pulls back exactly to

$$d\ell^2=\frac{ds^2+a^2d\theta^2}{s^2}.$$

The candidate effect chart is $\log\zeta=-s+i\theta$ with a locally lifted angle. This metric is mathematically natural for the associated lattice, not established as a perceptual metric or adopted as the production Map Surface.

Near a rational angle $\theta_0=2\pi j/m$, set $s=u/m^2$, $\theta=\theta_0+v/m^2$. The limiting single-index contact condition is

$$(u-4\gamma^2)^2+a^2v^2\le16\gamma^4.$$

In $w$ coordinates these are asymptotic generalized Ford circles of radius $2\gamma^2/(\pi a m^2)$. This does not establish the topology of the union of exact finite-index lobes.

The golden-angle lower bound and its proof outline, including the sufficient asymptotic separation condition $\gamma<\sqrt{a\pi/(2\sqrt5)}$, are in the research comment. No Lean formalization is included in this PR.

## Reproduced numerical findings

The fixed-thickness grid contains 650,650 points ($a=0.8$, $\tau=0.24$, $r\in[0.5,0.98]$, 120 indices). The area-normalized grid contains 1,240,620 points ($a=0.8$, $\gamma=0.5$, $-\log_{10}s\in[0.4,4.5]$). The latter reported a final evaluated recurrence index of 423 and largest winning index 419.

Golden-angle samples from the area-normalized probe:

| r | Dominant recurrence | Relative enclosure margin |
| ---: | ---: | ---: |
| 0.85 | 3 | +17.09% |
| 0.95 | 8 | +31.92% |
| 0.99 | 13 | +42.46% |
| 0.999 | 55 | +49.83% |
| 0.9999 | 144 | +49.12% |
| 0.99999 | 377 | +57.39% |

These are sampled floating-point results, not certified interval bounds. The five scripts completed successfully in the smoke-test environment and regenerated all five PNGs. Committed script blob hashes were compared to the tested originals.

## Boundaries

- Enclosure separation is a sufficient sibling-subtree separation test only when the geometry satisfies the enclosure premise. Overlapping balls do not imply overlapping solids, blocked passages, or fractal topology. Connectors, solid seeds and deformation require their own bounds.
- The VTK mesh experiments use finite recursion, fixed branch contractions, scale cutoffs and static camera views; they do **not** implement the area-normalized law as a live renderer, benchmark the target laptop, or establish navigability. Seed shapes, color and branch constants are exploratory.
- The scripts are evidence-generating probes rather than reusable production modules. They retain the original experimental code style and fixed sampling domains; no production implementation, architectural selection or general certification is implied. Follow-up work should add explicit error bounds, a testable model API, a renderer with hierarchical LOD, and actual camera-clearance experiments before considering adoption.

See #283 for future mathematical targets and the related #284 architecture work. Keep these probes isolated from the current Julia visualizer until a separate design decision establishes the geometry and runtime contracts.

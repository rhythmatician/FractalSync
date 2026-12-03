# Palette alignment in the Lateralus rehearsal

In the “human” passage, widening the existing Julia palette made the image feel as though its colors were coming into alignment. This is a useful visual observation, not yet a general perceptual result.

The rehearsal renderer computes a palette coordinate from the smooth escape count `n` as `fract(sqrt(n) / sqrt(N))`, where `N` is `u_ncycle`. Its sinusoidal RGB palette repeats once per unit of that coordinate. Increasing `N` from 32 to 288 triples the interval in `sqrt(n)` required for one palette cycle. Away from a wrap, it also divides the coordinate's spatial gradient by three for an otherwise fixed image. Thus neighboring escape-time values can land in more similar parts of the palette, producing broader, more coherent color regions. This is a plausible explanation for the observed unification; it does not prove that all Julia images or viewers will perceive it that way.

The color phase selects where those wider bands fall in the same palette. It does not itself set the dominant on-screen color: that also depends on the visible distribution of escape counts, lighting, camera, and the current Julia parameter. In this shot, direct frame comparisons at the vocal onset showed that the previously assumed blue phase was orange-dominant; a phase offset about 0.45 cycles higher produced a blue-dominant frame. Check the actual render when transferring this technique to another scene.

The rehearsal uses a seventh-degree easing curve with zero velocity, acceleration, and jerk at its endpoints for the added stretch and phase offsets. The underlying animated source and its lighting can still contribute motion; endpoint smoothness of the added controls alone does not guarantee smooth perceived color changes.

Sources: the rehearsal's `tmp/live-setlist/lateralus-rehearsal.html` and the Julia fragment shader served at `/api/shader/julia.frag`. The rehearsal files are local experimental artifacts; record the implementation in the production choreography if this treatment is adopted there.

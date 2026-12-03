# Frozen deep-zoom handoffs

The historical matched export inserts a 1,129-frame, 30 fps offline spiral
from song time 483.2 s through the final clip sample at 520.8 s. It uses a
separate matched-export score and shader for the adjacent frames; the later
approved live-rehearsal score is a different artifact. Do not silently apply
this historical export's handoff curves to the live score.

`offline-join-nodes.json` records a node at each endpoint for the ten fields
used by the original export: real and imaginary `c`, camera-center real and
imaginary coordinates, log zoom, unwrapped rotation, unwrapped palette phase,
saturation, brightness and offline shader style. The recorded constant CSS
palette and offline renderer settings are preserved separately. Zoom is in
natural logarithmic space: its derivatives are log-zoom derivatives, not
linear-zoom derivatives. Rotation is in radians and palette phase in cycles.
Equivalent rotation and phase representatives were unwrapped by whole turns.

Each node includes value, velocity and acceleration per second. For the first
seven or last seven original 30 fps parameter samples, the historical export
estimated derivatives with a one-sided degree-four polynomial fit. It used an
analytic 0.018 cycles/s palette rate and fixed presentation settings. These
are source-parameter estimates, not exact continuous derivatives recovered
from decoded MP4 frames.

The original adjacent choreography is preserved as piecewise quintic Hermite
knots and derivative jets, before and after the insertion. The source asset
contains its 371 adjacent matched-export samples so the test is portable.
`test_offline_join_nodes.py` checks the endpoint fits, C0/C1/C2 equality for all
ten fields, and every captured adjacent sample: maximum errors are 0,
1.20e-13 and 3.81e-13 respectively. `recover_offline_join_nodes.py` also
checks the original trajectory, endpoint manifest and matched export when the
historical local assets are available.

The artifact fingerprints the approved live score, the distinct matched
export score, its pre-join source, both offline clip files and the original
render sources. The full-HD render script calls the same trajectory source;
its file is 1920x1080, 30 fps and 1,129 frames. This evidence does not claim
the two encoded videos are pixel-identical or that parameter continuity alone
guarantees a visually seamless join between the offline float64 renderer and
the browser renderer. Display these as frozen insertion constraints and retain
the clip and renderer dependencies; the clip interior is not editable from
these boundary nodes.

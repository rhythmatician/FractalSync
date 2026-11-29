# Lateralus studio choreography

The studio rehearsal is an authored score on the supplied 2001 recording. The
Rust example maps a 60 Hz audio clock to Julia seeds, camera poses, and palette
controls. A live Player would need to estimate its place in the score and the
local musical clock before applying this choreography to a new performance.

| Passage | Rehearsal |
| --- | --- |
| Intro and instrumental chorus | Start with sparse dust on an outer orbit. Follow the guitar swell into the first crash and let the full-band attacks move the seed across the Shore. |
| Verses and pre-choruses | Use Fibonacci phrase sizes to choose period lobes. Travel during rests along approximate Map Surface geodesics. Verse 2 and Pre-chorus 2 use the conjugate sequence below the real axis. Connected lead-ins begin at 2:17 and 3:37. |
| Choruses and solos | Use low-band RMS for scaling and high-band energy for turning. Solos traverse the Shore near seahorse geometry and layer the four-bar gesture over a slower drift. |
| Polymetric bridge | Bring the intro orbit back around to negative real c. Traverse the real axis with a scored 5-against-6 pulse. Emphasize the kick entrance with bass-driven scaling near the period-16 center. |
| Swing on the spiral | Dive into a tracked spiral, then release into the drum-fill transition on “human.” |
| With my feet upon the ground | Align the descending scale sawtooth to the bass slides. Low-band attacks add short camera zoom pulses and a smaller brightness lift. Cycle the existing palette into “Following our will and wind.” |
| Ride the spiral and Spiral out | Follow the moving Julia boundary, enter the hurricane from its outer side, and visit a smaller eye on its rim. Pull back clockwise starting at 8:16.68. Recenter gradually on the larger spiral once it comes into view. |
| Pinch harmonics and held chords | Resume seed motion, accent the kicks with zoom, and pull back through the fade. End with the two dust clusters centered on a vertical axis. |

The final spiral uses `c = -0.745 + 0.113i`. Its center in the Julia image is
near `z = -0.73254 + 0.24301i`. The final dust uses `c = -10` so the
picture has exact reflection symmetry in both axes before presentation shading.
The camera frames both clusters at 0.32×.

## Rebuild and watch

Run from the repository root with the studio master supplied locally. The
Python environment needs NumPy, SciPy, and SoundFile. Install the frontend
dependencies with `npm --prefix frontend ci`.

```powershell
$audio = 'C:/path/to/TOOL - Lateralus (Audio).mp3'
$phrases = 'docs/research/lateralus/annotations/studio-rehearsal-phrases.json'
New-Item -ItemType Directory -Force tmp/lateralus | Out-Null
.venv\Scripts\python.exe scripts/lateralus/bands.py $audio tmp/lateralus/bands.txt
cargo run --release -p runtime_core --example rehearse_lateralus_effects -- tmp/lateralus/finale.json 2.117643 0.705881
cargo run --release -p runtime_core --example check_map_geodesics -- tmp/lateralus/routes.json
cargo run --release -p runtime_core --example rehearse_lateralus_full -- tmp/lateralus/bands.txt tmp/lateralus/finale.json $phrases tmp/lateralus/routes.json tmp/lateralus/score.json
node scripts/lateralus/serve.mjs tmp/lateralus/score.json $audio
```

Open the rehearsal at `http://127.0.0.1:3191/rehearsal`. The section menu jumps
to the authored cues. In annotation mode, hold Space over a phrase while audio
plays to record its start and end.

## Export MP4

With the rehearsal server running, Chrome installed, and FFmpeg on the path,
render the canvas at 1080p and 30 fps, then mux the local studio audio.

```powershell
node scripts/lateralus/export.mjs tmp/lateralus/frames.h264
ffmpeg -n -r 30 -i tmp/lateralus/frames.h264 -i $audio -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 320k -movflags +faststart tmp/lateralus/rehearsal.mp4
```

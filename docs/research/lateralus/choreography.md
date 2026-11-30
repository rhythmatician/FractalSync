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
| With my feet upon the ground | The section starts with the guitar at about 7:19, the full band enters at 7:23, and the first vocal comes at 7:29. Align the descending scale sawtooth to the bass slides. The intended low-band zoom punches and smaller brightness lift cover the instrumental lead-in and vocal passage. The current bake starts those accents at the first vocal. Cycle the existing palette into “Following our will and wind.” |
| Ride the spiral and Spiral out | Follow the moving Julia boundary, enter the hurricane from its outer side, and visit a smaller eye on its rim. Pull back clockwise starting at 8:16.68. Recenter gradually on the larger spiral once it comes into view. |
| Pinch harmonics and held chords | Resume seed motion, accent the kicks with zoom, and pull back through the fade. End with the two dust clusters centered on a vertical axis. |

The final spiral uses `c = -0.745 + 0.113i`. Its center in the Julia image is
near `z = -0.73254 + 0.24301i`. The final dust uses `c = -10` so the
picture has exact reflection symmetry in both axes before presentation shading.
The camera frames both clusters at 0.32×.

## Author and review a rehearsal

- Anchor a change to the sound that makes it read. Mark the start of the next
  lyric, the chorus crash, or the drum fill. A score position can tell the
  Player when to listen for that sound. Keep the musical cue separate from
  departure and arrival times. Use the rest to travel and allow a little
  overlap when the motion needs it. Keep the phrase's intended shape legible;
  use longer gaps for wider excursions.
- Write down what the audience should see before tuning the camera. For the
  last spiral, choose the reveal first and work backward to a small eye on
  its arm. Keep enough structure in the viewport as the camera follows that
  feature. Let the larger spiral come into view on the pullback. For the
  ending, judge whether both clusters look upright, centered, and balanced.
  The angle and zoom are ways to achieve that composition.
- Give each passage a visual idea and let audio articulate it. The bass
  slides carry a regular scale gesture in “With my feet upon the ground.”
  “Following our will and wind” loosens into a more reactive sweep. Use brief
  zoom punches for accents and give color its own slower pace where the
  geometry is already busy.
- Review a short clip with sound around each disputed cue. Include the
  outgoing phrase or shot, the transition, and the arrival. Use stills to
  check framing, especially at deep zoom, and playback to judge timing and
  whether a reveal lands. Save the approved cut before testing a large change.

## Mark once, transfer across performances

Use one listening pass on a reference performance for each song or distinct
arrangement. In the current rehearsal's annotation mode, hold Space through
a phrase and release in the rest, then download the marks. A general cue pass
could use a tap for point events such as a crash and a hold for spans such
as lyrics. Preserve the event order and arrangement identity with the marks.
Review only the timing that looks or sounds off after the pass.

On another performance of the same arrangement, start by transferring the
reference cues using section alignment, the local beat grid, and vocal or
transient evidence where available. Check low-confidence cues and cues that
trigger prominent changes in short audio-synced clips. Treat an extended
bridge or a reordered section as an arrangement difference and review that
passage before aligning it. Keep the source marks, transferred estimates, and
listener corrections identifiable. This is an offline annotation workflow.
Live score following still needs to be tested on held-out performances using
only inputs available at playback.

## Rebuild and watch

For the latest reviewed rehearsal, serve the checked-in
`choreography-snapshot.json` directly. It includes the later chorus, bridge,
palette, and post-chorus revisions; rebuilding from the Rust example below
produces an earlier score and does not reproduce those revisions.

```powershell
$audio = 'C:/path/to/TOOL - Lateralus (Audio).mp3'
npm --prefix frontend ci
node scripts/lateralus/serve.mjs docs/research/lateralus/choreography-snapshot.json $audio
```

The score follows the studio master. The post-chorus before the quiet bridge
accelerates outside the main cardioid toward its cusp, then moves to the
real-axis bridge position over two 60 Hz frames. The held “human” passage
widens the existing palette into blue and phases it toward orange; this
presentation adjustment is applied by the rehearsal page.

The live snapshot and ordinary MP4 export use the browser renderer's deep-zoom
limits. The separately rendered 10-million× spiral and its matched export
handoffs are not included in this snapshot.

To rebuild the earlier authored score instead, run the following from the
repository root.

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

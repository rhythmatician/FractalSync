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

### Captured evidence byte identities

The evidence hashes authenticate the original file bytes, including line
endings. Git's former text normalization changed captured CRLF files to LF
without updating their recorded identities. The source fixtures and archived
renderer files now retain their original bytes through scoped `-text`
attributes. The approved `choreography-snapshot.json` remains unchanged.

`evidence-byte-identities.json` records the restored SHA-256 and the prior
LF-normalized SHA-256 for each affected artifact. Every difference is a line
ending; the JSON values, recorded provenance, evaluator pins, and renderer
source remain unchanged. Run `python scripts/lateralus/check_evidence_byte_identity.py`
to check the exact restored bytes, unchanged normalized contents, and approved
score identity. This audit does not relax any runtime authentication check.

### Serve the approved score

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

## Choreography editor: first recovery slice

The timeline includes a high-frequency full-mix RMS lane (hi-hat-sensitive,
not isolated hats), a guitar-dominant stem lane with coverage only from
3:21 to 3:54, and an experimental bass pitch-contour lane from 7:19 to
7:57.75. The bass estimate is offline, uses future samples, and may contain
octave errors. These lanes display stored evidence; they are not live audio
sources or editable route implementations. Unavailable intervals remain
blank rather than being represented as silence.

The editor timeline displays the recorded values across section boundaries,
using one scale per observable control. The curves update after a successful
preview edit. Cyan and magenta contributions cannot be plotted separately
until their underlying mappings are recovered. The seed audit identifies
verified historical mappings for nine scenes; its original five-column
features include dedicated guitar and hi-hat inputs that are not yet editable
in the three-band editor. See `recovered-seed-mappings.md`.



The bridge zoom lane also exposes a recovered breathing gain driven by the
recorded studio CycleBank phase trace. Its scene-scoped edits preserve the
other recorded zoom contributions. This source is not live CycleBank, and
crossover changes do not recompute it.

Crossover thresholds are song-wide automation lanes in Hz. With FFmpeg and
FFprobe available on PATH (or specified by `FFMPEG_PATH` and `FFPROBE_PATH`),
the preview reanalyzes the supplied audio when those lanes change. One
keyframe sets a constant threshold for the whole song; additional keyframes
form a curve. The unchanged default uses the original band file exactly.
Retuned bands affect recovered and newly added audio routes, not opaque
recorded motion or camera compensation. The studio audio is bound by hash
along with the score and bands. See `historical-crossover-preview.md` for
the filter and calibration details.



The first editor slice is available at `/choreography` on the same server. To
enable low/mid/high RMS routes, supply a bands file as the fourth argument:

```powershell
New-Item -ItemType Directory -Force tmp/lateralus | Out-Null
.venv\Scripts\python.exe scripts/lateralus/bands.py $audio tmp/lateralus/bands.txt
node scripts/lateralus/serve.mjs docs/research/lateralus/choreography-snapshot.json $audio tmp/lateralus/bands.txt
```

Rust, Cargo, the frontend dependencies, and the project Python dependencies are
required. If another rehearsal already occupies port 3191, set
`$env:REHEARSAL_PORT = '3192'` before starting the server and open that port.

The time-proportional timeline selects a scene and a control, seeks the audio,
and shows the saved trajectory in blue. Click the seconds ruler to seek, or
use the left and right arrow keys when the ruler is focused. Click or drag in the graph to add a yellow **offset**
curve; numeric RMS gains add routes to the recording. Each change recompiles a
preview in Rust. Download and load the edits JSON to save work: the editor does
not overwrite the recorded score. The file is bound to the reference score and, when supplied, RMS bands by
SHA-256. Different inputs are rejected instead of applying an edit to the
wrong recording or features.

The real- and imaginary-axis low/high contributions for a verified portion
of Chorus 1 have been recovered as editable original gains. Changing one applies
a delta to the recorded score in the indicated window. The 2.5-cycle palette
sweep is also recovered as an editable smooth curve in each of the three
choruses; its phase difference carries into later sections. Camera compensation
and other contributions still use recorded values. Most cells explicitly say
`Recorded` or `Not separated`; adding a new route does not reveal or replace an
unknown historical route. `Color palette`, `Fractal background`, and `Video
echo` remain rehearsal-page effects rather than editable lanes. The 10-million×
offline spiral is marked as a special case; this editor previews the live
browser version and does not yet edit or render the offline insert.

The format is described by `scripts/lateralus/choreography.schema.json`; the
runtime additionally checks ordering, ranges, finite values, audio alignment,
and unavailable cyan/magenta headings. Keyframe edits can use linear interpolation or seventh-degree smooth easing.
They are held to scene boundaries unless an explicitly recovered curve carries
its ending offset forward. Audio route order is the lane order in the file. Edits can therefore create abrupt scene boundaries if endpoints
are not chosen accordingly. The schema is an initial editor format, not yet a
complete recovered choreography or a Player inference contract.

See `chorus1-recovered-automation.md` for a reproducible check of the first
recovered gains, and `bridge-cyclebank-recovery.md` for the recorded studio
bridge breathing contribution. `session-automation-provenance.json` preserves historical
local commands as research evidence; they are **not** an automated replay
pipeline and their inputs and order need separate verification.

## Export MP4

With the rehearsal server running, Chrome installed, and FFmpeg on the path,
render the canvas at 1080p and 30 fps, then mux the local studio audio.

```powershell
node scripts/lateralus/export.mjs tmp/lateralus/frames.h264
ffmpeg -n -r 30 -i tmp/lateralus/frames.h264 -i $audio -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 320k -movflags +faststart tmp/lateralus/rehearsal.mp4
```

## Verify automation and drive at handoffs

Treat section markers as annotations. Recover transition windows and weights
from the actual choreography. Preserve whether a source was sampled live,
held, or faded, and apply the transition to automation and drive separately.
A matching total alone cannot validate the split.

Inspect jumps in value and changes in slope for the total, automation, and
each drive contribution, across the whole timeline. Flag large opposing
changes that cancel in the total. For smooth authored motion, check the
expected derivatives at joins as well as sampled playback. Keep deliberate
cuts and genuine source discontinuities, with their time and source evidence.

# FractalSync

FractalSync is a musical instrument for choreographing Julia set performances.
Start a new song in the native project editor, shape motion with Scale and
Twist, route audio to instrument controls, and save and export the performance.

## Start a song

Create and edit `.fractalsync` projects without loading Lateralus recovery data:

```sh
cargo build -p runtime_core --bin fractalsync_project
node scripts/project/serve.mjs --project-dir ./native-projects
```

Open `http://127.0.0.1:3192`. The workspace includes New/Open/Save/Save As,
a typed instrument/DSP registry, reference musical transport, Bézier control-point
automation with compiler-owned C³ joins, persistent routing, causal audio
RMS sources, recovery, and portable/performance/video export. New native v6 projects
store one sensitivity-based Map Surface path in Scale and Twist coordinates.
Shore permeability limits sensitivity and can be automated or driven by the same
audio routing graph. The normal build includes this geometry. Both timeline lanes
edit shared nodes and accept signal offsets in natural-log scale and radians.
The intrinsic sensitivity metric shapes the coupled spline; authoring coordinates
do not turn the path into a flat Scale/Twist spline. The timeline stacks the
evaluated signed contributions on the authored path. Selecting a c node opens a persistent
Mandelbrot view with draggable nodes and control points. Timeline handles move
in both time and value; paired handles share a tangent while retaining independent
reaches. Brightness uses linear coordinates, zoom uses logarithmic coordinates,
rotation stays unwrapped, and c uses intrinsic Map geometry. Acceleration and
jerk follow from the control polygon and C³ reconciliation. Existing v1/v2
Cartesian trajectories, v3 Map paths and v4 control paths retain their original
coordinates and modulation units on load. Saved v5 paths retain their fixed metric.
**Use sensitivity choreography** explicitly adopts the new geometry and controls.
Point-of-interest tracking, preview, seeking and export share the compiled path. See [the native project format and workflow](docs/project-format.md)
for supported instrument parameters, media dependencies, headless commands and
validation. This authoring workspace is separate from the live React visualizer
and from the Lateralus recovery editor.

For responsive Map editing, build `fractalsync_project` with `--release` and
select it with `FRACTALSYNC_PROJECT_BIN`. The workflow documentation includes
shell commands and measured load/edit timings for the optimized binary.

## Legacy live visualizer and training

The React live visualizer and Python training pipeline are maintained separately
from native project authoring. Use the setup below to reproduce existing live
or training workflows. See the [Studio convergence plan](docs/studio-convergence.md)
for the authoring milestone and retirement criteria.

### Backend

```bash
cd backend
pip install -r requirements.txt
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Usage

1. Start the backend API server:
```bash
cd backend
python -m api.server
```

Note: The backend serves the canonical fragment shader at `/api/shader/julia.frag` (source: `shared/shaders/julia.frag`). Start the backend before the frontend so the renderer can fetch the shader at runtime.

2. Start the frontend dev server:
```bash
cd frontend
npm run dev
```

3. Open your browser to `http://localhost:3000`

4. Allow microphone access and start visualizing!

## Training

### Physics-Based Model Training

To train with physics-based velocity prediction and curriculum learning:

```bash
cd backend
python train.py --data-dir data/audio --epochs 100 --use-curriculum
```

**Physics Model Features:**
- Predicts velocity instead of position for Julia parameter `c`
- Speed is modulated by audio loudness (RMS energy)
- Uses preset Mandelbrot orbits for curriculum learning
- More physically interpretable and temporally consistent

See [backend/docs/PHYSICS_MODEL.md](backend/docs/PHYSICS_MODEL.md) for detailed documentation.

## Features

- Real-time audio analysis from microphone input
- ML-learned mappings between audio features and visual parameters
- Smooth morphing Julia sets rendered with WebGL
- Training UI for model management and monitoring
- **Velocity-based prediction** for physics-inspired smooth parameter transitions
- **NEW**: Physics-based model with velocity prediction (treats Julia parameter as physical object)
- **NEW**: Curriculum learning using Mandelbrot set orbital trajectories


## Training parameters:

**epochs** (e.g., 1, 5, 100)
- Number of times the model sees the entire dataset during training.
- Each epoch = one complete pass through all audio files.
- More epochs → model learns more patterns, but risks overfitting if too many.
- You're using 1 epoch for testing; typically 50-100+ for real training.

**batch_size** (e.g., 32)
- Number of audio feature samples processed together before updating model weights.
- Your audio files are sliced into many feature frames; 32 frames are fed to the model at once.
- Larger batches → faster training, more stable gradients, but higher memory usage.
- Smaller batches → noisier gradients, slower, but can generalize better.
- 32 is a common sweet spot; yours has ~162,464 samples (5,077 full batches + 1 partial of 30).

**learning_rate** (e.g., 0.0001)
- How aggressively the model adjusts weights after each batch.
- Too high → training unstable, loss oscillates or explodes.
- Too low → training very slow, may get stuck in local minima.
- 0.0001 is conservative but safe; 0.001 would be faster but riskier.

**window_frames** (e.g., 10)
- Number of consecutive audio frames (time steps) flattened into one input vector.
- Your extractor computes 6 features per frame (centroid, flux, rms, zcr, onset, rolloff).
- 10 frames × 6 features = 60-dimensional input vector.
- Larger windows → model sees more temporal context but input grows (5 frames → 30-dim, 20 frames → 120-dim).

**include_delta** (optional, flag)
- Include velocity (first-order derivative) features in addition to base features.
- Adds 6 more features per frame representing the rate of change of audio features.
- Helps the model learn patterns related to how quickly audio properties are changing.
- 10 frames × 12 features (6 base + 6 delta) = 120-dimensional input vector.
- Use: `python train.py --data-dir data/audio --include-delta --epochs 100`

**include_delta_delta** (optional, flag)
- Include acceleration (second-order derivative) features in addition to base and/or delta features.
- Adds 6 more features per frame representing the acceleration of audio features.
- Can be used with or without `--include-delta`:
  - With `--include-delta`: 10 frames × 18 features (6 base + 6 delta + 6 delta-delta) = 180-dimensional input vector.
  - Without `--include-delta`: 10 frames × 12 features (6 base + 6 delta-delta) = 120-dimensional input vector (delta is computed internally but not concatenated).
- Example (with both): `python train.py --data-dir data/audio --include-delta --include-delta-delta --epochs 100`

## Advanced Features

### Velocity-Based Prediction

The model supports **velocity-based features** (delta and delta-delta features) that capture the rate of change in audio properties. This can help the model learn more dynamic and responsive visual patterns:

- **Base features**: Spectral centroid, spectral flux, RMS energy, zero-crossing rate, onset strength, spectral rolloff
- **Delta features** (velocity): First-order derivatives showing how fast each feature is changing
- **Delta-delta features** (acceleration): Second-order derivatives showing how the rate of change is accelerating

Training is performed via CLI:

```bash
cd backend
python train.py --data-dir data/audio --epochs 100 --batch-size 32 --window-frames 10
```

Note: The FastAPI server serves model artifacts (`/api/model/*`) and metadata for downloads; it does not start training jobs.

Training with velocity features via CLI:
```bash
cd backend
python train.py --data-dir data/audio --epochs 100 --include-delta
```

**Note**: The frontend currently only supports models trained with base features (6 per frame, 60-dimensional input). Models trained with velocity features require updating the frontend audio feature extractor to compute delta and delta-delta features. This will be implemented in a future update.

**Velocity-based smoothing** (always enabled)
- Uses velocity-based loss that penalizes rapid changes in parameter velocity (jerk).
- Creates smoother, more natural-looking transitions by enforcing momentum-like behavior.
- Produces more physically plausible animations with smooth acceleration/deceleration.
- Loss weight can be adjusted via `correlation_weights['velocity']` (default: 0.05).

## Troubleshooting

### ONNX Runtime in the browser (onnxruntime-web)

This repo currently uses **onnxruntime-web 1.18.0** (see `frontend/package.json`/`package-lock.json`). Newer versions (1.16+) introduced dynamic ES module imports for optional execution providers (JSEP, WebGPU). If you encounter dynamic-import related 404s with Vite, configure Vite's `optimizeDeps`/`publicDir` to handle `.mjs` files or provide a bundled WASM artifact.

The project also copies a canonical `ort-wasm.wasm` into `public/` via `vite.config.ts` to provide a predictable WASM runtime for development. If you require features only available in newer runtime versions, document the Vite config changes required or consider bundling the runtime.

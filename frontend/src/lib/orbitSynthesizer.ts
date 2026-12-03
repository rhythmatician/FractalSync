/**
 * Orbit-based Julia parameter synthesizer.
 *
 * Thin adapter over the canonical Rust implementation (runtime-core) compiled
 * to WebAssembly via wasm-orbit. All synthesis math lives in
 * `runtime-core/src/controller.rs`; this module only translates between the
 * frontend's camelCase control-signal vocabulary and the wasm binding API.
 *
 * The module must be initialized with `initOrbitSynth()` before constructing
 * an `OrbitSynthesizer`. If the wasm bundle fails to load, initialization
 * throws — there is deliberately no JS fallback formula, so training and
 * browser behavior cannot drift apart.
 */

export interface ControlSignals {
  sTarget: number;
  alpha: number;
  omegaScale: number;
  bandGates: number[];
}

export interface OrbitState {
  lobe: number;
  subLobe: number;
  s: number;
  alpha: number;
  omega: number;
  theta: number;
}

export interface Complex {
  real: number;
  imag: number;
}

export interface OrbitConfig {
  kResiduals: number;
}

// Shape of the wasm-bindgen exports we rely on (subset of orbit_synth_wasm.d.ts).
interface WasmOrbitState {
  readonly lobe: number;
  readonly sub_lobe: number;
  readonly theta: number;
  readonly omega: number;
  readonly s: number;
  readonly alpha: number;
  set_lobe(v: number): void;
  set_sub_lobe(v: number): void;
  set_s(v: number): void;
  set_alpha(v: number): void;
  set_omega(v: number): void;
  advance(dt: number): void;
}

interface WasmMotionControls {
  direction_x: number;
  direction_y: number;
  throttle: number;
  brake: number;
  grip: number;
  impulse: number;
}

interface WasmOrbitController {
  playerLocationObservation?(): Float64Array;
  readonly theta: number;
  apply_controls(s: number, alpha: number): void;
  set_momentum(on: boolean): void;
  set_drag(drag: number): void;
  thrust: number;
  energy: number;
  set_manifold_physics?(on: boolean): void;
  set_manifold_config?(c: unknown): void;
  set_manifold_drag?(d: number): void;
  step(dt: number, h: number, bandGates?: Float64Array | null): { real: number; imag: number };
  stepWithControls?(dt: number, motion: unknown): { real: number; imag: number };
  step_with_controls?(dt: number, motion: unknown): { real: number; imag: number };
}

interface WasmModule {
  juliaCameraSpan(): number;
  juliaCameraReplay(ticksJson: string, width: number, height: number): Float64Array;
  juliaLandmarkReference(): Float64Array;
  C3PerformanceExecutor?: new (time: number, position: Float64Array) => {
    advance(time: number): Float64Array;
    retarget(time: number, target: Float64Array, duration: number): Float64Array;
    state(): Float64Array;
    time(): number;
    renderValues(): Float64Array;
    version(): string;
    free(): void;
  };
  C3PerformanceScore?: new (json: string) => {
    sample(time: number): Float64Array;
    renderValues(time: number): Float64Array;
    version(): string;
    free(): void;
  };
  C3TrajectoryScore: new (json: string) => {
    sample(time: number): Float64Array;
    version(): string;
    free(): void;
  };
  C3TrajectoryExecutor: new (time: number, position: Float64Array) => {
    advance(time: number): Float64Array;
    retarget(time: number, target: Float64Array, duration: number): Float64Array;
    state(): Float64Array;
    time(): number;
    endTime(): number | undefined;
    version(): string;
    free(): void;
  };
  CockpitRope?: new () => {
    positions?(): Float64Array;
    step_analog?(x: number, y: number, rho: number, aimX: number, aimY: number, grip: number, reel: number, dt: number): Float64Array;
    reset?(): void;
    rider_space_points?(x: number, y: number, z: number): Float64Array;
    free(): void;
    step(x: number, y: number, rho: number, aimX: number, aimY: number, held: boolean, reel: boolean, dt: number): Float64Array;
  };
  GestureCycles: new () => {
    ingest(samples: Float32Array, rate: number, start: number): void;
    frameAt(seconds: number): string;
    bind(role: number, id?: number): void;
    advance(seconds: number): string;
    free(): void;
  };
  GesturePhysics: new (x: number, y: number) => {
    readonly stepSeconds: number;
    step(x: number, y: number): string;
    navigate(x: number, y: number): string;
    free(): void;
  };
  juliaEffectHeadings(x: number, y: number): Float64Array;
  juliaEffectContours(positions: Float64Array): Float32Array;
  playerLocationVersion(): string;
  juliaSpiralTextureJson(): string;
  twoSourceGestureTarget(anchorX: number, anchorY: number, phaseA: number, phaseB: number, gainA: number, gainB: number, excursion: number, rotating: boolean): Float64Array;
  knownGesturePhases(seconds: number, misaligned: boolean): Float64Array;
  knownGestureScheduleJson(): string;
  mapReplayNavigation?(
    selectedRoute: number,
    targetX: number,
    targetY: number,
    radius: number,
    rankingFrame: number,
    positions: Float64Array,
    validSteps: Uint8Array,
    routeLengths: Uint32Array,
    firstVelocities: Float64Array,
  ): unknown;
  decodeOrbitControlJson(values: Float64Array, kBands: number): string;
  decodeControlsV2Json(values: Float64Array): string;
  decodeTetherControlsJson(values: Float64Array): string;
  decodeLegacyVisualJson(values: Float64Array, audioReactive: boolean, rms: number, onset: number): string;
  audioFeatureAveragesJson(values: Float64Array, featuresPerFrame: number): string;
  orbitVisualParametersJson(cRe: number, cIm: number, controlsJson: string, rms: number, onset: number): string;
  modelOutputKind(modelType?: string, controlsVersion?: string): string;
  legacyOrbitDriveInputsJson(rms: number, onset: number): string;
  controlsV2VisualParametersJson(cRe: number, cIm: number, controlsJson: string, presentationJson?: string): string;
  legacyAudioFeatureAveragesJson(values: Float64Array): string;
  OrbitController: new (
    s: number,
    alpha: number,
    omega: number
  ) => WasmOrbitController;
  constants(): {
    default_residual_cap: number;
    default_residual_omega_scale: number;
    default_base_omega: number;
    default_orbit_seed: number;
    controller_version?: string;
    feature_version?: string;
    analysis_pipeline_version?: string;
    sample_rate?: number;
    hop_length?: number;
    n_fft?: number;
    window_frames?: number;
  };
  /** Canonical sample-clock timebase (issue #91), constructed per stream. */
  AnalysisTimebase?: new () => import('./analysisTimebase').WasmAnalysisTimebase;
  OrbitState: new (
    lobe: number,
    subLobe: number,
    theta: number,
    omega: number,
    s: number,
    alpha: number,
    kResiduals: number,
    residualOmegaScale: number,
    seed?: bigint | null
  ) => WasmOrbitState;
  PlayerState: new (
    lobe: number,
    subLobe: number,
    s: number,
    alpha: number
  ) => WasmPlayerState;
  ResidualParams: new (
    kResiduals: number,
    residualCap: number,
    radiusScale: number
  ) => object;
  JuliaViewState?: new (
    zoom: number,
    rotation: number,
    color: unknown,
    harmony_cooldown: number,
    harmony_armed: boolean
  ) => any;
  JuliaViewControls?: new (
    zoom_delta: number,
    rotation_delta: number,
    hue_delta: number,
    chroma_delta: number,
    lightness_delta: number,
    accent_delta: number,
    harmony_shift: number
  ) => any;
  ColorIntent?: new (
    anchor_hue: number,
    chroma: number,
    lightness: number,
    harmony: string,
    accent_weight: number
  ) => any;
  step(
    state: WasmOrbitState,
    dt: number,
    residualParams: object,
    bandGates?: Float64Array | null
  ): { real: number; imag: number };
  synthesize(
    state: WasmOrbitState,
    residualParams: object,
    bandGates?: Float64Array | null
  ): { real: number; imag: number };
  constants(): {
    default_residual_cap: number;
    default_residual_omega_scale: number;
    default_base_omega: number;
    default_orbit_seed: number;
  };
}

export interface AudioFeatureAverages { rms: number; onset: number }
export interface DecodedControlsV2 {
  motion: { direction: [number, number]; throttle: number; brake: number; grip: number; impulse: number };
  view: { zoomDelta: number; rotationDelta: number; hueDelta: number; chromaDelta: number; lightnessDelta: number; accentDelta: number; harmonyShift: number };
}

export function decodeOrbitControl(values: number[], kBands: number): ControlSignals {
  return JSON.parse(getWasmModule().decodeOrbitControlJson(new Float64Array(values), kBands)) as ControlSignals;
}

export function decodeControlsV2(values: number[]): DecodedControlsV2 {
  return JSON.parse(getWasmModule().decodeControlsV2Json(new Float64Array(values))) as DecodedControlsV2;
}

export function decodeTetherControls(values: number[]): { controls: DecodedControlsV2; aim: [number, number]; grip: number; reel: number } {
  return JSON.parse(getWasmModule().decodeTetherControlsJson(new Float64Array(values))) as { controls: DecodedControlsV2; aim: [number, number]; grip: number; reel: number };
}

export function audioFeatureAverages(values: ArrayLike<number>, featuresPerFrame: number): AudioFeatureAverages {
  return JSON.parse(getWasmModule().audioFeatureAveragesJson(Float64Array.from(values), featuresPerFrame)) as AudioFeatureAverages;
}
export function legacyAudioFeatureAverages(values: ArrayLike<number>): AudioFeatureAverages {
  return JSON.parse(getWasmModule().legacyAudioFeatureAveragesJson(Float64Array.from(values))) as AudioFeatureAverages;
}

export function decodeLegacyVisual(values: number[], audio: AudioFeatureAverages | null): string {
  return getWasmModule().decodeLegacyVisualJson(new Float64Array(values), audio !== null, audio?.rms ?? 0, audio?.onset ?? 0);
}

export function orbitVisualParameters(c: Complex, controls: ControlSignals, audio: AudioFeatureAverages): string {
  return getWasmModule().orbitVisualParametersJson(c.real, c.imag, JSON.stringify(controls), audio.rms, audio.onset);
}

export function modelOutputKind(modelType?: string, controlsVersion?: string): string {
  return getWasmModule().modelOutputKind(modelType, controlsVersion);
}

export interface OrbitDriveInputs { transient: number; energy: number; thrust: number }
export function legacyOrbitDriveInputs(rms: number, onset: number): OrbitDriveInputs {
  return JSON.parse(getWasmModule().legacyOrbitDriveInputsJson(rms, onset)) as OrbitDriveInputs;
}

export function controlsV2VisualParameters(c: Complex, controls: DecodedControlsV2, presentation?: number[]): string {
  return getWasmModule().controlsV2VisualParametersJson(c.real, c.imag, JSON.stringify(controls), presentation === undefined ? undefined : JSON.stringify(presentation));
}

// Shape of the wasm-bindgen PlayerState export (c-space integrator).
interface WasmPlayerState {
  readonly c_re: number;
  readonly c_im: number;
  readonly speed: number;
  set_max_step(v: number): void;
  apply_controls(s: number, alpha: number, omega_scale: number): void;
  set_lobe(lobe: number, sub_lobe: number): void;
  step(
    dt: number,
    h: number,
    bandGates?: Float64Array | null
  ): { real: number; imag: number };
}

let wasm: WasmModule | null = null;

/**
 * Load and initialize the wasm-orbit bundle. Idempotent.
 *
 * In vitest runs (`globalThis.__vitest`), a deterministic mock with identical
 * semantics is substituted so tests do not need the wasm binary.
 */
export async function initOrbitSynth(): Promise<void> {
  if (wasm) return;

  const isTest =
    typeof globalThis !== 'undefined' && (globalThis as any).__vitest;
  if (isTest) {
    const mock = await import('./__tests__/orbitSynthesizer.mock');
    wasm = ((mock as any).default ?? mock) as WasmModule;
    return;
  }

  // Served from public/wasm/ by the dev server and vite build. Build the URL
  // at runtime (origin-relative) so Vite treats it as a truly dynamic import
  // and serves the /public asset as-is instead of trying to transform it.
  const wasmUrl = new URL('/wasm/orbit_synth_wasm.js', globalThis.location.origin).href;
  const mod = (await import(/* @vite-ignore */ wasmUrl)) as
    WasmModule & { default?: () => Promise<void> };
  if (typeof mod.default === 'function') {
    await mod.default();
  }
  wasm = mod;
}

/** Test seam: inject a wasm-shaped module directly. */
export function setWasmModuleForTesting(mod: WasmModule | null): void {
  wasm = mod;
}

/**
 * The runtime's controller contract version (from the Rust constant via
 * wasm constants). Returns 'unknown' if the wasm build predates the field.
 */
export function getControllerVersion(): string {
  if (!wasm) return 'unknown';
  try {
    return wasm.constants().controller_version ?? 'unknown';
  } catch {
    return 'unknown';
  }
}

/**
 * The runtime's feature-extraction contract version (from the Rust constant
 * via wasm constants). Returns 'unknown' if the wasm build predates the field.
 */
export function getFeatureVersion(): string {
  if (!wasm) return 'unknown';
  try {
    return wasm.constants().feature_version ?? 'unknown';
  } catch {
    return 'unknown';
  }
}

/**
 * The runtime's analysis-pipeline contract version (from the Rust constant
 * via wasm constants). Versions HOW audio reaches the extractor (resampling
 * ownership, hop scheduling, epoch semantics) — distinct from the feature
 * FORMULA version. Returns 'unknown' if the wasm build predates the field.
 */
export function getAnalysisPipelineVersion(): string {
  if (!wasm) return 'unknown';
  try {
    return wasm.constants().analysis_pipeline_version ?? 'unknown';
  } catch {
    return 'unknown';
  }
}

/**
 * The runtime's Controls v2 contract version (from the Rust constant via
 * wasm constants). Returns 'unknown' if the wasm build predates the field.
 */
export function getControlsVersion(): string {
  if (!wasm) return 'unknown';
  try {
    return (wasm.constants() as Record<string, unknown>).controls_version as string ?? 'unknown';
  } catch {
    return 'unknown';
  }
}

export interface JuliaViewStateHandle {
  readonly zoom: number;
  readonly rotation: number;
  readonly color: { anchor_hue: number; chroma: number; lightness: number; harmony: string; accent_weight: number };
  readonly harmony_cooldown: number;
  readonly harmony_armed: boolean;
  applyControls(controls: JuliaViewControlsHandle): void;
}

export interface JuliaViewControlsHandle {
  free?(): void;
  readonly zoom_delta: number;
  readonly rotation_delta: number;
  readonly hue_delta: number;
  readonly chroma_delta: number;
  readonly lightness_delta: number;
  readonly accent_delta: number;
  readonly harmony_shift: number;
}

type JuliaWasmExtension = {
  JuliaViewState: new (zoom: number, rotation: number, color: unknown, harmony_cooldown: number, harmony_armed: boolean) => JuliaViewStateHandle;
  JuliaViewControls: new (zoom_delta: number, rotation_delta: number, hue_delta: number, chroma_delta: number, lightness_delta: number, accent_delta: number, harmony_shift: number) => JuliaViewControlsHandle;
};

export function getWasmModule(): WasmModule & Partial<JuliaWasmExtension> {
  return requireWasm() as WasmModule & Partial<JuliaWasmExtension>;
}

export function getPlayerLocationVersion(): string {
  return getWasmModule().playerLocationVersion();
}

export function createJuliaViewState(): JuliaViewStateHandle {
  const m = getWasmModule();
  if (typeof m.JuliaViewState !== 'function') {
    throw new Error('[orbitSynthesizer] wasm build has no JuliaViewState binding; rebuild wasm-orbit');
  }
  return new m.JuliaViewState(1.0, 0.0, null, 0, true);
}

export function createJuliaViewControls(view: {
  zoom_delta: number;
  rotation_delta: number;
  hue_delta: number;
  chroma_delta: number;
  lightness_delta: number;
  accent_delta: number;
  harmony_shift: number;
}): JuliaViewControlsHandle {
  const m = getWasmModule();
  if (typeof m.JuliaViewControls !== 'function') {
    throw new Error('[orbitSynthesizer] wasm build has no JuliaViewControls binding; rebuild wasm-orbit');
  }
  return new m.JuliaViewControls(
    view.zoom_delta,
    view.rotation_delta,
    view.hue_delta,
    view.chroma_delta,
    view.lightness_delta,
    view.accent_delta,
    view.harmony_shift
  );
}

/**
 * The wasm module's raw constants (runtime-core authority for SAMPLE_RATE,
 * HOP_LENGTH, N_FFT, WINDOW_FRAMES). Returns null before initOrbitSynth().
 * Consumers must handle null — there is no TypeScript fallback authority.
 */
export function getWasmConstants(): ReturnType<WasmModule['constants']> | null {
  if (!wasm) return null;
  try {
    return wasm.constants();
  } catch {
    return null;
  }
}

/**
 * Construct a fresh Rust `AnalysisTimebase` (issue #91) from the wasm
 * module. Throws if the wasm build predates the timebase binding — there is
 * no JS fallback, so the canonical clock cannot silently drift.
 */
export function createAnalysisTimebase(): import('./analysisTimebase').WasmAnalysisTimebase {
  const m = requireWasm();
  if (typeof m.AnalysisTimebase !== 'function') {
    throw new Error(
      '[orbitSynthesizer] wasm build has no AnalysisTimebase binding; rebuild wasm-orbit'
    );
  }
  return new m.AnalysisTimebase();
}

function requireWasm(): WasmModule {
  if (!wasm) {
    throw new Error(
      'orbitSynthesizer not initialized; call initOrbitSynth() first'
    );
  }
  return wasm;
}

export function createInitialState(_config: OrbitConfig): OrbitState {
  return {
    lobe: 1,
    subLobe: 0,
    s: 0.5,
    alpha: 0.5,
    omega: 1.0,
    theta: 0.0
  };
}

/**
 * Orbit-based Julia parameter synthesizer.
 *
 * Thin adapter over the canonical Rust `PlayerState` c-space integrator
 * (runtime-core compiled to WebAssembly via wasm-orbit). Unlike the old
 * closed-loop carrier, `PlayerState` holds `c` as persistent state and moves
 * it toward a model-driven target point on the Mandelbrot boundary, biased
 * along the Shore's contours via the minimap. This restores audio-driven
 * wandering and actually exercises the minimap (issue #88).
 */
export class OrbitSynthesizer {
  playerLocationObservation(): Float32Array {
    const observation = this.state.playerLocationObservation?.();
    if (!observation) throw new Error('Wasm has no Player location observation binding');
    return Float32Array.from(observation);
  }
  private kBands: number;
  private state: WasmOrbitController;

  constructor(kBands: number, initialState?: Partial<OrbitState>) {
    const m = requireWasm();
    this.kBands = kBands;
    this.state = new m.OrbitController(
      initialState?.s ?? 0.5,
      initialState?.alpha ?? 0.5,
      1.0
    );
  }

  useManualFlightBowl(): void {
    const controller = this.state as WasmOrbitController & { useManualFlightBowl: () => void };
    controller.useManualFlightBowl();
  }

  /** Current c (real part). */
  get cRe(): number {
    // OrbitController computes c on step; cache from last step.
    return this._lastC.real;
  }

  /** Current c (imaginary part). */
  get cIm(): number {
    return this._lastC.imag;
  }

  /** Current wobble phase (diagnostic). */
  get theta(): number {
    return this.state.theta;
  }

  /** Speed diagnostic: |dc| of last step (May controller has no velocity state). */
  get speed(): number {
    return this._lastSpeed;
  }

  private _lastC: Complex = { real: 0.0, imag: 0.0 };
  private _lastSpeed = 0.0;
  private _prevC: Complex | null = null;

  get lobe(): number {
    // PlayerState does not expose lobe as a getter; track it here.
    return this._lobe;
  }

  get subLobe(): number {
    return this._subLobe;
  }

  private _lobe = 1;
  private _subLobe = 0;

  /**
   * Apply model-predicted control signals to the Player state.
   */
  applyControls(signals: ControlSignals): void {
    this.state.apply_controls(signals.sTarget, signals.alpha);
  }

  /**
   * Seed the authoritative player c and/or planar velocity. Used by the
   * debug cockpit recorder for "approach from outside" trajectories that
   * start at a non-default c without paying the launch cost of crossing
   * the cardioid ridge from c=0. Both arguments are optional; when
   * omitted, the corresponding state is left untouched.
   */
  seed(c?: { re: number; im: number }, v?: { re: number; im: number }): void {
    const s = this.state as unknown as {
      setC?: (re: number, im: number) => void;
      setVelocity?: (vx: number, vy: number) => void;
    };
    if (c && typeof s.setC === 'function') s.setC(c.re, c.im);
    if (v && typeof s.setVelocity === 'function') s.setVelocity(v.re, v.im);
  }

  /** Refinement 1: momentum (persistent velocity + drag). Default OFF. */
  setMomentum(on: boolean, drag = 0.9): void {
    // wasm-bindgen exposes Rust setters as JS property setters:
    // set_momentum(on) -> `momentum` accessor, set_drag(d) -> `drag`.
    const s = this.state as unknown as {
      momentum: boolean;
      drag: number;
      set_momentum?: (on: boolean) => void;
      set_drag?: (d: number) => void;
    };
    if (typeof s.set_momentum === 'function') {
      s.set_momentum(on);
    } else {
      s.momentum = on;
    }
    if (typeof s.set_drag === 'function') {
      s.set_drag(drag);
    } else {
      s.drag = drag;
    }
  }

  /** Audio thrust: sustained loudness builds inertia (tangential acceleration). */
  setThrust(thrust: number): void {
    this.state.thrust = thrust;
  }

  /** Audio energy in [0,1]: loud audio pulls c toward the Shore (energy servo). */
  setEnergy(energy: number): void {
    this.state.energy = energy;
  }

  /**
   * Switch the active Mandelbrot lobe (section-change handling).
   * The May controller is cardioid-only; this is a no-op retained for API
   * compatibility with section-detection callers.
   */
  setLobe(lobe: number, subLobe = 0): void {
    this._lobe = lobe;
    this._subLobe = subLobe;
    const playerLike = this.state as unknown as WasmPlayerState;
    if (typeof playerLike.set_lobe === 'function') {
      playerLike.set_lobe(lobe, subLobe);
    }
  }

  /**
   * Advance the Player by dt and synthesize c(t).
   *
   * `h` is the transient/hit signal in [0, 1]; near 1 opens the Shore wall
   * (boundary crossing becomes easy — the "Skyrim clip"). Used for section
   * changes / onsets. Retained for legacy `orbit_controller` path; destination
   * manifold physics uses {@link stepWithControls} which is musically ignorant.
   */
  step(dt: number, bandGates: number[], h = 0.0): Complex {
    const gates = new Float64Array(Math.min(bandGates.length, this.kBands));
    for (let i = 0; i < gates.length; i++) {
      gates[i] = Math.max(0.0, Math.min(1.0, bandGates[i]));
    }
    const c = this.state.step(dt, Math.max(0.0, Math.min(1.0, h)), gates);
    if (this._prevC) {
      this._lastSpeed = Math.hypot(c.real - this._prevC.real, c.imag - this._prevC.imag);
    }
    this._prevC = { real: c.real, imag: c.imag };
    this._lastC = { real: c.real, imag: c.imag };
    return { real: c.real, imag: c.imag };
  }

  /**
   * Destination manifold step driven by Controls v2 (issue #107/#106).
   *
   * `controls.motion` resolves to a metric-consistent generalized drive
   * covector + PSD friction + bounded impulse; physics owns `G, Γ, U` and
   * integration. No musical feature (energy, transient h, band gates) is
   * needed — only the already-interpreted motion controls.
   */
  stepWithControls(
    dt: number,
    motion: { direction: [number, number]; throttle: number; brake: number; grip: number; impulse: number }
  ): Complex {
    const m = requireWasm() as unknown as { MotionControls?: new (...args: number[]) => unknown };
    let ctrl: unknown;
    if (m.MotionControls) {
      ctrl = new (m.MotionControls as new (...a: number[]) => unknown)(
        motion.direction[0],
        motion.direction[1],
        motion.throttle,
        motion.brake,
        motion.grip,
        motion.impulse
      );
    } else {
      // Mock / test double without WASM MotionControls binding
      ctrl = {
        direction_x: motion.direction[0],
        direction_y: motion.direction[1],
        throttle: motion.throttle,
        brake: motion.brake,
        grip: motion.grip,
        impulse: motion.impulse
      } as unknown as WasmMotionControls;
    }
    const s = this.state as unknown as {
      stepWithControls?: (dt: number, c: unknown) => { real: number; imag: number };
      step_with_controls?: (dt: number, c: unknown) => { real: number; imag: number };
    };
    let c: { real: number; imag: number };
    if (typeof s.stepWithControls === 'function') {
      c = s.stepWithControls(dt, ctrl);
    } else if (typeof s.step_with_controls === 'function') {
      c = s.step_with_controls(dt, ctrl);
    } else {
      throw new Error('[orbitSynthesizer] wasm build has no stepWithControls binding; rebuild wasm-orbit');
    }
    if (this._prevC) {
      this._lastSpeed = Math.hypot(c.real - this._prevC.real, c.imag - this._prevC.imag);
    }
    this._prevC = { real: c.real, imag: c.imag };
    this._lastC = { real: c.real, imag: c.imag };
    return { real: c.real, imag: c.imag };
  }

  /**
   * Typed accessor for the underlying wasm controller's read-only
   * DebugSnapshot seam (issue #111). Returns the controller object exposing
   * `debugSnapshot()`, or undefined when the wasm build predates the seam.
   * Diagnostic-only: the snapshot is a pure function of controller state.
   */
  debugSnapshotController(): { debugSnapshot?: () => unknown } | undefined {
    return this.state as unknown as { debugSnapshot?: () => unknown } | undefined;
  }
}

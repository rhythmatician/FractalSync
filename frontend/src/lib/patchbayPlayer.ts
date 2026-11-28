import type { AnalysisTick } from './analysisTimebase';
import { getWasmModule, initOrbitSynth } from './orbitSynthesizer';
import { PatchbayGainModel } from './patchbayGainModel';
import { PatchbayContinuityModel, PatchbayRoleModel, type ContinuityProposal } from './patchbayRoleModel';
import { PatchbayTransitionModel } from './patchbayRoutingModel';
import { PatchbayRepriseModel } from './patchbayRepriseModel';
import { PatchbayAttackBandModel } from './patchbayAttackBandModel';
import { PatchbayRelationshipDepthModel } from './patchbayRelationshipDepthModel';
import { PatchbayArticulationRanker } from './patchbayArticulationRanker';

const ARTICULATION_CHOICES = [
  { phase: 0, eccentricities: [0, 0] },
  { phase: Math.PI / 2, eccentricities: [0, 0] },
  { phase: -Math.PI / 2, eccentricities: [0, 0] },
  { phase: 0, eccentricities: [0.6, 0] },
  { phase: 0, eccentricities: [0, 0.6] },
] as const;

export type AttackBandLesson = { modelUrl: string } & (
  { tempos: [number, number] } | {
    rankerUrl: string;
    depth: number;
    liveDepth?: { modelUrl: string; floor: number };
  }
);

interface RelationshipCandidate {
  tempos: [number, number];
  coefficients: [number, number];
  confidence: [number, number];
  frequencyResidual: number;
  phaseVariance: number;
}

interface BoundMusicalSources {
  observe_tick(tick: AnalysisTick): unknown;
  free(): void;
  reset(): void;
  bindPatchbaySources(first: bigint, second: bigint): boolean;
  canRebindPatchbaySources(time: number): boolean;
  rebindPatchbaySources(first: bigint, second: bigint | undefined, time: number): boolean;
  bindPatchbaySolo(id: bigint): boolean;
  addPatchbaySecond(id: bigint, time: number): boolean;
  patchbaySourceSamples(): Float64Array;
  patchbayPairPresent(): boolean;
  patchbaySourceVectors(firstOffset: number, secondOffset: number,
    firstEccentricity?: number, secondEccentricity?: number, shape?: Float64Array): Float64Array;
  patchbayRotatingForecastJson?(
    offsets: Float64Array, eccentricities: Float64Array, shape: Float64Array | undefined,
    gains: Float64Array, dt: number, ticks: number,
  ): string;
  patchbayChooseSourceShape?(
    position: Float64Array, velocity: Float64Array, offsets: Float64Array,
    eccentricities: Float64Array, shape: Float64Array | undefined,
    gains: Float64Array, excursion: number, dt: number, ticksSinceRetarget: number,
  ): Float64Array | undefined;
  patchbayShiftedSamples(firstOffset: number, secondOffset: number): Float64Array;
  patchbayExcursion(base: number, depth: number, adaptive: boolean): number;
  patchbayObserveThrottle(throttle: number, limited: boolean, dt: number, geometryBlocked?: boolean, geometryClipped?: boolean): void;
  configurePatchbayRelationship(m: number, n: number, depth: number): boolean;
  configurePatchbayAttackBands?(a: number, hzA: number, b: number, hzB: number): boolean;
  patchbayRelationshipCandidatesJson?(): string;
  patchbayRelationshipDeviation?(): number;
  retargetPatchbayRelationshipDepth?(depth: number): boolean;
  patchbayRoleCandidatesJson(time: number): string;
  patchbayContinuityProposalsJson(time: number): string;
  acceptPatchbayReplacement(slot: number, id: bigint): boolean;
}

interface GestureTransition {
  advance(dt: number): Float64Array;
  retarget(mix: number, a: number, b: number): boolean;
  free(): void;
}

interface RepriseMemory {
  observe(features: Float64Array, remember: boolean): Float32Array;
  observeSpectral(features: Float64Array, chroma: Float64Array, remember: boolean): Float32Array;
  recallReady(time: number, matched: boolean, sourcesPresent: boolean, spectral?: boolean): boolean;
  matchedLogLevel?(): number | undefined;
  matchedLogCentroid?(): number | undefined;
  hasReference(): boolean;
  free(): void;
}

interface PatchbayRuntime {
  patchbayArticulationRankObservations?(
    position: Float64Array, velocity: Float64Array, rates: Float64Array, onset: Float64Array,
    excursion: number, dt: number,
  ): Float32Array;
  PatchbaySourceShapeTransition?: new (shape: Float64Array, duration: number) => {
    retarget(shape: Float64Array): boolean;
    advance(dt: number): Float64Array;
    free(): void;
  };
  PatchbayRepriseMemory: new () => RepriseMemory;
  patchbayAttackBandEvidence(window: Float64Array, first: number, second: number): Float32Array;
  patchbayRelationshipRankInput(confidence: Float64Array, residual: number, variance: number,
    coefficients: Uint32Array, evidence: Float32Array, scores: Float32Array): Float32Array;
  patchbayRelationshipDepthProbes(window: Float64Array, floor: number): Float32Array;
  CycleBank: new () => BoundMusicalSources;
  PatchbayGestureTransition: new (mix: number, a: number, b: number, duration: number) => GestureTransition;
  patchbayPairSupport(present: Uint8Array): number;
  patchbayTutorialBlendedPhysicsStepJson(position: Float64Array, velocity: Float64Array,
    distinct: Float64Array, vectors: Float64Array, gains: Float64Array, mix: number,
    maxSpeed: number, dt: number): string;
  patchbayTutorialGainWindow(samples: Float64Array): Float32Array;
  patchbayTutorialPhysicsStepJson(
    position: Float64Array, velocity: Float64Array, phases: Float64Array,
    gains: Float64Array, maxSpeed: number, dt: number,
  ): string;
  patchbayTutorialRotatingPhysicsStepJson: PatchbayRuntime["patchbayTutorialPhysicsStepJson"];
  patchbayGainBalanceChoiceJson?(
    position: Float64Array, velocity: Float64Array, rates: Float64Array, excursion: number, dt: number,
  ): string;
  patchbayTutorialRotatingTransitionExcursion?(
    position: Float64Array, velocity: Float64Array, vectors: Float64Array,
    ceiling: number, dt: number,
  ): number | undefined;
  patchbayTutorialWaypointStepJson(
    position: Float64Array, velocity: Float64Array, waypoint: Float64Array,
    maxSpeed: number, dt: number,
  ): string;
}

export interface PatchbayFrame {
  gainBalanceAction?: number;
  sourceShapeRetargeted?: number[];
  juliaSeed: { real: number; imag: number };
  recalled: boolean;
  referenceCaptured: boolean;
  repriseAccepted: boolean;
  repriseLogLevel?: number;
  repriseLogCentroid?: number;
}

interface PhysicsStep {
  end: [number, number];
  velocity: [number, number];
  arrived?: boolean;
  throttle: number;
  geometry_limited: boolean;
  command: { limited: boolean };
}
export interface AnchorPlanner {
  afterRoutingDecision: boolean;
  select(position: Float64Array, velocity: Float64Array, rotating: boolean):
    Promise<[number, number] | undefined>;
}

/** Fixed source lesson on the live audio clock. */
export class PatchbayPlayer {
  private readonly bank: BoundMusicalSources;
  private queue: Promise<void> = Promise.resolve();
  private position = new Float64Array([-0.7569, 0.1439]);
  private velocity = new Float64Array(2);
  private gains = new Float64Array(2);
  private window: number[] = [];
  private pairAvailability: number[] = [];
  private epoch: AnalysisTick['streamEpoch'] | undefined;
  private soloId: bigint | undefined;
  private sampleIndex: AnalysisTick['sampleIndex'] | undefined;
  private waypointPending = false;
  private anchorDecisionPending = false;
  private anchorRouting: boolean | undefined;
  private anchorRoutingWindows = 0;
  private plannedAnchorRouting: boolean | undefined;
  private plannedWaypoint: Float64Array | undefined;
  private transition: GestureTransition | undefined;
  private shapeTransition: InstanceType<NonNullable<PatchbayRuntime['PatchbaySourceShapeTransition']>> | undefined;
  private lastAdaptiveShapeTick: number | undefined;
  private gainBalance: { source: number; endTick: number } | undefined;
  private eccentricityTransitions: [GestureTransition, GestureTransition] | undefined;
  private articulationRanker: PatchbayArticulationRanker | undefined;
  private articulationBaseline: [number, number] | undefined;
  private articulationHistory: { rates: number[]; onset: number }[] = [];
  private articulationTicks = 0;
  private targetRotating = false;
  private transitionExcursion: number | undefined;
  private excursionProbeTicks = 0;
  private excursionWideningVotes = 0;
  private repriseMemory: RepriseMemory | undefined;
  private repriseArmed = false;
  private repriseHoldsRouting = false;
  private recalled = false;
  private repriseLogLevel: number | undefined;
  private repriseLogCentroid: number | undefined;
  private attackEvidence: number[][] = [];
  private nextAttackSelection = 0;
  private attackBandsBound = false;
  private depthWindow: number[] = [];
  private depthTicks = 0;
  private depthTarget: number | undefined;


  private constructor(
    private readonly runtime: PatchbayRuntime,
    private readonly model: PatchbayGainModel,
    private readonly selection: [bigint, bigint] | PatchbayRoleModel,
    private readonly continuity: PatchbayContinuityModel | undefined,
    private readonly rotating: boolean,
    private readonly relationship: [number, number, number] | undefined,
    private readonly envelopeDepth: number,
    private phaseOffsets: [number, number],
    private readonly waypoint: Float64Array | undefined,
    private readonly transitionModel: PatchbayTransitionModel | undefined,
    private readonly eccentricities: [number, number],
    private readonly sourceShape: Float64Array | undefined,
    private readonly excursion: { ceiling: number; adaptive: boolean },
    private readonly repriseModel: PatchbayRepriseModel | undefined,
    private readonly attackBands: [number, number, number, number] | undefined,
    private readonly attackSelector: { model: PatchbayAttackBandModel; lesson: AttackBandLesson } | undefined,
    private readonly depthSelector: { model: PatchbayRelationshipDepthModel; floor: number } | undefined,
    private readonly anchorPlanner: AnchorPlanner | undefined,
    initialAnchor?: [number, number],
    private readonly adaptiveShape = false,
    private readonly adaptiveBalance = false,
  ) {
    this.bank = new runtime.CycleBank();
    if (initialAnchor) this.position = Float64Array.from(initialAnchor);
  }

  static async load(modelUrl: string, selection: [bigint, bigint] | string, continuityUrl?: string, rotating = false,
    relationship?: [number, number, number], envelopeDepth = 0,
    phaseOffsets: [number, number] = [0, 0], waypoint?: [number, number], transitionUrl?: string,
    eccentricities: [number, number] = [0, 0], sourceShape?: Float64Array,
    excursion = { ceiling: 0.25, adaptive: false }, repriseUrl?: string,
    attackBands?: [number, number, number, number], attackLesson?: AttackBandLesson,
    anchorPlanner?: AnchorPlanner, initialAnchor?: [number, number], adaptiveShape = false,
    adaptiveBalance = false): Promise<PatchbayPlayer> {
    await initOrbitSynth();
    const runtime = getWasmModule() as ReturnType<typeof getWasmModule> & Partial<PatchbayRuntime>;
    if (adaptiveBalance && (!adaptiveShape || !runtime.patchbayGainBalanceChoiceJson)) {
      throw new Error("Adaptive balance requires adaptive shape and updated Player WASM");
    }
    if (!runtime.CycleBank || !runtime.patchbayTutorialGainWindow ||
        !runtime.patchbayTutorialPhysicsStepJson ||
        (rotating && !runtime.patchbayTutorialRotatingPhysicsStepJson) ||
        ((waypoint || anchorPlanner) && !runtime.patchbayTutorialWaypointStepJson) ||
        (transitionUrl && (!runtime.PatchbayGestureTransition || !runtime.patchbayPairSupport ||
          !runtime.patchbayTutorialBlendedPhysicsStepJson || !runtime.patchbayTutorialRotatingPhysicsStepJson))) {
      throw new Error('The loaded WebAssembly build does not include the patch-bay tutorial');
    }
    if (repriseUrl && (!transitionUrl || !runtime.PatchbayRepriseMemory)) {
      throw new Error("The reprise lesson requires routing transitions and WebAssembly memory");
    }
    const model = await PatchbayGainModel.load(modelUrl);
    let roles: [bigint, bigint] | PatchbayRoleModel | undefined;
    let continuity: PatchbayContinuityModel | undefined;
    let transitionModel: PatchbayTransitionModel | undefined;
    let repriseModel: PatchbayRepriseModel | undefined;
    let attackModel: PatchbayAttackBandModel | undefined;
    let depthModel: PatchbayRelationshipDepthModel | undefined;
    try {
      roles = typeof selection === "string" ? await PatchbayRoleModel.load(selection) : selection;
      continuity = continuityUrl ? await PatchbayContinuityModel.load(continuityUrl) : undefined;
      transitionModel = transitionUrl ? await PatchbayTransitionModel.load(transitionUrl) : undefined;
      repriseModel = repriseUrl ? await PatchbayRepriseModel.load(repriseUrl) : undefined;
      if (attackLesson && !runtime.patchbayAttackBandEvidence) throw new Error('Missing attack-band evidence in WebAssembly');
      const rankerUrl = attackLesson && 'rankerUrl' in attackLesson ? attackLesson.rankerUrl : undefined;
      if (rankerUrl && !runtime.patchbayRelationshipRankInput) throw new Error('Missing relationship ranking inputs in WebAssembly');
      attackModel = attackLesson ? await PatchbayAttackBandModel.load(attackLesson.modelUrl, rankerUrl) : undefined;
      const attackSelector = attackLesson && attackModel
        ? { model: attackModel, lesson: attackLesson } : undefined;
      const liveDepth = attackLesson && 'rankerUrl' in attackLesson ? attackLesson.liveDepth : undefined;
      if (liveDepth && !runtime.patchbayRelationshipDepthProbes) throw new Error('Missing live relationship depth inputs in WebAssembly');
      depthModel = liveDepth ? await PatchbayRelationshipDepthModel.load(liveDepth.modelUrl) : undefined;
      const depthSelector = liveDepth && depthModel ? { model: depthModel, floor: liveDepth.floor } : undefined;
    return new PatchbayPlayer(runtime as PatchbayRuntime, model, roles, continuity, rotating, relationship, envelopeDepth, phaseOffsets, waypoint && Float64Array.from(waypoint), transitionModel, eccentricities, sourceShape, excursion, repriseModel, attackBands, attackSelector, depthSelector, anchorPlanner, initialAnchor, adaptiveShape, adaptiveBalance);
    } catch (error) {
      await continuity?.release();
      await transitionModel?.release();
      await repriseModel?.release();
      await attackModel?.release();
      await depthModel?.release();
      if (roles instanceof PatchbayRoleModel) await roles.release();
      await model.release();
      throw error;
    }
  }

  inferTick(tick: AnalysisTick): Promise<PatchbayFrame> {
    const result = this.queue.then(() => this.step(tick));
    this.queue = result.then(() => undefined, () => undefined);
    return result;
  }

  async loadArticulationRanker(url: string, threshold: number | null): Promise<void> {
    if (!this.bank.patchbayRotatingForecastJson || !this.runtime.patchbayArticulationRankObservations) {
      throw new Error('The runtime cannot construct articulation observations');
    }
    this.articulationRanker = await PatchbayArticulationRanker.load(url, threshold);
    this.articulationBaseline = [...this.phaseOffsets];
  }

  private async selectArticulation(tick: AnalysisTick, shape: Float64Array | undefined, excursion: number): Promise<void> {
    if (!this.articulationRanker || !this.articulationBaseline || !this.bank.patchbayRotatingForecastJson ||
        !this.runtime.patchbayArticulationRankObservations) return;
    const bank = this.bank;
    const forecastCommand = bank.patchbayRotatingForecastJson?.bind(bank);
    if (!forecastCommand) return;
    const onset = tick.features[tick.features.length - 2];
    if (onset === undefined || !Number.isFinite(onset)) return;
    const baseline = this.articulationBaseline;
    const rates = ARTICULATION_CHOICES.flatMap(({ phase, eccentricities }, index) => {
      const forecast = JSON.parse(forecastCommand(
        Float64Array.from(index === 0 ? baseline : [phase, 0]),
        Float64Array.from(index === 0 ? this.eccentricities : eccentricities),
        shape, this.gains, tick.dtSeconds, 1,
      )) as number[][];
      return forecast[0] ?? [0, 0];
    });
    this.articulationHistory.push({ rates, onset });
    if (this.articulationHistory.length > 16) this.articulationHistory.shift();
    if (++this.articulationTicks % 24 !== 0 || this.articulationHistory.length !== 16) return;
    const observations = this.runtime.patchbayArticulationRankObservations(
      this.position, this.velocity, Float64Array.from(this.articulationHistory.flatMap(row => row.rates)),
      Float64Array.from(this.articulationHistory.map(row => row.onset)), excursion, tick.dtSeconds,
    );
    const { selected } = await this.articulationRanker.rank(observations);
    const { phase, eccentricities } = ARTICULATION_CHOICES[selected];
    this.retargetPhaseOffsets(selected === 0 ? baseline : [phase, 0]);
    const [first, second] = selected === 0 ? this.eccentricities : eccentricities;
    this.retargetEccentricities(first, second);
  }

  retargetPhaseOffsets(offsets: [number, number]): boolean {
    if (!offsets.every(value => Number.isFinite(value) && Math.abs(value) <= Math.PI)) return false;
    const Transition = this.runtime.PatchbayGestureTransition;
    if (!Transition) return false;
    const mix = Number(this.transitionModel ? this.targetRotating : this.rotating);
    this.transition ??= new Transition(mix, ...this.phaseOffsets, 0.25);
    if (!this.transition.retarget(mix, ...offsets)) return false;
    this.phaseOffsets = [...offsets];
    return true;
  }

  retargetSourceShape(shape: Float64Array): boolean {
    const Transition = this.runtime.PatchbaySourceShapeTransition;
    if (!Transition || shape.length !== 4) return false;
    this.shapeTransition ??= new Transition(this.sourceShape ?? Float64Array.of(1, 0, 1, 0), 0.25);
    return this.shapeTransition.retarget(shape);
  }

  retargetEccentricities(first: number, second: number): boolean {
    if (![first, second].every(value => Number.isFinite(value) && value >= 0 && value < 1)) return false;
    const Transition = this.runtime.PatchbayGestureTransition;
    if (!Transition) return false;
    this.eccentricityTransitions ??= [
      new Transition(this.eccentricities[0], 0, 0, 0.25),
      new Transition(this.eccentricities[1], 0, 0, 0.25),
    ];
    const [a, b] = this.eccentricityTransitions;
    return a.retarget(first, 0, 0) && b.retarget(second, 0, 0);
  }

  async release(): Promise<void> {
    await this.queue;
    this.bank.free();
    this.transition?.free();
    this.shapeTransition?.free();
    this.eccentricityTransitions?.forEach(transition => transition.free());
    await this.articulationRanker?.release();
    await this.model.release();
    if (this.selection instanceof PatchbayRoleModel) await this.selection.release();
    await this.continuity?.release();
    await this.transitionModel?.release();
    this.repriseMemory?.free();
    await this.repriseModel?.release();
    await this.attackSelector?.model.release();
    await this.depthSelector?.model.release();
  }

  private async selectAttackBands(tick: AnalysisTick): Promise<void> {
    if (!this.attackSelector || this.attackBandsBound || !tick.bandEnvelopes) return;
    const windowLength = Math.ceil(4 / tick.dtSeconds);
    this.attackEvidence.push(tick.bandEnvelopes);
    if (this.attackEvidence.length > windowLength) this.attackEvidence.shift();
    if (this.attackEvidence.length < windowLength || tick.timeSeconds < this.nextAttackSelection) return;
    this.nextAttackSelection = tick.timeSeconds + 1;
    const { lesson, model } = this.attackSelector;
    const window = Float64Array.from(this.attackEvidence.flat());
    if ('rankerUrl' in lesson) {
      const readCandidates = this.bank.patchbayRelationshipCandidatesJson;
      if (!readCandidates) throw new Error('Missing relationship candidates in WebAssembly');
      const candidates: RelationshipCandidate[] = JSON.parse(readCandidates.call(this.bank));
      const supported = candidates.map(candidate => ({
        candidate, evidence: this.runtime.patchbayAttackBandEvidence(window, ...candidate.tempos),
      })).filter(entry => entry.evidence.length === 18);
      if (!supported.length) return;
      const scores = await model.scores(Float32Array.from(supported.flatMap(
        entry => Array.from(entry.evidence),
      )), supported.length);
      const packed = supported.map(({ candidate, evidence }, index) =>
        this.runtime.patchbayRelationshipRankInput(
          Float64Array.from(candidate.confidence), candidate.frequencyResidual, candidate.phaseVariance,
          Uint32Array.from(candidate.coefficients), evidence, scores.subarray(index * 37, (index + 1) * 37),
        ));
      if (packed.some(row => row.length !== 12)) throw new Error('Invalid relationship observations');
      const selected = await model.selectRelationship(Float32Array.from(packed.flatMap(
        row => Array.from(row.subarray(2)),
      )), packed.length);
      if (selected === undefined) return;
      const { coefficients, tempos } = supported[selected].candidate;
      this.bindAttackBands([packed[selected][0], packed[selected][1]], tempos, [...coefficients, lesson.depth]);
      return;
    }
    if (!this.relationship) return;
    const tempos = lesson.tempos;
    const evidence = this.runtime.patchbayAttackBandEvidence(
      window, ...tempos,
    );
    if (evidence.length === 0) return;
    const pair = await model.select(evidence);
    if (!pair) return;
    this.bindAttackBands(pair, tempos, this.relationship);
  }

  private bindAttackBands(pair: [number, number], tempos: [number, number],
    relationship: [number, number, number]): void {
    if (!this.bank.configurePatchbayRelationship(...relationship) ||
        !this.bank.configurePatchbayAttackBands?.(pair[0], tempos[0], pair[1], tempos[1])) {
      throw new Error('Invalid learned attack-band binding');
    }
    this.attackBandsBound = true;
    this.depthTarget = relationship[2];
    this.attackEvidence = [];
  }

  private async selectRelationshipDepth(): Promise<void> {
    if (!this.depthSelector || !this.attackBandsBound) return;
    this.depthTicks++;
    if (this.depthTicks % 4 !== 0) return;
    const deviation = this.bank.patchbayRelationshipDeviation?.();
    if (deviation === undefined) throw new Error('Missing live relationship deviation in WebAssembly');
    this.depthWindow.push(deviation);
    if (this.depthWindow.length > 16) this.depthWindow.shift();
    if (this.depthWindow.length < 16 || this.depthTicks % 16 !== 0) return;
    const probes = this.runtime.patchbayRelationshipDepthProbes(
      Float64Array.from(this.depthWindow), this.depthSelector.floor,
    );
    const selected = await this.depthSelector.model.select(probes);
    if (selected === undefined || selected === this.depthTarget) return;
    if (!this.bank.retargetPatchbayRelationshipDepth?.(selected)) {
      throw new Error('Invalid live relationship depth');
    }
    this.depthTarget = selected;
  }

  private async planAnchor(rotating: boolean): Promise<void> {
    const destination = await this.anchorPlanner?.select(this.position, this.velocity, rotating);
    this.plannedWaypoint = destination ? Float64Array.from(destination) : this.waypoint;
    this.waypointPending = this.plannedWaypoint !== undefined;
    this.anchorDecisionPending = false;
    this.plannedAnchorRouting = rotating;
  }

  private async step(tick: AnalysisTick): Promise<PatchbayFrame> {
    if (this.epoch !== tick.streamEpoch ||
        (this.sampleIndex !== undefined && tick.sampleIndex <= this.sampleIndex)) {
      this.bank.reset();
      this.soloId = undefined;
      if (this.relationship && !this.attackSelector && !this.bank.configurePatchbayRelationship(...this.relationship)) {
        throw new Error("Invalid patch-bay relationship configuration");
      }
      if (this.attackBands && !this.bank.configurePatchbayAttackBands?.(...this.attackBands)) {
        throw new Error("Invalid patch-bay attack-band configuration");
      }
      this.epoch = tick.streamEpoch;
      this.window = [];
      this.pairAvailability = [];
      this.gains.fill(0);
      this.anchorDecisionPending = this.anchorPlanner?.afterRoutingDecision ?? false;
      this.anchorRouting = undefined;
      this.anchorRoutingWindows = 0;
      this.plannedAnchorRouting = undefined;
      this.waypointPending = false;
      if (!this.anchorDecisionPending) await this.planAnchor(this.rotating);
      this.transition?.free();
      this.targetRotating = this.rotating;
      this.transitionExcursion = undefined;
      this.excursionProbeTicks = 0;
      this.excursionWideningVotes = 0;
      this.articulationHistory = [];
      this.articulationTicks = 0;
      this.repriseMemory?.free();
      this.repriseMemory = this.repriseModel ? new this.runtime.PatchbayRepriseMemory() : undefined;
      this.repriseArmed = false;
      this.repriseHoldsRouting = false;
      this.recalled = false;
      this.repriseLogLevel = undefined;
      this.repriseLogCentroid = undefined;
      this.attackEvidence = [];
      this.nextAttackSelection = tick.timeSeconds +
        (this.attackSelector && 'rankerUrl' in this.attackSelector.lesson ? 10 : 4);
      this.attackBandsBound = false;
      this.depthWindow = [];
      this.depthTicks = 0;
      this.depthTarget = undefined;

      this.transition = this.transitionModel
        ? new this.runtime.PatchbayGestureTransition(Number(this.rotating), ...this.phaseOffsets, 0.25)
        : undefined;
    }
    this.bank.observe_tick(tick);
    await this.selectAttackBands(tick);
    await this.selectRelationshipDepth();
    this.sampleIndex = tick.sampleIndex;
    let samples = this.bank.patchbaySourceSamples();
    if (this.selection instanceof PatchbayRoleModel) {
      const candidates = JSON.parse(this.bank.patchbayRoleCandidatesJson(tick.timeSeconds));
      const canRebind = this.bank.canRebindPatchbaySources(tick.timeSeconds);
      if (tick.timeSeconds >= 12 && (samples.length === 0 || this.soloId !== undefined || canRebind)) {
        const supported = await this.selection.supported(candidates);
        if (canRebind && supported.length > 0) {
          const [first, second] = supported.slice(0, 2).sort((a, b) => a.hz - b.hz);
          const firstId = BigInt(first.id);
          const secondId = second ? BigInt(second.id) : undefined;
          if (this.bank.rebindPatchbaySources(firstId, secondId, tick.timeSeconds)) {
            this.gainBalance = undefined;
            this.soloId = secondId === undefined ? firstId : undefined;
            this.repriseHoldsRouting = false;
            this.recalled = false;
            this.repriseLogLevel = undefined;
            this.repriseLogCentroid = undefined;
            this.window = [];
            this.pairAvailability = [];
            this.gains.fill(0);
          }
        } else if (this.soloId !== undefined) {
          const second = supported.find(candidate => BigInt(candidate.id) !== this.soloId);
          if (second && supported.some(candidate => BigInt(candidate.id) === this.soloId) &&
              this.bank.addPatchbaySecond(BigInt(second.id), tick.timeSeconds)) {
            this.soloId = undefined;
          }
        } else if (supported.length >= 2) {
          const [first, second] = supported.slice(0, 2).sort((a, b) => a.hz - b.hz);
          this.bank.bindPatchbaySources(BigInt(first.id), BigInt(second.id));
        } else if (supported.length === 1) {
          const id = BigInt(supported[0].id);
          if (this.bank.bindPatchbaySolo(id)) this.soloId = id;
        }
        samples = this.bank.patchbaySourceSamples();
      }
    } else if (samples.length === 0 && this.bank.bindPatchbaySources(...this.selection)) {
      samples = this.bank.patchbaySourceSamples();
    }
    if (samples.length === 2) {
      const proposals = JSON.parse(this.bank.patchbayContinuityProposalsJson(tick.timeSeconds)) as
        [ContinuityProposal | null, ContinuityProposal | null] | null;
      if (this.continuity) {
        for (const [slot, proposal] of proposals?.entries() ?? []) {
          if (proposal && await this.continuity.accepts(proposal) &&
              this.bank.acceptPatchbayReplacement(slot, BigInt(proposal.id))) {
            this.gainBalance = undefined;
            if (slot === 0 && this.soloId !== undefined) this.soloId = BigInt(proposal.id);
          }
        }
        samples = this.bank.patchbaySourceSamples();
      }
    }
    if (samples.length === 2) {
      this.window.push(...samples);
      if (this.transitionModel) this.pairAvailability.push(Number(this.bank.patchbayPairPresent()));
      if (this.window.length === 64) {
        const window = Float64Array.from(this.window);
        const features = this.runtime.patchbayTutorialGainWindow(window);
        this.window = [];
        const availability = this.pairAvailability;
        this.pairAvailability = [];
        this.gains = Float64Array.from(await this.model.infer(features));
        if (this.transition && this.transitionModel) {
          const next = await this.transitionModel.select(
            this.runtime.patchbayPairSupport(Uint8Array.from(availability)), this.targetRotating,
          );
          if (this.repriseModel && this.targetRotating && !next && !this.repriseArmed) {
            this.repriseArmed = true;
            this.repriseHoldsRouting = true;
          }
          this.targetRotating = next && !this.repriseHoldsRouting;
          this.transition.retarget(Number(this.targetRotating), ...this.phaseOffsets);
          if (this.anchorPlanner?.afterRoutingDecision) {
            if (this.targetRotating !== this.anchorRouting) {
              this.anchorRouting = this.targetRotating;
              this.anchorRoutingWindows = 1;
            } else if (this.anchorRoutingWindows < 3) {
              this.anchorRoutingWindows++;
            }
            if (this.anchorDecisionPending || (this.anchorRoutingWindows === 3 &&
                this.targetRotating !== this.plannedAnchorRouting)) {
              await this.planAnchor(this.targetRotating);
            }
          }
        }
      }
    }

    const hadReference = this.repriseMemory?.hasReference();
    const similarity = this.repriseModel?.usesSpectralEvidence
      ? this.repriseMemory?.observeSpectral(Float64Array.from(tick.features),
        Float64Array.from(tick.repriseChroma ?? []), this.targetRotating)
      : this.repriseMemory?.observe(Float64Array.from(tick.features), this.targetRotating);
    const matched = this.repriseArmed && this.repriseModel && similarity?.length
      ? await this.repriseModel.matches(similarity) : false;
    const referenceCaptured = !hadReference && this.repriseMemory?.hasReference() === true;
    const repriseAccepted = this.repriseArmed && this.repriseMemory?.recallReady(
      tick.timeSeconds, matched, this.bank.patchbayPairPresent(), this.repriseModel?.usesSpectralEvidence,
    ) === true;
    if (repriseAccepted) {
      this.targetRotating = true;
      this.recalled = true;
      this.repriseLogLevel = this.repriseMemory?.matchedLogLevel?.();
      this.repriseLogCentroid = this.repriseMemory?.matchedLogCentroid?.();
      this.repriseArmed = false;
      this.repriseHoldsRouting = false;
      // The next routing decision should see support after the accepted
      // return, rather than the dropout that armed recognition.
      this.window = [];
      this.pairAvailability = [];
      if (this.transitionModel) this.transition?.retarget(1, ...this.phaseOffsets);
    }
    const [mix, offsetA, offsetB] = this.transition?.advance(tick.dtSeconds)
      ?? [Number(this.rotating), ...this.phaseOffsets];
    const navigating = this.waypointPending && this.plannedWaypoint;
    const currentShape = this.shapeTransition?.advance(tick.dtSeconds) ?? this.sourceShape;
    const eccentricityA = this.eccentricityTransitions?.[0].advance(tick.dtSeconds)[0] ?? this.eccentricities[0];
    const eccentricityB = this.eccentricityTransitions?.[1].advance(tick.dtSeconds)[0] ?? this.eccentricities[1];
    let rawVectors: Float64Array | undefined;
    const sourceVectors = () => rawVectors ??= this.bank.patchbaySourceVectors(
      offsetA, offsetB, eccentricityA, eccentricityB, currentShape,
    );
    if (!this.targetRotating || navigating) {
      this.transitionExcursion = undefined;
      this.excursionProbeTicks = 0;
      this.excursionWideningVotes = 0;
    } else if (this.excursion.adaptive && mix > 0 &&
        (this.transitionExcursion === undefined || ++this.excursionProbeTicks >= 16) &&
        this.runtime.patchbayTutorialRotatingTransitionExcursion) {
      const incoming = sourceVectors();
      this.excursionProbeTicks = 0;
      if (incoming.length === 4 && incoming.some(value => value !== 0)) {
        const proposed = this.runtime.patchbayTutorialRotatingTransitionExcursion(
          this.position, this.velocity, incoming, this.excursion.ceiling, tick.dtSeconds,
        ) ?? this.excursion.ceiling / 16;
        if (this.transitionExcursion === undefined || proposed <= this.transitionExcursion) {
          this.transitionExcursion = proposed;
          this.excursionWideningVotes = 0;
        } else if (++this.excursionWideningVotes === 2) {
          this.transitionExcursion = Math.min(proposed, 2 * this.transitionExcursion);
          this.excursionWideningVotes = 0;
        }
      } else {
        this.excursionWideningVotes = 0;
      }
    }
    const excursion = Math.min(
      this.bank.patchbayExcursion(this.excursion.ceiling, this.envelopeDepth, this.excursion.adaptive),
      this.transitionExcursion ?? Infinity,
    );
    if (mix === 1 && !navigating) {
      await this.selectArticulation(tick, currentShape, excursion);
    } else {
      this.articulationHistory = [];
      this.articulationTicks = 0;
    }
    const scaleSignals = (values: Float64Array, size: number) =>
      values.length > 0 ? values.map(value => value * excursion) : new Float64Array(size);
    const distinct = () => scaleSignals(this.bank.patchbayShiftedSamples(offsetA, offsetB), 2);
    const vectors = () => scaleSignals(sourceVectors(), 4);
    const audioTick = Math.round(tick.timeSeconds / tick.dtSeconds);
    if (this.gainBalance && (navigating || mix !== 1 || !this.bank.patchbayPairPresent() ||
        audioTick > this.gainBalance.endTick)) this.gainBalance = undefined;
    const rotatingGains = this.gainBalance
      ? this.gains.map((gain, source) => source === this.gainBalance?.source ? gain * 0.875 : gain)
      : this.gains;
    let result: string;
    if (navigating) {
      result = this.runtime.patchbayTutorialWaypointStepJson(
        this.position, this.velocity, navigating, 0.075, tick.dtSeconds,
      );
    } else if (mix === 0) {
      result = this.runtime.patchbayTutorialPhysicsStepJson(
        this.position, this.velocity, distinct(), this.gains, 0.15, tick.dtSeconds,
      );
    } else if (mix === 1) {
      result = this.runtime.patchbayTutorialRotatingPhysicsStepJson(
        this.position, this.velocity, vectors(), rotatingGains, 0.15, tick.dtSeconds,
      );
    } else {
      result = this.runtime.patchbayTutorialBlendedPhysicsStepJson(
        this.position, this.velocity, distinct(), vectors(), this.gains, mix, 0.15, tick.dtSeconds,
      );
    }
    const step = JSON.parse(result) as PhysicsStep | null;
    if (this.excursion.adaptive && !navigating) {
      this.bank.patchbayObserveThrottle(
        step?.throttle ?? 0, step?.command.limited ?? false, tick.dtSeconds, !step, step?.geometry_limited ?? false,
      );
    }
    if (step) {
      this.position = Float64Array.from(step.end);
      this.velocity = Float64Array.from(step.velocity);
      if (step.arrived) this.waypointPending = false;
    }
    let sourceShapeRetargeted: number[] | undefined;
    let gainBalanceAction: number | undefined;
    if (this.adaptiveShape && !navigating && mix === 1 && this.bank.patchbayPairPresent() &&
        audioTick % 16 === 0) {
      const target = this.bank.patchbayChooseSourceShape?.(
        this.position, this.velocity, Float64Array.of(offsetA, offsetB),
        Float64Array.of(eccentricityA, eccentricityB), currentShape, rotatingGains, excursion, tick.dtSeconds,
        this.lastAdaptiveShapeTick === undefined ? 32 : Math.max(0, audioTick - this.lastAdaptiveShapeTick),
      );
      if (target && this.retargetSourceShape(target)) {
        this.lastAdaptiveShapeTick = audioTick;
        sourceShapeRetargeted = Array.from(target);
        if (this.adaptiveBalance && !this.gainBalance && this.bank.patchbayRotatingForecastJson &&
            this.runtime.patchbayGainBalanceChoiceJson) {
          const offsets = Float64Array.of(offsetA, offsetB);
          const eccentricities = Float64Array.of(eccentricityA, eccentricityB);
          const forecast = (gains: Float64Array) => JSON.parse(this.bank.patchbayRotatingForecastJson!(
            offsets, eccentricities, target, gains, tick.dtSeconds, 30,
          )) as [number, number][];
          const first = forecast(Float64Array.of(this.gains[0], 0));
          const second = forecast(Float64Array.of(0, this.gains[1]));
          if (first.length === 30 && second.length === 30) {
            const [action] = JSON.parse(this.runtime.patchbayGainBalanceChoiceJson(
              this.position, this.velocity,
              Float64Array.from(first.flatMap((pair, index) => [...pair, ...second[index]])),
              excursion, tick.dtSeconds,
            )) as [number, unknown];
            gainBalanceAction = action;
            if (action > 0) this.gainBalance = { source: action - 1, endTick: audioTick + 30 };
          }
        }
      }
    }
    return { juliaSeed: { real: this.position[0], imag: this.position[1] }, recalled: this.recalled,
      sourceShapeRetargeted,
      gainBalanceAction,
      referenceCaptured, repriseAccepted, repriseLogLevel: this.repriseLogLevel,
      repriseLogCentroid: this.repriseLogCentroid };
  }
}

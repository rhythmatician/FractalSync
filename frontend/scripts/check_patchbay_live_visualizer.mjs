import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const [origin, audioPath, modelPath, ids, roleModelPath, continuityModelPath, routingModelPath, expectedRouting, envelopeModelPath, phaseModelPath, anchorModelPath, anchorChoicesPath] = process.argv.slice(2);
const observeOnly = process.env.PATCHBAY_OBSERVE_ONLY === "1";
if (!ids) throw new Error('Usage: check_patchbay_live_visualizer ORIGIN AUDIO MODEL SOURCE_IDS');
const browser = await chromium.launch({
  args: ['--autoplay-policy=no-user-gesture-required', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
});
replay: try {
  const page = await browser.newPage({ viewport: { width: 700, height: 500 } });
  const errors = [];
  let rendererUrl;
  let playerUrl;
  let routingUrl;
  let roleUrl;
  const checkRebinding = process.env.PATCHBAY_CHECK_REBINDING === "1";
  const checkDropouts = process.env.PATCHBAY_CHECK_DROPOUTS === "1";
  const exerciseSolo = process.env.PATCHBAY_EXERCISE_SOLO === "1";
  const capturePath = process.env.PATCHBAY_CAPTURE_RELATIONSHIP;
  const vectorPath = process.env.PATCHBAY_CAPTURE_VECTORS;
  const excursionPath = process.env.PATCHBAY_CAPTURE_EXCURSION;
  const adaptiveBalance = process.env.PATCHBAY_TEST_ADAPTIVE_BALANCE === "1";
  const balanceStart = Number(process.env.PATCHBAY_TEST_SHAPE_BALANCE_AT ?? Infinity);
  const shapeRankerPath = process.env.PATCHBAY_TEST_SHAPE_RANKER;
  if (adaptiveBalance && (!shapeRankerPath || Number.isFinite(balanceStart))) {
    throw new Error("Adaptive balance requires a shape ranker and no scheduled balance");
  }
  const shapeRankerStop = Number(process.env.PATCHBAY_TEST_SHAPE_RANKER_STOP ?? Infinity);
  if (!(shapeRankerStop > 0)) throw new Error("Expected a positive shape ranker cutoff");
  const shapeRankerMargin = Number(process.env.PATCHBAY_TEST_SHAPE_RANKER_MARGIN ?? 0);
  if (!Number.isFinite(shapeRankerMargin) || shapeRankerMargin < 0) {
    throw new Error("Expected a finite nonnegative shape ranker margin");
  }
  const captureShapeTransitions = process.env.PATCHBAY_CAPTURE_SHAPE_TRANSITIONS === "1";
  const selectShapeByHeadroom = Boolean(shapeRankerPath) || process.env.PATCHBAY_TEST_SHAPE_HEADROOM === "1";
  const shapeDwellTicks = Number(process.env.PATCHBAY_TEST_SHAPE_DWELL_TICKS ?? 0);
  const shapeDwellOverride = Number(process.env.PATCHBAY_TEST_SHAPE_DWELL_OVERRIDE ?? 31);
  if (!Number.isInteger(shapeDwellTicks) || shapeDwellTicks < 0) {
    throw new Error("Expected a nonnegative number of shape dwell ticks");
  }
  if (!Number.isInteger(shapeDwellOverride) || shapeDwellOverride < 1 || shapeDwellOverride > 31) {
    throw new Error("Expected a shape dwell override from one to 31 predicted ticks");
  }
  if (selectShapeByHeadroom && !excursionPath) {
    throw new Error("Shape headroom playback requires PATCHBAY_CAPTURE_EXCURSION");
  }
  const captureShapeForecasts = selectShapeByHeadroom || process.env.PATCHBAY_CAPTURE_SHAPE_FORECASTS === "1";
  const captureArticulation = process.env.PATCHBAY_CAPTURE_ARTICULATION === "1";
  const timingSchedulePath = process.env.PATCHBAY_TEST_TIMING_SCHEDULE;
  const liveTimingPreview = process.env.PATCHBAY_TEST_LIVE_TIMING_PREVIEW === "1";
  const requireTimingAgreement = process.env.PATCHBAY_TEST_TIMING_AGREEMENT === "1";
  const keplerOnlyPreview = process.env.PATCHBAY_TEST_TIMING_KEPLER_ONLY === "1";
  const timingPreviewZoom = Number(process.env.PATCHBAY_TEST_TIMING_ZOOM ?? 1.6);
  if (liveTimingPreview && !(Number.isFinite(timingPreviewZoom) && timingPreviewZoom > 0)) {
    throw new Error("Expected a positive timing preview zoom");
  }
  const timingSchedule = timingSchedulePath ? JSON.parse(await readFile(timingSchedulePath, "utf8")) : [];
  const selectArticulation = process.env.PATCHBAY_TEST_SELECT_ARTICULATION === "1";
  const shapeRetargetTime = Number(process.env.PATCHBAY_TEST_SHAPE_RETARGET_AT ?? 0);
  const phaseRetargetTime = Number(process.env.PATCHBAY_TEST_PHASE_RETARGET_AT ?? 0);
  const keplerRetargetTime = Number(process.env.PATCHBAY_TEST_KEPLER_RETARGET_AT ?? 0);
  page.on("request", request => {
    const path = new URL(request.url()).pathname;
    if (path === "/src/lib/juliaRenderer.ts") rendererUrl = request.url();
    if (path === "/src/lib/patchbayRoleModel.ts") roleUrl = request.url();
    if (path === "/src/lib/patchbayPlayer.ts") playerUrl = request.url();
    if (path === "/src/lib/patchbayRoutingModel.ts") routingUrl = request.url();
  });
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', event => {
    if (event.type() === 'error') errors.push(event.text());
  });
  await page.route('**/__patchbay_test.onnx', route => route.fulfill({
    path: resolve(modelPath), contentType: 'application/octet-stream',
  }));
  await page.route('**/api/shader/julia.frag', route => route.fulfill({
    path: resolve('shared/shaders/julia.frag'), contentType: 'text/plain',
  }));
  const url = new URL(origin);
  url.searchParams.set('patchbayModel', '/__patchbay_test.onnx');
  if (process.env.PATCHBAY_ARTICULATION_MODEL) {
    await page.route('**/__patchbay_articulation.onnx', route => route.fulfill({
      path: resolve(process.env.PATCHBAY_ARTICULATION_MODEL), contentType: 'application/octet-stream',
    }));
    url.searchParams.set('patchbayArticulationModel', '/__patchbay_articulation.onnx');
    url.searchParams.set('patchbayArticulationThreshold', process.env.PATCHBAY_ARTICULATION_THRESHOLD ?? '0.016');
  }
  if (process.env.PATCHBAY_ATTACK_BAND_MODEL) {
    await page.route('**/__patchbay_attack_bands.onnx', route => route.fulfill({
      path: resolve(process.env.PATCHBAY_ATTACK_BAND_MODEL), contentType: 'application/octet-stream',
    }));
    url.searchParams.set('patchbayAttackBandModel', '/__patchbay_attack_bands.onnx');
  }
  if (process.env.PATCHBAY_RATIO_MODEL) {
    await page.route('**/__patchbay_ratio.onnx', route => route.fulfill({
      path: resolve(process.env.PATCHBAY_RATIO_MODEL), contentType: 'application/octet-stream',
    }));
    url.searchParams.set('patchbayRatioModel', '/__patchbay_ratio.onnx');
  }
  if (process.env.PATCHBAY_RATIO_DEPTH_MODEL) {
    await page.route('**/__patchbay_ratio_depth.onnx', route => route.fulfill({
      path: resolve(process.env.PATCHBAY_RATIO_DEPTH_MODEL), contentType: 'application/octet-stream',
    }));
    url.searchParams.set('patchbayRatioDepthModel', '/__patchbay_ratio_depth.onnx');
  }
  if (roleModelPath && roleModelPath !== "-") {
    await page.route('**/__patchbay_role.onnx', route => route.fulfill({
      path: resolve(roleModelPath), contentType: 'application/octet-stream',
    }));
    url.searchParams.set('patchbayRoleModel', '/__patchbay_role.onnx');
  } else {
    url.searchParams.set('patchbaySources', ids);
  }
  if (routingModelPath && routingModelPath !== "-") {
    await page.route("**/__patchbay_routing.onnx", route => route.fulfill({
      path: resolve(routingModelPath), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayRoutingModel", "/__patchbay_routing.onnx");
  }
  if (continuityModelPath && continuityModelPath !== "-") {
    await page.route("**/__patchbay_continuity.onnx", route => route.fulfill({
      path: resolve(continuityModelPath), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayContinuityModel", "/__patchbay_continuity.onnx");
  }
  if (envelopeModelPath && envelopeModelPath !== "-") {
    await page.route("**/__patchbay_envelope.onnx", route => route.fulfill({
      path: resolve(envelopeModelPath), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayEnvelopeModel", "/__patchbay_envelope.onnx");
  }
  if (phaseModelPath && phaseModelPath !== "-") {
    await page.route("**/__patchbay_phase.onnx", route => route.fulfill({
      path: resolve(phaseModelPath), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayPhaseModel", "/__patchbay_phase.onnx");
  }
  if (anchorModelPath) {
    await page.route("**/__patchbay_anchor.onnx", route => route.fulfill({
      path: resolve(anchorModelPath), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayAnchorModel", "/__patchbay_anchor.onnx");
    if (anchorChoicesPath) {
      await page.route("**/__patchbay_anchors.json", route => route.fulfill({
        path: resolve(anchorChoicesPath), contentType: "application/json",
      }));
      url.searchParams.set("patchbayAnchorCandidates", "/__patchbay_anchors.json");
    }
  }
  const expectedWaypoint = url.searchParams.get("expectedWaypoint") ?? url.searchParams.get("patchbayWaypoint");
  const nextWaypoint = process.env.PATCHBAY_EXPECT_NEXT_WAYPOINT?.split(",").map(Number);
  if (process.env.PATCHBAY_PRESENTATION_MODEL) {
    await page.route("**/__patchbay_presentation.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_PRESENTATION_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayPresentationModel", "/__patchbay_presentation.onnx");
  }
  const expectedView = url.searchParams.get("patchbayViewTarget")?.split(",").map(Number);
  if (process.env.PATCHBAY_TRANSITION_MODEL) {
    await page.route("**/__patchbay_transition.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_TRANSITION_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayTransitionModel", "/__patchbay_transition.onnx");
  }
  if (process.env.PATCHBAY_SHAPE_MODEL) {
    await page.route("**/__patchbay_shape.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_SHAPE_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayShapeModel", "/__patchbay_shape.onnx");
  }
  if (process.env.PATCHBAY_KEPLER_MODEL) {
    await page.route("**/__patchbay_kepler.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_KEPLER_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayKeplerModel", "/__patchbay_kepler.onnx");
  }
  if (process.env.PATCHBAY_REPRISE_MODEL) {
    await page.route("**/__patchbay_reprise.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_REPRISE_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayRepriseModel", "/__patchbay_reprise.onnx");
  }
  const learnedRepriseView = Boolean(process.env.PATCHBAY_REPRISE_VIEW_MODEL);
  const expectLearnedZoom = learnedRepriseView && process.env.PATCHBAY_EXPECT_REPRISE === "1" &&
    process.env.PATCHBAY_EXPECT_REPRISE_ZOOM !== "hold";
  const zoomDirection = process.env.PATCHBAY_EXPECT_REPRISE_ZOOM === "out" ? -1 : 1;
  if (learnedRepriseView) {
    await page.route("**/__patchbay_reprise_view.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_REPRISE_VIEW_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayRepriseViewModel", "/__patchbay_reprise_view.onnx");
  }
  if (process.env.PATCHBAY_CAMERA_TURN_MODEL) {
    await page.route("**/__patchbay_camera_turn.onnx", route => route.fulfill({
      path: resolve(process.env.PATCHBAY_CAMERA_TURN_MODEL), contentType: "application/octet-stream",
    }));
    url.searchParams.set("patchbayCameraTurnModel", "/__patchbay_camera_turn.onnx");
  }
  const expectedRepriseView = url.searchParams.get("patchbayRepriseView")?.split(",").map(Number);
  if (shapeRankerPath) {
    await page.route("**/__patchbay_shape_ranker.onnx", route => route.fulfill({
      path: resolve(shapeRankerPath), contentType: "application/octet-stream",
    }));
  }
  await page.goto(url.href);
  const start = page.getByRole('button', { name: /Start Visualization/ });
  await start.waitFor();
  assert.ok(rendererUrl, "Expected the visualizer renderer module");
  if (capturePath || vectorPath || excursionPath) assert.ok(playerUrl, "Expected the live Player module");
  if (observeOnly && process.env.PATCHBAY_TRANSITION_MODEL) assert.ok(routingUrl);
  if (exerciseSolo) assert.ok(roleUrl, "Expected the live role model module");
  await page.evaluate(async ({ captureExcursion, captureShapeForecasts, captureShapeTransitions, selectShapeByHeadroom, shapeRankerEnabled, adaptiveBalance, balanceStart, shapeRankerStop, shapeRankerMargin, shapeDwellTicks, shapeDwellOverride, captureArticulation, selectArticulation, timingSchedule, liveTimingPreview, requireTimingAgreement, keplerOnlyPreview, timingPreviewZoom, shapeRetargetTime, phaseRetargetTime, keplerRetargetTime, checkNavigation, captureVectors, checkCamera, checkRebinding, checkDropouts, roleUrl, waypoint, nextWaypoint, rendererUrl, capturePlayerUrl, routingUrl, expectedView, expectedRepriseView }) => {
    let nextShapeDecisionTick = 0;
    let balance = balanceStart === null ? null : { time: balanceStart, source: 0 };
    const shapeRanker = shapeRankerEnabled
      ? await (await import('/src/lib/patchbayShapeRanker.ts')).loadPatchbayShapeRanker('/__patchbay_shape_ranker.onnx')
      : null;
    const { JuliaRenderer } = await import(rendererUrl);
    const update = JuliaRenderer.prototype.updateParameters;
    const wasm = await import('/wasm/orbit_synth_wasm.js');
    const observe = wasm.CycleBank.prototype.observe_tick;
    const sourceSamples = wasm.CycleBank.prototype.patchbaySourceSamples;
    const vectors = wasm.CycleBank.prototype.patchbaySourceVectors;
    const excursion = wasm.CycleBank.prototype.patchbayExcursion;
    const bind = wasm.CycleBank.prototype.bindPatchbaySources;
    const propose = wasm.CycleBank.prototype.patchbayContinuityProposalsJson;
    const advanceTransition = wasm.PatchbayGestureTransition?.prototype.advance;
    const replace = wasm.CycleBank.prototype.acceptPatchbayReplacement;
    window.patchbayTest = { seeds: new Set(), updates: 0, seen: [], bindings: [], proposals: 0, replacements: 0, vectorCalls: 0, minimumFlattening: 1, excursions: new Set(), envelopeDepths: new Set(), quarterTurnChecks: 0, offsets: null, reachedWaypoint: false, movedAfterWaypoint: false, zooms: new Set(), rotations: new Set(), hues: new Set(), lastView: null, targetHold: 0, mixes: new Set(), routingEndpoints: [], recentSourceCounts: [], keplerChanges: 0, axisShapeChecks: 0, selectedShape: null, handoff: null, eccentricities: null, reprisePeakMix: 0, originalViewHeld: false };
    if (roleUrl) {
      const { PatchbayRoleModel } = await import(roleUrl);
      const supported = PatchbayRoleModel.prototype.supported;
      PatchbayRoleModel.prototype.supported = async function (candidates) {
        const ranked = await supported.call(this, candidates);
        return window.patchbayTest.analysisTime < 12.5 ? ranked.slice(0, 1) : ranked;
      };
      const solo = wasm.CycleBank.prototype.bindPatchbaySolo;
      wasm.CycleBank.prototype.bindPatchbaySolo = function (id) {
        const bound = solo.call(this, id);
        if (bound) {
          window.patchbayTest.solo = {
            id: Number(id), gains: [...this.patchbayReplacementGains()],
          };
        }
        return bound;
      };
      const add = wasm.CycleBank.prototype.addPatchbaySecond;
      wasm.CycleBank.prototype.addPatchbaySecond = function (id, time) {
        const before = JSON.parse(this.patchbaySourcePhasesJson());
        const added = add.call(this, id, time);
        if (added) {
          window.patchbayTest.promotion = {
            id: Number(id), before, after: JSON.parse(this.patchbaySourcePhasesJson()),
            gains: [...this.patchbayReplacementGains()],
          };
        }
        return added;
      };
    }
    if (checkRebinding) {
      const rebind = wasm.CycleBank.prototype.rebindPatchbaySources;
      window.patchbayTest.rebindings = [];
      wasm.CycleBank.prototype.rebindPatchbaySources = function (first, second, time) {
        const before = JSON.parse(this.patchbaySourcePhasesJson());
        const rebound = rebind.call(this, first, second, time);
        if (rebound) {
          window.patchbayTest.rebindings.push({
            time, first: Number(first), second: second === undefined ? null : Number(second),
            before, after: JSON.parse(this.patchbaySourcePhasesJson()),
          });
        }
        return rebound;
      };
    }
    if (checkDropouts) {
      const shifted = wasm.CycleBank.prototype.patchbayShiftedSamples;
      const previous = new WeakMap();
      const dropouts = { fading: 0, muted: 0, returning: 0 };
      window.patchbayTest.dropouts = dropouts;
      wasm.CycleBank.prototype.patchbayShiftedSamples = function (...offsets) {
        const result = shifted.call(this, ...offsets);
        const phases = JSON.parse(this.patchbaySourcePhasesJson());
        const gains = this.patchbayReplacementGains();
        const absent = previous.get(this) ?? [false, false];
        phases?.forEach((phase, slot) => {
          if (phase === null && gains[slot] > 0 && gains[slot] < 1 && result[slot] !== 0) dropouts.fading++;
          if (phase === null && gains[slot] === 0 && result[slot] === 0) dropouts.muted++;
          if (phase !== null && absent[slot] && gains[slot] === 0 && result[slot] === 0) dropouts.returning++;
        });
        if (phases) previous.set(this, phases.map(phase => phase === null));
        return result;
      };
    }
    if (checkCamera) {
      const renderFrozen = JuliaRenderer.prototype.renderFrozen;
      JuliaRenderer.prototype.renderFrozen = function (params) {
        renderFrozen.call(this, params);
        window.patchbayTest.cameraProbeCount = (window.patchbayTest.cameraProbeCount ?? 0) + 1;
        const preview = document.createElement("canvas");
        preview.width = preview.height = 64;
        const context = preview.getContext("2d");
        context.imageSmoothingQuality = "high";
        context.drawImage(this.canvas, 40, 40, 320, 320, 0, 0, 64, 64);
        const rgba = new Uint8Array(context.getImageData(0, 0, 64, 64).data.buffer);
        window.patchbayTest.cameraPreview ??= {
          score: wasm.patchbayCameraTurnSensitivity(rgba, 64),
          seed: params.juliaSeed,
          originalOffset: params.viewRotation - expectedView?.[1],
        };
      };
    }
    const recallReady = wasm.PatchbayRepriseMemory?.prototype.recallReady;
    const repriseTiming = new WeakMap();
    for (const name of ["observe", "observeSpectral"]) {
      const observeReprise = wasm.PatchbayRepriseMemory?.prototype[name];
      if (!observeReprise) continue;
      wasm.PatchbayRepriseMemory.prototype[name] = function (...args) {
        const comparison = observeReprise.call(this, ...args);
        const remember = args.at(-1);
        let timing = repriseTiming.get(this);
        if (!timing) {
          timing = { previousRememberTick: null, referenceEnd: null, matchEnd: null };
          repriseTiming.set(this, timing);
        }
        if (comparison.length && timing.referenceEnd === null) {
          timing.referenceEnd = timing.previousRememberTick;
        }
        if (remember) timing.previousRememberTick = window.patchbayTest.analysisTime;
        return comparison;
      };
    }
    if (recallReady) {
      wasm.PatchbayRepriseMemory.prototype.recallReady = function (time, matched, pairPresent, spectral) {
        const ready = recallReady.call(this, time, matched, pairPresent, spectral);
        const stats = window.patchbayTest.repriseEvidence ??= {
          matches: 0, available: 0, accepted: 0, lastMatch: null, lastAcceptance: null,
        };
        const timing = repriseTiming.get(this);
        if (matched) {
          stats.matches++;
          stats.lastMatch = time;
          if (timing) timing.matchEnd = time;
          (window.patchbayTest.repriseMatches ??= []).push({
            referenceEnd: timing?.referenceEnd, matchEnd: time, pairPresent,
          });
        }
        if (pairPresent) stats.available++;
        if (ready) {
          stats.accepted++;
          stats.lastAcceptance = time;
          (window.patchbayTest.repriseEvents ??= []).push({
            referenceEnd: timing?.referenceEnd, matchEnd: timing?.matchEnd, acceptedAt: time,
            matchedLogLevel: this.matchedLogLevel?.(),
            matchedLogCentroid: this.matchedLogCentroid?.(),
            matchedOnsetLag: this.matchedOnsetLag?.(),
          });
        }
        return ready;
      };
    }
    if (routingUrl) {
      const { PatchbayTransitionModel } = await import(routingUrl);
      const select = PatchbayTransitionModel.prototype.select;
      PatchbayTransitionModel.prototype.select = async function (support, previous) {
        const time = window.patchbayTest.analysisTime;
        const rotating = await select.call(this, support, previous);
        (window.patchbayTest.routingDecisions ??= []).push({ time, support, previous, rotating });
        return rotating;
      };
    }
    if (capturePlayerUrl) {
      const { PatchbayPlayer } = await import(capturePlayerUrl);
      let previewFrame;
      if (liveTimingPreview) {
        const { JuliaRenderer } = await import(rendererUrl);
        const canvas = document.createElement("canvas");
        canvas.style.cssText = "position:absolute;left:-1000px;width:96px;height:96px";
        document.body.append(canvas);
        const renderer = new JuliaRenderer(canvas);
        await renderer.init();
        const gl = canvas.getContext("webgl");
        if (!gl) throw new Error("Timing preview needs WebGL");
        gl.disable(gl.DITHER);
        renderer.setRimIntensity(0.08);
        previewFrame = ([real, imag]) => {
          renderer.renderFrozen({ zoom: timingPreviewZoom, colorHue: 0.5, colorSat: 0.75,
            colorBright: 0.6, speed: 0, juliaSeed: { real, imag } });
          const pixels = new Uint8Array(4 * canvas.width * canvas.height);
          gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
          if (gl.getError() !== gl.NO_ERROR) throw new Error("Timing preview readback failed");
          return pixels;
        };
      }
      const previewHistory = [];
      if (new URL(location.href).searchParams.has("patchbayArticulationModel")) {
        const { PatchbayArticulationRanker } = await import("/src/lib/patchbayArticulationRanker.ts");
        const rank = PatchbayArticulationRanker.prototype.rank;
        PatchbayArticulationRanker.prototype.rank = async function (observations) {
          const result = await rank.call(this, observations);
          window.patchbayTest.articulationInference = result.selected;
          return result;
        };
      }
      if (checkNavigation) {
        const plan = PatchbayPlayer.prototype.planAnchor;
        PatchbayPlayer.prototype.planAnchor = async function (rotating) {
          const origin = Array.from(this.position);
          await plan.call(this, rotating);
          (window.patchbayTest.anchorPlans ??= []).push({
            origin, rotating,
            destination: this.plannedWaypoint ? Array.from(this.plannedWaypoint) : null,
          });
        };
      }
      const infer = PatchbayPlayer.prototype.inferTick;
      PatchbayPlayer.prototype.inferTick = async function (tick) {
        const timing = timingSchedule[window.patchbayTest.timingScheduleIndex ?? 0];
        if (timing && tick.timeSeconds >= timing.time) {
          if (!this.retargetPhaseOffsets(timing.offsets) || !this.retargetEccentricities(...timing.eccentricities)) {
            throw new Error("Timing schedule retarget rejected");
          }
          window.patchbayTest.timingScheduleIndex = (window.patchbayTest.timingScheduleIndex ?? 0) + 1;
        }
        if (keplerRetargetTime > 0 && tick.timeSeconds >= keplerRetargetTime &&
            !window.patchbayTest.keplerRetargeted) {
          if (!this.retargetEccentricities(0.6, 0.3)) throw Error("Kepler retarget rejected");
          window.patchbayTest.keplerRetargeted = true;
        }
        if (phaseRetargetTime > 0 && tick.timeSeconds >= phaseRetargetTime &&
            !window.patchbayTest.phaseRetargeted) {
          if (!this.retargetPhaseOffsets([Math.PI / 2, -Math.PI / 2])) throw Error("Phase retarget rejected");
          window.patchbayTest.phaseRetargeted = true;
        }
        if (shapeRetargetTime > 0 && tick.timeSeconds >= shapeRetargetTime) {
          const stage = window.patchbayTest.shapeRetargetStage ?? 0;
          if (stage === 0 || (stage === 1 && tick.timeSeconds >= shapeRetargetTime + 0.12)) {
            const shape = stage === 0 ? [0, 0, 0, Math.PI / 2] : [0, Math.PI / 2, 0, 0];
            if (!this.retargetSourceShape(Float64Array.from(shape))) throw Error("Shape retarget rejected");
            window.patchbayTest.shapeRetargetStage = stage + 1;
          }
        }
        const runtime = this.runtime;
        let gesture;
        let physics;
        let excursionProbe = false;
        if (captureExcursion) {
          this.runtime = { ...runtime };
          if (runtime.patchbayTutorialRotatingTransitionExcursion) {
            this.runtime.patchbayTutorialRotatingTransitionExcursion = (...args) => {
              excursionProbe = true;
              return runtime.patchbayTutorialRotatingTransitionExcursion(...args);
            };
          }
          for (const method of [
            "patchbayTutorialPhysicsStepJson",
            "patchbayTutorialRotatingPhysicsStepJson",
            "patchbayTutorialBlendedPhysicsStepJson",
          ]) {
            this.runtime[method] = (...args) => {
              if (method === "patchbayTutorialRotatingPhysicsStepJson" && balance &&
                  tick.timeSeconds > balance.time && tick.timeSeconds <= balance.time + 30 * tick.dtSeconds + 1e-9) {
                args[3] = Float64Array.from(args[3]);
                args[3][balance.source] *= 0.875;
              }
              gesture = { method, inputs: args.map(arg => ArrayBuffer.isView(arg) ? Array.from(arg) : arg) };
              const result = runtime[method](...args);
              physics = JSON.parse(result);
              return result;
            };
          }
        }
        let frame;
        try {
          frame = await infer.call(this, tick);
        } finally {
          this.runtime = runtime;
        }
        const plan = window.patchbayTest.anchorPlans?.at(-1);
        if (checkNavigation && plan?.destination && !this.waypointPending) {
          const position = [frame.juliaSeed.real, frame.juliaSeed.imag];
          if (!plan.arrival) {
            plan.arrival = { time: tick.timeSeconds, position };
          } else if (Math.hypot(...position.map((value, i) => value - plan.arrival.position[i])) > 1e-6) {
            plan.resumed = true;
          }
        }
        const trace = captureExcursion ? (window.patchbayTest.excursionTrace ??= []) : undefined;
        if (trace && gesture && trace.at(-1)?.time !== tick.timeSeconds) {
          trace.push({
            time: tick.timeSeconds, throttle: physics?.throttle ?? 0,
            limited: physics?.command.limited ?? false,
            geometryBlocked: !physics, geometryClipped: physics?.geometry_limited ?? false,
            excursion: window.patchbayTest.currentExcursion,
          });
        }
        const excursion = trace?.at(-1);
        if (captureExcursion && excursion?.time === tick.timeSeconds) {
          excursion.seed = [frame.juliaSeed.real, frame.juliaSeed.imag];
          if (frame.sourceShapeRetargeted) excursion.sourceShapeRetargeted = frame.sourceShapeRetargeted;
          if (frame.gainBalanceAction !== undefined) excursion.playerGainBalanceAction = frame.gainBalanceAction;
          excursion.gesture = gesture;
          excursion.excursionProbe = excursionProbe;
          if (window.patchbayTest.articulationInference !== undefined) {
            excursion.articulationInference = window.patchbayTest.articulationInference;
            delete window.patchbayTest.articulationInference;
          }
          excursion.excursion = Math.min(excursion.excursion, this.transitionExcursion ?? Infinity);
          const settings = window.patchbayTest.forecastSettings;
          if (settings?.time === tick.timeSeconds && this.bank.patchbayRotatingForecastJson) {
            if (keplerRetargetTime > 0) excursion.eccentricities = settings.eccentricities;
            if (phaseRetargetTime > 0) excursion.phaseOffsets = settings.offsets;
            if ((shapeRetargetTime > 0 || selectShapeByHeadroom) && settings.shape) {
              excursion.sourceShape = Array.from(settings.shape);
            }
            const appliedGains = gesture?.method === "patchbayTutorialRotatingPhysicsStepJson"
              ? Float64Array.from(gesture.inputs[3]) : this.gains;
            const forecast = (shape, ticks = 30, gains = appliedGains) => JSON.parse(this.bank.patchbayRotatingForecastJson(
              Float64Array.from(settings.offsets), Float64Array.from(settings.eccentricities),
              shape, gains, tick.dtSeconds, ticks,
            ));
            excursion.forecast = forecast(settings.shape);
            if (captureArticulation) {
              const renderCommand = (offsets, eccentricities) => JSON.parse(this.bank.patchbayRotatingForecastJson(
                Float64Array.from(offsets), Float64Array.from(eccentricities),
                settings.shape, this.gains, tick.dtSeconds, 1,
              ))[0];
              excursion.articulationCommands = {
                baseline: renderCommand([0, 0], [0, 0]),
                phaseLead: renderCommand([Math.PI / 2, 0], [0, 0]),
                phaseLag: renderCommand([-Math.PI / 2, 0], [0, 0]),
                keplerFirst: renderCommand([0, 0], [0.6, 0]),
                keplerSecond: renderCommand([0, 0], [0, 0.6]),
              };
              excursion.audioFeatures = Array.from(tick.features);
              if (previewFrame && gesture?.method === "patchbayTutorialRotatingPhysicsStepJson" &&
                  window.patchbayTest.excursionTrace.length % 24 === 1) {
                const recent = window.patchbayTest.excursionTrace.slice(-30);
                const names = keplerOnlyPreview ? ["baseline", "keplerFirst", "keplerSecond"]
                  : Object.keys(excursion.articulationCommands);
                if (recent.length === 30 && recent.every(row =>
                  names.every(name => row.articulationCommands?.[name]))) {
                  const scores = names.map(name => {
                    let position = this.position;
                    let velocity = this.velocity;
                    let prior = previewFrame(position);
                    let weighted = 0;
                    let limited = 0;
                    let rise = 0;
                    for (const [index, row] of recent.entries()) {
                      const [scale, turn] = row.articulationCommands[name];
                      const step = JSON.parse(runtime.patchbayTutorialRotatingPhysicsStepJson(
                        Float64Array.from(position), Float64Array.from(velocity),
                        Float64Array.of(scale * excursion.excursion, turn * excursion.excursion, 0, 0),
                        Float64Array.of(1, 0), 0.15, tick.dtSeconds,
                      ));
                      if (!step || step.geometry_limited || step.throttle >= 1) limited++;
                      if (step) {
                        position = step.end;
                        velocity = step.velocity;
                      }
                      if (index > 0) rise = Math.max(rise,
                        row.audioFeatures.at(-2) - recent[index - 1].audioFeatures.at(-2));
                      if (index % 3 !== 2) continue;
                      const pixels = previewFrame(position);
                      let difference = 0;
                      for (let channel = 0; channel < pixels.length; channel++) {
                        if (channel % 4 !== 3) difference += Math.abs(pixels[channel] - prior[channel]);
                      }
                      weighted += rise * difference / (pixels.length * 0.75);
                      prior = pixels;
                      rise = 0;
                    }
                    return weighted / 10 - 0.005 * limited;
                  });
                  previewHistory.push(scores);
                  if (previewHistory.length % 3 === 1) {
                    const totals = names.map((_, index) =>
                      previewHistory.slice(-3).reduce((sum, row) => sum + row[index], 0));
                    const winner = totals.indexOf(Math.max(...totals));
                    const recentScores = previewHistory.slice(-3);
                    const supported = recentScores.length === 3 && recentScores.every(
                      row => row[winner] > row[0],
                    );
                    const name = names[requireTimingAgreement && !supported ? 0 : winner];
                    const offset = name === "phaseLead" ? Math.PI / 2 : name === "phaseLag" ? -Math.PI / 2 : 0;
                    if (!this.retargetPhaseOffsets([offset, 0]) ||
                        !this.retargetEccentricities(name === "keplerFirst" ? 0.6 : 0, name === "keplerSecond" ? 0.6 : 0)) {
                      throw new Error("Live timing preview retarget rejected");
                    }
                    excursion.articulationDecision = name;
                  }
                }
              }
              if (selectArticulation && gesture?.method === "patchbayTutorialRotatingPhysicsStepJson" &&
                  window.patchbayTest.excursionTrace.length % 24 === 1) {
                const history = window.patchbayTest.excursionTrace.slice(-16);
                if (history.every(row => row.articulationCommands?.baseline)) {
                  let best;
                  for (const name of Object.keys(excursion.articulationCommands)) {
                    const rates = history.map(row => row.articulationCommands[name]);
                    if (!rates.every(Boolean)) continue;
                    const forecast = Array.from({ length: 30 }, (_, index) => rates[index % rates.length]);
                    const [done, limited] = JSON.parse(runtime.patchbayTutorialGestureHeadroomJson(
                      this.position, this.velocity, Float64Array.from(forecast.flat()), excursion.excursion, tick.dtSeconds,
                    ));
                    const cost = 30 - done + limited;
                    const onsetScore = rates.reduce((sum, pair, index) => {
                      const rise = index === 0 ? 0 : Math.max(0,
                        history[index].audioFeatures.at(-2) - history[index - 1].audioFeatures.at(-2));
                      return sum + rise * Math.hypot(...pair);
                    }, 0);
                    if (!best || cost < best.cost || (cost === best.cost && onsetScore > best.onsetScore)) {
                      best = { name, cost, onsetScore };
                    }
                  }
                  if (best) {
                    const offset = best.name === "phaseLead" ? Math.PI / 2 : best.name === "phaseLag" ? -Math.PI / 2 : 0;
                    this.retargetPhaseOffsets([offset, 0]);
                    this.retargetEccentricities(best.name === "keplerFirst" ? 0.6 : 0, best.name === "keplerSecond" ? 0.6 : 0);
                    excursion.articulationDecision = best.name;
                  }
                }
              }
            }
            if (captureShapeForecasts) {
              const ticks = window.patchbayTest.excursionTrace.length % 16 === 1 ? 30 : 1;
              const shapes = {
                circular: Float64Array.of(1, 0, 1, 0),
                ellipseScaleFirst: Float64Array.of(0.5, 0, 0.5, Math.PI / 2),
                ellipseTurnFirst: Float64Array.of(0.5, Math.PI / 2, 0.5, 0),
                scaleFirst: Float64Array.of(0, 0, 0, Math.PI / 2),
                turnFirst: Float64Array.of(0, Math.PI / 2, 0, 0),
              };
              const byShape = Object.entries(shapes).map(([name, shape]) => [name, forecast(shape, ticks)]);
              excursion.shapeCommands = Object.fromEntries(byShape.map(([name, rates]) => [name, rates[0]]));
              const soloForecasts = Object.entries(shapes).map(([name, shape]) => [
                name,
                [forecast(shape, ticks, Float64Array.of(appliedGains[0], 0)),
                  forecast(shape, ticks, Float64Array.of(0, appliedGains[1]))],
              ]);
              excursion.shapeSoloCommands = Object.fromEntries(soloForecasts.map(
                ([name, [first, second]]) => [name, [first[0], second[0]]],
              ));
              excursion.activeShapeSoloCommands = [
                forecast(settings.shape, 1, Float64Array.of(appliedGains[0], 0))[0],
                forecast(settings.shape, 1, Float64Array.of(0, appliedGains[1]))[0],
              ];
              if (ticks === 30) {
                excursion.shapeForecasts = Object.fromEntries(byShape);
                excursion.shapeSoloForecasts = Object.fromEntries(soloForecasts);
                if (selectShapeByHeadroom && gesture?.method === "patchbayTutorialRotatingPhysicsStepJson") {
                  if (captureShapeTransitions) {
                    const currentShape = settings.shape ?? shapes.circular;
                    const forecasts = [["current", currentShape], ...Object.entries(shapes)].map(
                      ([name, target]) => [name, JSON.parse(this.bank.patchbayShapeTransitionForecastJson(
                        Float64Array.from(settings.offsets), Float64Array.from(settings.eccentricities),
                        currentShape, target, this.gains, tick.dtSeconds, ticks,
                      ))],
                    );
                    const [choice, counts] = JSON.parse(runtime.patchbayShapeHeadroomChoiceJson(
                      this.position, this.velocity, Float64Array.from(forecasts.flatMap(([, rates]) => rates.flat())),
                      ticks, excursion.excursion, tick.dtSeconds,
                    ));
                    excursion.shapeTransitionPreview = {
                      choice: forecasts[choice][0],
                      limits: Object.fromEntries(forecasts.map(([name], index) => [name, counts[index]])),
                    };
                  }
                  const rates = [excursion.forecast, ...byShape.map(([, forecast]) => forecast)];
                  const screenStarted = performance.now();
                  const [index, counts] = JSON.parse(runtime.patchbayShapeHeadroomChoiceJson(
                    this.position, this.velocity, Float64Array.from(rates.flat(2)),
                    ticks, excursion.excursion, tick.dtSeconds,
                  ));
                  const screened = performance.now();
                  const current = counts[0];
                  const limits = counts[index];
                  const best = { name: index === 0 ? null : byShape[index - 1][0], limits };
                  const currentTick = window.patchbayTest.excursionTrace.length;
                  const withinDwell = Boolean(best.name) && currentTick < nextShapeDecisionTick;
                  const dwellBlocked = withinDwell && current - best.limits < shapeDwellOverride;
                  if (shapeRanker && best.name && !dwellBlocked &&
                      (shapeRankerStop === null || tick.timeSeconds < shapeRankerStop)) {
                    const tied = byShape.filter((_, candidateIndex) => counts[candidateIndex + 1] === limits);
                    if (tied.length > 1) {
                      const features = tied.flatMap(([name, forecast]) => {
                        const [first, second] = excursion.shapeSoloForecasts[name];
                        return Array.from(runtime.patchbayShapeTrajectoryFeatures(
                          this.position, this.velocity,
                          Float64Array.from(forecast.flatMap((pair, tick) => [...first[tick], ...second[tick], ...pair])),
                          excursion.excursion, tick.dtSeconds,
                        ));
                      });
                      const featured = performance.now();
                      const scores = await shapeRanker(Float32Array.from(features));
                      const finished = performance.now();
                      const selected = scores.indexOf(Math.max(...scores));
                      if (scores[selected] - scores[0] > shapeRankerMargin) best.name = tied[selected][0];
                      excursion.shapeRankerDecision = { candidates: tied.map(([name]) => name),
                        scores: Array.from(scores), elapsedMs: finished - screenStarted,
                        screeningMs: screened - screenStarted, featuresMs: featured - screened,
                        inferenceMs: finished - featured };
                    }
                  }
                  if (adaptiveBalance && excursion.shapeRankerDecision &&
                      (!balance || tick.timeSeconds >= balance.time + 30 * tick.dtSeconds)) {
                    const [first, second] = excursion.shapeSoloForecasts[best.name];
                    const [action, scores] = JSON.parse(runtime.patchbayGainBalanceChoiceJson(
                      this.position, this.velocity,
                      Float64Array.from(first.flatMap((pair, tick) => [...pair, ...second[tick]])),
                      excursion.excursion, tick.dtSeconds,
                    ));
                    if (action > 0) balance = { time: tick.timeSeconds, source: action - 1 };
                    excursion.gainBalanceDecision = { action, scores };
                  }
                  if (best.name && !dwellBlocked) {
                    if (!this.retargetSourceShape(shapes[best.name])) {
                      throw new Error("Shape headroom retarget rejected");
                    }
                    nextShapeDecisionTick = currentTick + shapeDwellTicks;
                  }
                  excursion.shapeHeadroomDecision = {
                    current, ...best, dwellBlocked, dwellOverridden: withinDwell && !dwellBlocked,
                  };
                }
              }
            }
          }
        }
        const proposal = window.patchbayTest.vectorProposal;
        if (captureVectors && proposal?.time === tick.timeSeconds) {
          (window.patchbayTest.vectorTrace ??= []).push({
            time: tick.timeSeconds,
            vectors: proposal.vectors,
            gains: Array.from(this.gains),
            seed: [frame.juliaSeed.real, frame.juliaSeed.imag],
          });
        }
        if (tick.timeSeconds >= 30 && tick.timeSeconds < 37.8) {
          const { real, imag } = frame.juliaSeed;
          (window.patchbayTest.seedTrace ??= []).push([tick.timeSeconds, real, imag]);
        }
        return frame;
      };
    }
    if (advanceTransition) wasm.PatchbayGestureTransition.prototype.advance = function(dt) {
      const result = advanceTransition.call(this, dt);
      const mix = result[0];
      window.patchbayTest.mixes.add(mix);
      const endpoints = window.patchbayTest.routingEndpoints;
      if (endpoints.length >= 3) {
        window.patchbayTest.reprisePeakMix = Math.max(window.patchbayTest.reprisePeakMix, mix);
      }
      if ((mix === 0 || mix === 1) && endpoints.at(-1) !== mix) endpoints.push(mix);
      return result;
    };
    if (captureExcursion) {
      const observeThrottle = wasm.CycleBank.prototype.patchbayObserveThrottle;
      wasm.CycleBank.prototype.patchbayObserveThrottle = function (throttle, limited, dt, geometryBlocked, geometryClipped) {
        const trace = window.patchbayTest.excursionTrace ??= [];
        trace.push({ time: window.patchbayTest.analysisTime, throttle, limited, geometryBlocked, geometryClipped,
          excursion: window.patchbayTest.currentExcursion });
        return observeThrottle.call(this, throttle, limited, dt, geometryBlocked, geometryClipped);
      };
    }
    wasm.CycleBank.prototype.patchbayExcursion = function (base, depth, adaptive) {
      const value = excursion.call(this, base, depth, adaptive);
      window.patchbayTest.excursions.add(value);
      window.patchbayTest.currentExcursion = value;
      window.patchbayTest.envelopeDepths.add(depth);
      return value;
    };
    wasm.CycleBank.prototype.patchbaySourceSamples = function () {
      const result = sourceSamples.call(this);
      if (window.patchbayTest.updates % 50 === 0) {
        window.patchbayTest.recentSourceCounts.push([window.patchbayTest.updates, result.filter(Boolean).length]);
      }
      return result;
    };
    wasm.CycleBank.prototype.patchbaySourceVectors = function (...offsets) {
      window.patchbayTest.vectorCalls++;
      window.patchbayTest.offsets = offsets.slice(0, 2);
      window.patchbayTest.eccentricities = offsets.slice(2, 4);
      if (offsets[4]) window.patchbayTest.selectedShape = Array.from(offsets[4]);
      const result = vectors.call(this, ...offsets);
      if (captureExcursion && result.length === 4) {
        window.patchbayTest.forecastSettings = {
          time: window.patchbayTest.analysisTime,
          offsets: offsets.slice(0, 2),
          eccentricities: [offsets[2] ?? 0, offsets[3] ?? 0],
          shape: offsets[4],
        };
      }
      if (offsets.slice(2, 4).some(value => value > 0) && result.length === 4) {
        const circular = vectors.call(this, offsets[0], offsets[1], 0, 0);
        if (result.some((value, i) => Math.abs(value - circular[i]) > 1e-9)) {
          window.patchbayTest.keplerChanges++;
        }
      }
      if (offsets[4]?.[0] === 0 && offsets[4]?.[2] === 0 && result.length === 4 &&
          (Math.abs(result[0]) > 1e-9 || Math.abs(result[3]) > 1e-9) &&
          Math.abs(result[1]) < 1e-12 && Math.abs(result[2]) < 1e-12) {
        window.patchbayTest.axisShapeChecks++;
      }
      if (offsets[0] === Math.PI / 2 && result.length === 4) {
        const [source] = this.patchbaySourceSamples();
        if (source !== 0 && Math.abs(result[1] - source) < 1e-12) {
          window.patchbayTest.quarterTurnChecks++;
        }
      }
      window.patchbayTest.minimumFlattening = Math.min(
        window.patchbayTest.minimumFlattening, this.patchbayRelationshipFlattening(),
      );
      if (captureVectors && result.length === 4) {
        window.patchbayTest.vectorProposal = { time: window.patchbayTest.analysisTime, vectors: Array.from(result) };
      }
      return result;
    };
    wasm.CycleBank.prototype.patchbayContinuityProposalsJson = function (time) {
      const json = propose.call(this, time);
      window.patchbayTest.proposals += (JSON.parse(json) ?? []).filter(Boolean).length;
      return json;
    };
    wasm.CycleBank.prototype.acceptPatchbayReplacement = function (slot, id) {
      const accepted = replace.call(this, slot, id);
      if (accepted) {
        window.patchbayTest.replacements++;
        window.patchbayTest.handoff = {
          slot, gains: Array.from(this.patchbayReplacementGains()),
        };
        (window.patchbayTest.handoffHistory ??= []).push([
          window.patchbayTest.analysisTime, slot, Number(id),
        ]);
      }
      return accepted;
    };
    wasm.CycleBank.prototype.bindPatchbaySources = function (first, second) {
      const accepted = bind.call(this, first, second);
      if (accepted) {
        const ids = [Number(first), Number(second)];
        window.patchbayTest.bindings.push(ids);
        window.patchbayTest.boundModes = this.modes().filter(mode => ids.includes(Number(mode.id)))
          .map(mode => [Number(mode.id), mode.frequencyHz]);
      }
      return accepted;
    };
    const configureBands = wasm.CycleBank.prototype.configurePatchbayAttackBands;
    const configureRelationship = wasm.CycleBank.prototype.configurePatchbayRelationship;
    const retargetDepth = wasm.CycleBank.prototype.retargetPatchbayRelationshipDepth;
    if (retargetDepth) {
      wasm.CycleBank.prototype.retargetPatchbayRelationshipDepth = function (depth) {
        const accepted = retargetDepth.call(this, depth);
        if (accepted) (window.patchbayTest.depthChanges ??= []).push([
          window.patchbayTest.analysisTime, depth,
        ]);
        return accepted;
      };
    }
    if (configureRelationship) {
      wasm.CycleBank.prototype.configurePatchbayRelationship = function (m, n, depth) {
        const accepted = configureRelationship.call(this, m, n, depth);
        if (accepted) {
          (window.patchbayTest.relationshipBindings ??= []).push([m, n]);
          (window.patchbayTest.relationshipDepths ??= []).push(depth);
        }
        return accepted;
      };
    }
    if (configureBands) {
      wasm.CycleBank.prototype.configurePatchbayAttackBands = function (a, hzA, b, hzB) {
        const accepted = configureBands.call(this, a, hzA, b, hzB);
        if (accepted) {
          (window.patchbayTest.attackBindings ??= []).push([a, b]);
          (window.patchbayTest.attackTempos ??= []).push([hzA, hzB]);
        }
        return accepted;
      };
    }
    wasm.CycleBank.prototype.observe_tick = function (tick) {
      const modes = observe.call(this, tick);
      window.patchbayTest.analysisTime = tick.timeSeconds;
      if (tick.timeSeconds >= 19 && tick.timeSeconds < 27 &&
          tick.sampleIndex % (24 * 1024) === 0) {
        (window.patchbayTest.repriseModes ??= []).push([
          tick.timeSeconds, modes.filter(mode => mode.confidence >= 0.65 && !mode.missingObservations)
            .map(mode => [Number(mode.id), mode.frequencyHz, mode.confidence]),
        ]);
      }
      if (tick.bandEnvelopes?.length === 6 && tick.timeSeconds >= 30 && tick.timeSeconds < 38) {
        (window.patchbayTest.relationshipTrace ??= []).push([
          tick.timeSeconds, this.patchbayRelationshipFlattening(),
        ]);
      }
      if (window.patchbayTest.updates % 100 === 0) {
        window.patchbayTest.seen = modes.filter(mode => mode.confidence >= .8)
          .map(mode => [Number(mode.id), mode.frequencyHz]);
      }
      return modes;
    };
    JuliaRenderer.prototype.updateParameters = function (params) {
      const { real, imag } = params.juliaSeed;
      window.patchbayTest.updates++;
      if (waypoint && params.speed === 0) {
        const distance = Math.hypot(real - waypoint[0], imag - waypoint[1]);
        if (distance < 1e-7) window.patchbayTest.reachedWaypoint = true;
        if (window.patchbayTest.reachedWaypoint && nextWaypoint &&
            Math.hypot(real - nextWaypoint[0], imag - nextWaypoint[1]) < 1e-7) {
          window.patchbayTest.reachedNextWaypoint = true;
        }
        if (window.patchbayTest.reachedWaypoint && distance > 1e-6 &&
            window.patchbayTest.bindings.length > 0) window.patchbayTest.movedAfterWaypoint = true;
      }
      if (params.speed === 0) {
        if (window.patchbayTest.bindings.length === 0) {
          (window.patchbayTest.preBindingSeeds ??= new Set()).add(`${real},${imag}`);
        }
        window.patchbayTest.zooms.add(params.zoom);
        window.patchbayTest.rotations.add(params.viewRotation ?? 0);
        window.patchbayTest.hues.add(params.colorHue);
        if (expectedView) {
          const view = [params.zoom, params.viewRotation, params.colorHue];
          const target = expectedRepriseView && window.patchbayTest.routingEndpoints.length >= 4
            ? expectedRepriseView : expectedView;
          const near = Math.abs(view[0] - target[0]) < 0.003 &&
            Math.abs(view[1] - target[1]) < 0.002 && Math.abs(view[2] - target[2]) < 0.0005;
          if (near && view.every((value, i) => value === window.patchbayTest.lastView?.[i])) {
            window.patchbayTest.targetHold++;
          } else {
            window.patchbayTest.targetHold = 0;
          }
          if (target === expectedView && window.patchbayTest.targetHold >= 12) {
            window.patchbayTest.originalViewHeld = true;
          }
          window.patchbayTest.lastView = view;
        }
      }
      if (params.speed === 0) window.patchbayTest.seeds.add(`${real},${imag}`);
      return update.call(this, params);
    };
  }, { waypoint: expectedWaypoint?.split(",").map(Number), nextWaypoint, rendererUrl,
    capturePlayerUrl: (capturePath || vectorPath || excursionPath || process.env.PATCHBAY_VERIFY_LEARNED_NAVIGATION) ? playerUrl : undefined,
    checkNavigation: process.env.PATCHBAY_VERIFY_LEARNED_NAVIGATION === "1",
    captureVectors: Boolean(vectorPath),
    captureExcursion: Boolean(excursionPath),
    captureShapeForecasts,
    captureShapeTransitions,
    selectShapeByHeadroom,
    shapeRankerEnabled: Boolean(shapeRankerPath),
    balanceStart: Number.isFinite(balanceStart) ? balanceStart : null,
    adaptiveBalance,
    shapeRankerStop: Number.isFinite(shapeRankerStop) ? shapeRankerStop : null,
    shapeRankerMargin,
    shapeDwellTicks,
    shapeDwellOverride,
    captureArticulation,
    selectArticulation,
    timingSchedule,
    liveTimingPreview,
    requireTimingAgreement,
    keplerOnlyPreview,
    timingPreviewZoom,
    shapeRetargetTime,
    phaseRetargetTime,
    keplerRetargetTime,
    routingUrl: observeOnly ? routingUrl : undefined, roleUrl: exerciseSolo ? roleUrl : undefined, checkCamera: Boolean(process.env.PATCHBAY_CAMERA_TURN_MODEL) || url.searchParams.get("patchbayCameraTurnChange") === "remember", checkRebinding, checkDropouts, expectedView, expectedRepriseView });
  await page.locator('input[type=file]').setInputFiles(resolve(audioPath));
  await start.click();
  const presentationTimeout = url.searchParams.has("patchbayView") ? 8000 : 35000;
  try {
    await page.waitForFunction(
      ({ waypoint, presentation, target }) => target ? window.patchbayTest.targetHold >= 12 : presentation
        ? window.patchbayTest.zooms.size >= 12 && window.patchbayTest.rotations.size >= 12 &&
          window.patchbayTest.hues.size >= 12
        : window.patchbayTest.seeds.size >= 12 && (!waypoint || window.patchbayTest.movedAfterWaypoint),
      { waypoint: Boolean(expectedWaypoint), presentation: url.searchParams.has("patchbayView"), target: Boolean(expectedView) }, { timeout: presentationTimeout },
    );
  } catch (error) {
    if (error.name !== 'TimeoutError') throw error;
  }
  if (!observeOnly && continuityModelPath && continuityModelPath !== "-") {
    const ticks = Number(process.env.PATCHBAY_CONTINUITY_TICKS ?? 1100);
    const requireHandoff = process.env.PATCHBAY_EXPECT_HANDOFF === "1";
    await page.waitForFunction(({ ticks, requireHandoff }) =>
      window.patchbayTest.updates >= ticks || (requireHandoff && window.patchbayTest.replacements > 0),
      { ticks, requireHandoff }, { timeout: Math.max(40000, ticks * 45) },
    );
  }
  if (!observeOnly && process.env.PATCHBAY_TRANSITION_MODEL) {
    await page.waitForFunction(() => window.patchbayTest.mixes.has(1), undefined, { timeout: 35000 });
  }
  if (process.env.PATCHBAY_EXPECT_RETURN) {
    const repeat = process.env.PATCHBAY_EXPECT_REPRISE === "1";
    await page.waitForFunction(
      repeat => window.patchbayTest.routingEndpoints.join(",").startsWith(repeat ? "0,1,0,1" : "0,1,0") ||
        window.patchbayTest.updates >= (repeat ? 1260 : 1350),
      repeat, { timeout: 35000 },
    );
  }
  if (process.env.PATCHBAY_EXPECT_NO_REPRISE === "1") {
    await page.waitForFunction(() => window.patchbayTest.updates >= 1230,
      undefined, { timeout: 40000 });
  }
  if (nextWaypoint) {
    await page.waitForFunction(() => window.patchbayTest.reachedNextWaypoint, undefined, { timeout: 35000 });
  }
  const observeUntil = Number(process.env.PATCHBAY_OBSERVE_UNTIL_SECONDS ?? 0);
  if (observeOnly && !(Number.isFinite(observeUntil) && observeUntil > 0)) {
    throw new Error("Observation mode requires a positive audio end time");
  }
  if (observeUntil > 0) {
    await page.waitForFunction(
      end => window.patchbayTest.analysisTime >= end, observeUntil,
      { timeout: Math.ceil((observeUntil + 15) * 1000) },
    );
  }
  const checkRelationship = url.searchParams.has("patchbayAttackBands") || Boolean(process.env.PATCHBAY_ATTACK_BAND_MODEL);
  if (checkRelationship) {
    await page.waitForFunction(() => window.patchbayTest.relationshipTrace?.at(-1)?.[0] >= 37.9,
      undefined, { timeout: 55000 });
  }
  if (!observeOnly && url.searchParams.get("patchbayAdaptiveExcursion") === "1") {
    await page.waitForFunction(() => window.patchbayTest.excursions.size > 1, undefined, { timeout: 35000 });
  }
  if (expectedRepriseView && process.env.PATCHBAY_EXPECT_REPRISE === "1") {
    await page.waitForFunction(() => window.patchbayTest.routingEndpoints.length >= 4 &&
      window.patchbayTest.targetHold >= 12, undefined, { timeout: 5000 });
  }
  if (expectLearnedZoom) {
    assert.ok(expectedView, "Learned reprise zoom requires an original view");
    try {
      await page.waitForFunction(({ zoom, direction }) => direction * (window.patchbayTest.lastView?.[0] - zoom) > 0.02,
        { zoom: expectedView[0], direction: zoomDirection }, { timeout: 8000 });
    } catch (error) {
      const diagnostic = await page.evaluate(() => {
        const { lastView, routingEndpoints, updates, repriseEvidence, boundModes, repriseModes, handoffHistory } = window.patchbayTest;
        return { lastView, routingEndpoints, updates, repriseEvidence, boundModes, repriseModes, handoffHistory };
      });
      console.log(JSON.stringify({ ...diagnostic, errors: errors.slice(0, 8) }));
      throw error;
    }
  }
  const { relationshipProbe, ...result } = await page.evaluate(() => ({
    relationshipProbe: {
      trace: window.patchbayTest.relationshipTrace,
      attackBindings: window.patchbayTest.attackBindings ?? [],
      relationshipBindings: window.patchbayTest.relationshipBindings ?? [],
      relationshipDepths: window.patchbayTest.relationshipDepths ?? [],
      depthChanges: window.patchbayTest.depthChanges ?? [],
      attackTempos: window.patchbayTest.attackTempos ?? [],
      seedTrace: window.patchbayTest.seedTrace,
    },
    updates: window.patchbayTest.updates,
    preBindingSeeds: window.patchbayTest.preBindingSeeds?.size ?? 0,
    distinctSeeds: window.patchbayTest.seeds.size,
    modes: window.patchbayTest.seen,
    bindings: window.patchbayTest.bindings,
    rebindings: window.patchbayTest.rebindings,
    cameraPreview: window.patchbayTest.cameraPreview,
    cameraProbeCount: window.patchbayTest.cameraProbeCount,
    anchorPlans: window.patchbayTest.anchorPlans,
    dropouts: window.patchbayTest.dropouts,
    solo: window.patchbayTest.solo,
    promotion: window.patchbayTest.promotion,
    proposals: window.patchbayTest.proposals,
    replacements: window.patchbayTest.replacements,
    handoff: window.patchbayTest.handoff,
    vectorCalls: window.patchbayTest.vectorCalls,
    minimumFlattening: window.patchbayTest.minimumFlattening,
    offsets: window.patchbayTest.offsets,
    mixCount: window.patchbayTest.mixes.size,
    hasIntermediateMix: [...window.patchbayTest.mixes].some(mix => mix > 0 && mix < 1),
    routingEndpoints: window.patchbayTest.routingEndpoints,
    routingDecisions: window.patchbayTest.routingDecisions,
    reprisePeakMix: window.patchbayTest.reprisePeakMix,
    repriseEvidence: window.patchbayTest.repriseEvidence,
    repriseEvents: window.patchbayTest.repriseEvents,
    repriseMatches: window.patchbayTest.repriseMatches,
    recentSourceCounts: window.patchbayTest.recentSourceCounts.slice(-12),
    keplerChanges: window.patchbayTest.keplerChanges,
    eccentricities: window.patchbayTest.eccentricities,
    axisShapeChecks: window.patchbayTest.axisShapeChecks,
    selectedShape: window.patchbayTest.selectedShape,
    targetHold: window.patchbayTest.targetHold,
    lastView: window.patchbayTest.lastView,
    originalViewHeld: window.patchbayTest.originalViewHeld,
    presentationChanges: [window.patchbayTest.zooms.size, window.patchbayTest.rotations.size, window.patchbayTest.hues.size],
    reachedWaypoint: window.patchbayTest.reachedWaypoint,
    movedAfterWaypoint: window.patchbayTest.movedAfterWaypoint,
    quarterTurnChecks: window.patchbayTest.quarterTurnChecks,
    envelopeDepths: [...window.patchbayTest.envelopeDepths],
    excursionRange: [Math.min(...window.patchbayTest.excursions), Math.max(...window.patchbayTest.excursions)],
  }));
  if (checkRelationship) {
    const { trace, attackBindings, relationshipBindings, relationshipDepths, depthChanges, attackTempos, seedTrace } = relationshipProbe;
    const expectUnbound = process.env.PATCHBAY_EXPECT_ATTACK_UNBOUND === "1";
    const minimum = (start, end) => Math.min(...trace
      .filter(([time]) => time >= start && time < end).map(([, flattening]) => flattening));
    const windows = [minimum(30, 33), minimum(33, 35), minimum(36, 38)];
    const expectedDepth = process.env.PATCHBAY_EXPECT_RATIO_DEPTH === undefined
      ? undefined : Number(process.env.PATCHBAY_EXPECT_RATIO_DEPTH);
    const driftMatches = expectedDepth === undefined
      ? windows[1] < 0.5 : Math.abs(windows[1] - (1 - expectedDepth)) < 0.06;
    if (expectUnbound) assert.deepEqual(windows, [1, 1, 1]);
    else assert.ok(windows[0] > 0.95 && driftMatches && windows[2] > 0.95,
      `Expected lock, deformation, and recovery, got ${windows}`);
    console.log("Relationship flattening during lock, drift, and recovery", windows);
    if (process.env.PATCHBAY_ATTACK_BAND_MODEL) {
      assert.deepEqual(attackBindings, expectUnbound ? [] : [[0, 2]]);
    }
    if (process.env.PATCHBAY_RATIO_MODEL) {
      const expected = (process.env.PATCHBAY_EXPECT_RATIO ?? "4,3").split(",").map(Number);
      assert.deepEqual(relationshipBindings, expectUnbound ? [] : [expected]);
      if (expectedDepth !== undefined && url.searchParams.has("patchbayRatioDepthFloor")) {
        assert.deepEqual(relationshipDepths, [Number(url.searchParams.get("patchbayRatioDepth") ?? 0.8)]);
        assert.equal(depthChanges.length, 1);
        assert.equal(depthChanges[0][1], expectedDepth);
        assert.ok(depthChanges[0][0] >= 33 && depthChanges[0][0] < 35);
        console.log("Live relationship depth changed", depthChanges[0]);
      } else if (expectedDepth !== undefined) {
        assert.deepEqual(relationshipDepths, [expectedDepth]);
      }
      if (!expectUnbound) {
        const expectedTempos = (process.env.PATCHBAY_EXPECT_ATTACK_TEMPOS ?? "1.5,2").split(",").map(Number);
        assert.ok(attackTempos[0].every((hz, i) => Math.abs(hz - expectedTempos[i]) < 0.12));
      }
    }
    if (capturePath) {
      assert.ok(seedTrace?.length >= 360 && seedTrace.every(
        ([time, re, im], i) => [time, re, im].every(Number.isFinite) &&
          (!i || time > seedTrace[i - 1][0]),
      ));
      await writeFile(capturePath, JSON.stringify({
        attackBindings, relationshipBindings, attackTempos, seedTrace, relationshipTrace: trace,
      }));
    }
  }
  if (excursionPath) {
    const trace = await page.evaluate(() => window.patchbayTest.excursionTrace);
    assert.ok(trace?.length && trace.every(row => [row.time, row.throttle, row.excursion].every(Number.isFinite)));
  if (process.env.PATCHBAY_EXPECT_ARRIVAL_EXCURSION_PROBE === "1") {
    const arrival = await page.evaluate(() =>
      window.patchbayTest.anchorPlans.find(plan => plan.arrival)?.arrival.time);
    assert.ok(Number.isFinite(arrival), "Expected to reach a waypoint");
    const firstActiveRotation = trace.find(row =>
      row.time > arrival &&
      row.gesture?.method === "patchbayTutorialRotatingPhysicsStepJson" &&
      row.gesture.inputs[2].some(value => value !== 0));
    assert.ok(firstActiveRotation?.excursionProbe,
      "Expected an excursion probe on the first active rotating tick after navigation");
  }
  if (shapeRetargetTime > 0) {
    const shapes = trace.filter(row => row.sourceShape);
    assert.ok(shapes.some(({ sourceShape: [aspect] }) => aspect > 0 && aspect < 1));
    assert.ok(shapes.some(({ sourceShape: [, orientation] }) => orientation > 0 && orientation < Math.PI / 2));
    assert.deepEqual(shapes.at(-1)?.sourceShape, [0, Math.PI / 2, 0, 0]);
    console.log("Verified continuous retarget and final source shape during playback");
  }
  if (phaseRetargetTime > 0) {
    const offsets = trace.filter(row => row.time >= phaseRetargetTime && row.phaseOffsets);
    assert.ok(offsets.some(({ phaseOffsets: [a, b] }) =>
      a > 0 && a < Math.PI / 2 && b < 0 && b > -Math.PI / 2));
    assert.deepEqual(offsets.at(-1)?.phaseOffsets, [Math.PI / 2, -Math.PI / 2]);
    console.log("Verified phase retarget and final offsets during playback");
  }
  if (keplerRetargetTime > 0) {
    const rows = trace.filter(row => row.time >= keplerRetargetTime && row.eccentricities);
    assert.ok(rows.some(({ eccentricities: [a, b] }) => a > 0 && a < 0.6 && b > 0 && b < 0.3));
    assert.deepEqual(rows.at(-1)?.eccentricities, [0.6, 0.3]);
    console.log("Verified smooth live Kepler articulation");
  }
    await writeFile(excursionPath, JSON.stringify(trace));
    if (captureShapeForecasts) {
      const rotating = trace.filter(row =>
        row.gesture?.method === "patchbayTutorialRotatingPhysicsStepJson" &&
        row.activeShapeSoloCommands?.every(Boolean) && row.forecast?.[0]);
      for (const row of rotating) {
        const [first, second] = row.activeShapeSoloCommands;
        const [, , vectors, gains] = row.gesture.inputs;
        for (const axis of [0, 1]) {
          const combined = row.forecast[0][axis];
          const applied = vectors[axis] * gains[0] + vectors[axis + 2] * gains[1];
          assert.ok(Math.abs(first[axis] + second[axis] - combined) < 1e-12,
            "Captured solo commands do not sum to the active shape command");
          assert.ok(Math.abs(applied - combined * row.excursion) < 1e-12,
            "Captured shape command does not match the applied rotating command");
        }
      }
    }
    if (selectShapeByHeadroom) {
      assert.ok(trace.some(row => row.shapeHeadroomDecision), "No live shape preview decisions captured");
    }
  }
  if (vectorPath) {
    const trace = await page.evaluate(() => window.patchbayTest.vectorTrace);
    assert.ok(trace?.length && trace.every(({ time, vectors, gains }) => [time, ...vectors, ...gains].every(Number.isFinite)));
    await writeFile(vectorPath, JSON.stringify(trace));
  }
  console.log(JSON.stringify({ ...result, errors: errors.slice(0, 8) }));
  if (checkRebinding) {
    assert.ok(result.rebindings.length > 0, "Expected a new binding after sustained loss");
    for (const event of result.rebindings) {
      assert.deepEqual(event.before, [null, null]);
      assert.equal(typeof event.after[0], "number");
    }
  }
  if (checkDropouts) {
    assert.ok(result.dropouts.fading > 0, "Expected fading motion without observed phase");
    assert.ok(result.dropouts.muted > 0, "Expected missing motion to become muted");
    assert.ok(result.dropouts.returning > 0, "Expected a returning role to enter at zero gain");
  }
  if (exerciseSolo) {
    assert.ok(result.solo && result.promotion, "Expected solo binding and later promotion");
    assert.notEqual(result.solo.id, result.promotion.id);
    assert.deepEqual(result.solo.gains, [1, 0]);
    assert.deepEqual(result.promotion.gains, [1, 0]);
    assert.equal(typeof result.promotion.before[0], "number");
    assert.equal(result.promotion.after[0], result.promotion.before[0]);
    assert.equal(result.promotion.before[1], null);
    assert.equal(typeof result.promotion.after[1], "number");
  }
  const cameraExpectation = process.env.PATCHBAY_EXPECT_CAMERA_TURN;
  if (cameraExpectation) {
    assert.ok(result.cameraPreview?.score > 0, "Expected a scored camera preview");
    assert.ok(result.repriseEvents?.length, "Expected an accepted reprise");
    if (url.searchParams.get("patchbayCameraTurnChange") === "remember") {
      assert.ok(result.cameraProbeCount > 2, "Expected remembered framing to compare candidate views");
    }
    assert.ok(expectedView && result.lastView && result.originalViewHeld, "Expected the remembered camera angle");
    const difference = result.lastView[1] - expectedView[1] - result.cameraPreview.originalOffset;
    if (cameraExpectation === "hold") {
      assert.ok(Math.abs(difference) < 0.0001, "Expected the camera to keep the remembered angle");
    } else {
      const direction = cameraExpectation === "negative" ? -1 : 1;
      // The presentation tracker can settle up to 0.0016 radians from its original target.
      assert.ok(direction * difference > 0.0005,
        "Expected the camera to turn in the requested direction");
    }
  }
  if (process.env.PATCHBAY_VERIFY_COMBINED === "1") {
    const closeTo = (actual, key, tolerance) => {
      const expected = url.searchParams.get(key).split(",").map(Number);
      assert.equal(actual?.length, expected.length, key);
      assert.ok(actual.every((value, index) => Math.abs(value - expected[index]) < tolerance), key);
    };
    closeTo(result.offsets, "expectedPhaseOffsets", 0.035);
    closeTo(result.eccentricities, "expectedKepler", 0.025);
    closeTo(result.selectedShape, "expectedShape", 0.035);
    closeTo(result.envelopeDepths, "expectedEnvelopeDepth", 0.035);
    if (process.env.PATCHBAY_VERIFY_LEARNED_NAVIGATION === "1") {
      const completed = result.anchorPlans?.filter(plan => {
        if (!plan.destination || !plan.arrival) return false;
        const distance = Math.hypot(...plan.arrival.position.map((value, i) => value - plan.destination[i]));
        return distance < 0.00003 && plan.resumed;
      });
      assert.ok(completed?.length, "Expected the Player to reach a learned waypoint and resume the gesture");
    } else {
      assert.ok(result.reachedWaypoint && result.movedAfterWaypoint, "Expected navigation and a resumed gesture");
    }
    assert.deepEqual(result.routingEndpoints.slice(0, 4), [0, 1, 0, 1]);
    assert.ok(result.hasIntermediateMix && result.keplerChanges > 0);
    assert.ok(zoomDirection * (result.lastView[0] - expectedView[0]) > 0.02,
      "Expected zoom to follow the relative level of the return");
    const hueDifference = ((result.lastView[2] - expectedView[2] + 1.5) % 1) - 0.5;
    if (process.env.PATCHBAY_EXPECT_REPRISE_HUE === "positive") {
      assert.ok(hueDifference > 0.005, "Expected a rendered hue change for the brighter return");
    } else {
      assert.ok(Math.abs(hueDifference) < 0.002, "Expected the remembered hue");
    }
  }
  if (observeOnly) {
    assert.ok(result.updates > 0, "Expected Player frames during the observation");
    assert.equal(errors.length, 0, errors.slice(0, 8).join("\n"));
    await page.getByRole("button", { name: /Stop Visualization/ }).evaluate(button => button.click());
    break replay;
  }
  if (process.env.PATCHBAY_TRANSITION_MODEL) {
    assert.ok(result.routingEndpoints.includes(0) && result.routingEndpoints.includes(1) && result.hasIntermediateMix);
    if (process.env.PATCHBAY_EXPECT_REPRISE === "1") {
      assert.deepEqual(result.routingEndpoints.slice(0, 4), [0, 1, 0, 1]);
    } else if (process.env.PATCHBAY_EXPECT_RETURN) {
      assert.deepEqual(result.routingEndpoints.slice(0, 3), [0, 1, 0]);
    }
  }
  if (process.env.PATCHBAY_EXPECT_NO_REPRISE === "1") {
    assert.deepEqual(result.routingEndpoints, [0, 1, 0]);
    assert.equal(result.reprisePeakMix, 0);
  }
  if (process.env.PATCHBAY_SHAPE_MODEL) {
    const target = url.searchParams.get("expectedShape").split(",").map(Number);
    assert.equal(result.selectedShape?.length, 4);
    assert.ok(result.selectedShape.every((value, i) => Math.abs(value - target[i]) < 0.035));
  }
  if (url.searchParams.get("patchbayShape") === "0,0,0,1.5707963267948966") assert.ok(result.axisShapeChecks > 0);
  if (url.searchParams.has("patchbayKepler") || process.env.PATCHBAY_KEPLER_MODEL)
    assert.ok(result.keplerChanges > 0);
  if (process.env.PATCHBAY_KEPLER_MODEL) {
    const target = url.searchParams.get("expectedKepler").split(",").map(Number);
    assert.ok(result.eccentricities.every((value, index) => Math.abs(value - target[index]) < 0.025));
    assert.equal(result.eccentricities[1], 0);
  }
  const presentation = url.searchParams.has("patchbayView") || Boolean(expectedView);
  if (presentation) {
    if (!expectedWaypoint) {
      assert.equal(result.distinctSeeds, 1, "Presentation should preserve the unbound anchor");
    } else {
      assert.equal(result.bindings.length, 1);
    }
    if (expectLearnedZoom) {
      assert.ok(result.originalViewHeld);
      assert.ok(zoomDirection * (result.lastView[0] - expectedView[0]) > 0.02);
      assert.ok(Math.abs(result.lastView[1] - expectedView[1]) < 0.002);
      assert.ok(Math.abs(result.lastView[2] - expectedView[2]) < 0.0005);
    } else if (expectedView) {
      assert.ok(result.targetHold >= 12);
      if (learnedRepriseView) assert.ok(result.originalViewHeld);
    }
    else assert.ok(result.presentationChanges.every(count => count >= 12));
  } else {
    assert.equal(result.bindings.length, 1);
  }
  if (Boolean(expectedWaypoint)) {
    assert.ok(result.reachedWaypoint && result.movedAfterWaypoint);
  }
  if (process.env.PATCHBAY_EXPECT_NO_WAYPOINT === "1") {
    assert.ok(anchorModelPath, "Expected to exercise the learned anchor planner");
    assert.equal(result.preBindingSeeds, 1, "The planner should stay at the anchor before gesture binding");
  }
  if (phaseModelPath && phaseModelPath !== "-") {
    const target = url.searchParams.get("expectedPhaseOffsets").split(",").map(Number);
    assert.equal(result.offsets?.length, 2);
    assert.ok(result.offsets.every((value, i) => Math.abs(value - target[i]) < 0.05));
  }
  if (url.searchParams.get("patchbayPhaseOffsets")?.startsWith(String(Math.PI / 2))) {
    assert.ok(result.quarterTurnChecks > 0, "Expected live source samples shifted by a quarter turn");
  }
  if (envelopeModelPath && envelopeModelPath !== "-") assert.deepEqual(result.envelopeDepths, [Number(url.searchParams.get("expectedEnvelopeDepth"))]);
  if (url.searchParams.get("patchbayAdaptiveExcursion") === "1") {
    const ceiling = Number(url.searchParams.get("patchbayExcursion") ?? 0.25);
    assert.ok(result.excursionRange[0] < ceiling && result.excursionRange[1] <= ceiling);
  }
  if (Number(url.searchParams.get("patchbayEnvelopeDepth")) > 0) {
    assert.ok(result.excursionRange[0] < result.excursionRange[1] && result.excursionRange[1] <= 0.25);
  }
  if (url.searchParams.has("patchbayRelationship") && process.env.PATCHBAY_EXPECT_ATTACK_UNBOUND !== "1") {
    assert.ok(result.minimumFlattening < 0.95);
  }
  if (expectedRouting && expectedRouting !== "-") assert.equal(result.vectorCalls > 0, expectedRouting === "rotating");
  if (!presentation) assert.ok(result.distinctSeeds >= 12, 'Expected live audio-driven Julia motion');
  if (expectedRepriseView) {
    const target = process.env.PATCHBAY_EXPECT_REPRISE === "1" ? expectedRepriseView : expectedView;
    assert.ok(result.originalViewHeld);
    assert.ok(result.lastView.every((value, axis) => Math.abs(value - target[axis]) < [0.003, 0.002, 0.0005][axis]));
  }
  if (process.env.PATCHBAY_EXPECT_HANDOFF === "1") {
    assert.ok(result.replacements > 0);
    assert.equal(result.handoff.gains[result.handoff.slot], 0);
  }
  assert.equal(errors.length, 0);
  if (process.env.PATCHBAY_EXPECT_HANDOFF !== "1") {
    await page.getByRole("button", { name: /Stop Visualization/ })
      .evaluate(button => button.click());
    const stopped = await page.evaluate(() => window.patchbayTest.updates);
    await start.click();
    await page.waitForFunction(previous => window.patchbayTest.updates >= previous + 40, stopped);

    if ((expectedRepriseView || learnedRepriseView) && process.env.PATCHBAY_EXPECT_REPRISE === "1") {
      await page.waitForFunction(({ view, stopped }) => {
        const { lastView, updates } = window.patchbayTest;
        return updates > stopped && lastView?.every(
          (value, axis) => Math.abs(value - view[axis]) < [0.003, 0.002, 0.0005][axis],
        );
      }, { view: expectedView, stopped }, { timeout: 5000 });
      console.log("The restarted lesson restored the original Julia view.");
    }
    assert.equal(errors.length, 0, errors.slice(0, 8).join("\n"));
    console.log("Audio playback restarted without inference errors.");
  }
} finally {
  await browser.close();
}

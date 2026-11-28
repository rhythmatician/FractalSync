/**
 * Main visualizer component that orchestrates audio capture, inference, and rendering.
 * Includes performance monitoring, error recovery, and fallback visualization.
 */

import { useEffect, useRef, useState } from 'react';
import { JuliaRenderer, VisualParameters } from '../lib/juliaRenderer';
import { ModelInference, PerformanceMetrics, ModelMetadata } from '../lib/modelInference';
import { AudioCapture } from './AudioCapture';
import { FullscreenToggle } from './FullscreenToggle';
import type { AnalysisTick } from '../lib/analysisTimebase';
import { PatchbayPlayer, type AnchorPlanner, type AttackBandLesson } from '../lib/patchbayPlayer';
import { selectPatchbayRelationshipDepth } from '../lib/patchbayRelationshipDepthModel';
import { selectPatchbayRouting } from '../lib/patchbayRoutingModel';
import { selectPatchbayEnvelopeDepth } from '../lib/patchbayEnvelopeModel';
import { selectPatchbayPhaseOffsets } from '../lib/patchbayPhaseModel';
import { selectPatchbayAnchor } from '../lib/patchbayAnchorModel';
import { PatchbayPresentation } from '../lib/patchbayPresentation';
import { selectPatchbayShape } from '../lib/patchbayShapeModel';
import { selectPatchbayEccentricities } from '../lib/patchbayKeplerModel';

export function Visualizer() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<JuliaRenderer | null>(null);
  const modelRef = useRef<ModelInference | null>(null);
  const patchbayRef = useRef<PatchbayPlayer | null>(null);
  const patchbayPresentationRef = useRef<PatchbayPresentation | null>(null);
  const [isModelLoaded, setIsModelLoaded] = useState(false);
  const [isVisualizing, setIsVisualizing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<PerformanceMetrics | null>(null);
  const [modelMetadata, setModelMetadata] = useState<ModelMetadata | null>(null);
  const [showMetrics, setShowMetrics] = useState(false);
  const [showModelInfo, setShowModelInfo] = useState(true);
  const [inferenceFailures, setInferenceFailures] = useState(0);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioReactiveEnabled, setAudioReactiveEnabled] = useState(false);
  const [gradMode, setGradMode] = useState<'off' | 'cheap' | 'full'>('full');
  const metricsUpdateRef = useRef<number | null>(null);

  // Default fallback parameters (safe Julia set from training)
  const DEFAULT_PARAMS: VisualParameters = {
    juliaSeed: { real: -0.7269, imag: 0.1889 },
    colorHue: 0.5,
    colorSat: 0.8,
    colorBright: 0.9,
    zoom: 1.0,
    speed: 0.5
  };

  useEffect(() => {
    // Initialize renderer
    if (canvasRef.current && !rendererRef.current) {
      (async () => {
        const canvas = canvasRef.current as HTMLCanvasElement;
        const renderer = new JuliaRenderer(canvas);
        rendererRef.current = renderer;
        try {
          await renderer.init();

          // Initialize renderer tunables to match UI control defaults for consistency
          renderer.setHeightScale(8.0); // UI default: Height -> max
          renderer.setFdEps(0.6);       // UI default: FD ε (px)
          renderer.setFdIter(160);      // UI default: FD Iter
          renderer.setPreferGradientNormals(true); // UI default: prefer gradient normals (ON)
          renderer.setGradientMode('full'); // UI default: Grad Mode = Full (accurate)

          renderer.start();

          // Handle window resize
          const handleResize = () => {
            renderer.resize();
          };
          window.addEventListener('resize', handleResize);

          return () => {
            window.removeEventListener('resize', handleResize);
            renderer.dispose();
          };
        } catch (err) {
          setError(err instanceof Error ? err.message : 'Failed to initialize renderer');
        }
      })();
    }
  }, []);

  useEffect(() => {
    let disposed = false;
    // Load model (single, explicit attempt; no fallbacks)
    const loadModel = async () => {
      try {
        const query = new URLSearchParams(window.location.search);
        const patchbayModel = query.get("patchbayModel");
        if (patchbayModel) {
          const ids = query.get("patchbaySources")?.match(/^([0-9]+),([0-9]+)$/);
          const roleModel = query.get("patchbayRoleModel");
          if (!roleModel && (!ids || BigInt(ids[1]) === BigInt(ids[2]))) {
            throw new Error("Specify a patch-bay role model or two distinct source IDs");
          }
          const selection: string | [bigint, bigint] = roleModel ?? [BigInt(ids![1]), BigInt(ids![2])];
          const routingModel = query.get("patchbayRoutingModel");
          const probes = query.get("patchbayEffectProbes")?.split(",").map(part => part.trim() ? Number(part) : NaN);
          const rotating = routingModel
            ? await selectPatchbayRouting(routingModel, probes ?? [])
            : query.get("patchbayRouting") === "rotating";
          const parameters = query.get("patchbayRelationship")?.split(",").map(Number);
          let relationship: [number, number, number] | undefined;
          if (parameters) {
            const [m, n, depth] = parameters;
            if (!rotating || parameters.length !== 3 ||
                ![m, n].every(value => Number.isInteger(value) && value > 0 && value <= 0xffffffff) ||
                !(depth >= 0 && depth <= 1)) {
              throw new Error("A patch-bay relationship needs rotating routing, two positive coefficients, and depth in [0, 1]");
            }
            relationship = [m, n, depth];
          }
          const attackParameters = query.get("patchbayAttackBands")?.split(",").map(Number);
          const attackModel = query.get("patchbayAttackBandModel");
          const ratioModel = query.get("patchbayRatioModel");
          const ratioDepthModel = query.get("patchbayRatioDepthModel");
          if (ratioDepthModel && !ratioModel) {
            throw new Error("The relationship depth model requires a relationship ranker");
          }
          const attackTempos = query.get("patchbayAttackTempos")?.split(",").map(Number);
          let attackLesson: AttackBandLesson | undefined;
          if (ratioModel) {
            const depth = Number(query.get("patchbayRatioDepth") ?? 0.8);
            if (!attackModel || !rotating || relationship || attackParameters || attackTempos ||
                !(depth >= 0 && depth <= 1)) {
              throw new Error("Relationship discovery requires the band model, rotating routing, and a valid depth");
            }
            const probes = query.get("patchbayRatioDepthProbes")?.split(",")
              .map(part => part.trim() ? Number(part) : NaN) ?? [];
            const floorParameter = query.get("patchbayRatioDepthFloor");
            const floor = floorParameter === null || !floorParameter.trim()
              ? NaN : Number(floorParameter);
            if (floorParameter !== null &&
                (!ratioDepthModel || probes.length > 0 || !(floor >= 0 && floor <= 1))) {
              throw new Error("Live depth requires a depth model and a flattening floor in [0, 1]");
            }
            const selected = ratioDepthModel && floorParameter === null
              ? await selectPatchbayRelationshipDepth(ratioDepthModel, probes)
              : undefined;
            attackLesson = { modelUrl: attackModel, rankerUrl: ratioModel, depth: selected ?? depth,
              liveDepth: ratioDepthModel && floorParameter !== null ? { modelUrl: ratioDepthModel, floor } : undefined };
          } else if (attackModel) {
            if (!relationship || attackParameters || attackTempos?.length !== 2 ||
                !attackTempos.every(hz => Number.isFinite(hz) && hz > 0)) {
              throw new Error("Learned attack-band articulation requires a relationship and two candidate tempos");
            }
            attackLesson = { modelUrl: attackModel, tempos: [attackTempos[0], attackTempos[1]] };
          }
          let attackBands: [number, number, number, number] | undefined;
          if (attackParameters) {
            const [a, hzA, b, hzB] = attackParameters;
            if (!relationship || attackParameters.length !== 4 || a === b ||
                ![a, b].every(band => Number.isInteger(band) && band >= 0 && band < 6) ||
                ![hzA, hzB].every(hz => Number.isFinite(hz) && hz > 0)) {
              throw new Error("Attack-band articulation requires a relationship and two distinct band and tempo pairs");
            }
            attackBands = [a, hzA, b, hzB];
          }
          const envelopeModel = query.get("patchbayEnvelopeModel");
          const envelopeProbes = query.get("patchbayEnvelopeProbes")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          const envelopeDepth = envelopeModel
            ? await selectPatchbayEnvelopeDepth(envelopeModel, envelopeProbes ?? [])
            : Number(query.get("patchbayEnvelopeDepth") ?? 0);
          if (!(envelopeDepth >= 0 && envelopeDepth <= 1)) throw new Error("Envelope depth must be in [0, 1]");
          const phaseModel = query.get("patchbayPhaseModel");
          const phaseProbes = query.get("patchbayPhaseProbes")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          const offsets = phaseModel ? await selectPatchbayPhaseOffsets(phaseModel, phaseProbes ?? [])
            : query.get("patchbayPhaseOffsets")?.split(",")
              .map(part => part.trim() ? Number(part) : NaN) ?? [0, 0];
          if (offsets.length !== 2 || !offsets.every(value => Number.isFinite(value) && Math.abs(value) <= Math.PI)) {
            throw new Error("Phase offsets must be two angles in radians within [-π, π]");
          }
          const coordinates = query.get("patchbayWaypoint")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          if (coordinates && (coordinates.length !== 2 || !coordinates.every(Number.isFinite) ||
              Math.hypot(...coordinates) >= 2)) {
            throw new Error("The patch-bay waypoint must be two coordinates within the Map Surface");
          }
          const start = query.get("patchbayInitialAnchor")?.split(",").map(part => part.trim() ? Number(part) : NaN);
          if (start && (start.length !== 2 || !start.every(Number.isFinite) || Math.hypot(...start) >= 2)) {
            throw new Error("The initial patch-bay anchor must be two coordinates within the Map Surface");
          }
          const anchorModel = query.get("patchbayAnchorModel");
          const anchorOptions = query.get("patchbayAnchorCandidates");
          const anchorSpacingParam = query.get("patchbayAnchorSpacing");
          const anchorSpacing = anchorSpacingParam === null ? undefined : Number(anchorSpacingParam);
          const anchorRequest = query.get("patchbayAnchorEffect");
          const anchorEffect = anchorRequest === "routing" && routingModel
            ? (rotating ? "rotating" : "both")
            : anchorRequest;
          const waypoint: [number, number] | undefined = !anchorModel && coordinates ? [coordinates[0], coordinates[1]] : undefined;
          let anchorPlanner: AnchorPlanner | undefined;
          if (anchorModel) {
            if (anchorSpacing !== undefined && (anchorOptions || !Number.isFinite(anchorSpacing) || anchorSpacing <= 0)) {
              throw new Error("Anchor spacing must be positive and applies to generated candidates");
            }
            const liveAnchorRouting = anchorRequest === "live-routing" && query.has("patchbayTransitionModel");
            if (!liveAnchorRouting && anchorEffect !== "scale" && anchorEffect !== "turn" &&
                anchorEffect !== "both" && anchorEffect !== "rotating") {
              throw new Error("The anchor model requires an effect request");
            }
            const effect = anchorEffect === "scale" || anchorEffect === "turn" || anchorEffect === "rotating"
              ? anchorEffect : "both";
            anchorPlanner = {
              afterRoutingDecision: liveAnchorRouting,
              select: (position, velocity, liveRotating) => selectPatchbayAnchor(
                anchorModel, anchorOptions, liveAnchorRouting ? (liveRotating ? "rotating" : "both") : effect,
                position, velocity, anchorSpacing,
              ),
            };
          }
          const presentationModel = query.get("patchbayPresentationModel");
          const view = query.get(presentationModel ? "patchbayViewTarget" : "patchbayView")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          if (presentationModel && (!view || view.length !== 3 || !view.every(Number.isFinite) ||
              view[0] < 0.5 || view[0] > 8)) {
            throw new Error("A presentation model requires a target zoom, rotation, and hue");
          }
          if (!presentationModel && view && (view.length !== 3 ||
              !view.every(value => Number.isFinite(value) && Math.abs(value) <= 1))) {
            throw new Error("Patch-bay view controls require three normalized zoom, rotation, and hue deltas");
          }
          const keplerModel = query.get("patchbayKeplerModel");
          const timingProbes = query.get("patchbayKeplerProbes")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          const eccentricities = keplerModel
            ? await selectPatchbayEccentricities(keplerModel, timingProbes ?? [])
            : query.get("patchbayKepler")?.split(",")
              .map(part => part.trim() ? Number(part) : NaN) ?? [0, 0];
          if (eccentricities.length !== 2 || !eccentricities.every(value => value >= 0 && value < 1)) {
            throw new Error("Kepler articulation requires two eccentricities in [0, 1)");
          }
          const shape = query.get("patchbayShape")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          if (shape && (shape.length !== 4 || !shape.every(Number.isFinite) ||
              ![shape[0], shape[2]].every(value => value >= 0 && value <= 1))) {
            throw new Error("Source shape requires a minor-axis ratio and orientation per source");
          }
          const shapeModel = query.get("patchbayShapeModel");
          const shapeProbes = query.get("patchbayShapeProbes")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          const sourceShape = shapeModel ? await selectPatchbayShape(shapeModel, shapeProbes ?? [])
            : shape && Float64Array.from(shape);
          const ceiling = Number(query.get("patchbayExcursion") ?? 0.25);
          if (!(ceiling >= 0 && ceiling <= 1)) throw new Error("Excursion must be in [0, 1]");
          const reprise = query.get("patchbayRepriseView")?.split(",")
            .map(part => part.trim() ? Number(part) : NaN);
          let repriseView: [number, number, number] | undefined;
          const repriseViewModel = query.get("patchbayRepriseViewModel");
          if (repriseViewModel && (!presentationModel || !query.has("patchbayRepriseModel") ||
              query.has("patchbayRepriseView"))) {
            throw new Error("Learned reprise zoom requires presentation tracking and reprise recognition");
          }
          if (reprise) {
            const [zoom, rotation, hue] = reprise;
            if (!presentationModel || !query.get("patchbayRepriseModel") || reprise.length !== 3 ||
                !reprise.every(Number.isFinite) || zoom < 0.5 || zoom > 8) {
              throw new Error("A reprise view requires a presentation model, a reprise model, and a valid target view");
            }
            repriseView = [zoom, rotation, hue];
          }
          const cameraModel = query.get("patchbayCameraTurnModel");
          const restoreCamera = query.get("patchbayCameraTurnChange") === "remember";
          if (restoreCamera && (!repriseViewModel || cameraModel)) {
            throw new Error("Remembered framing requires a reprise view model");
          }
          const requestedChange = Number(query.get("patchbayCameraTurnChange"));
          if (cameraModel && (!repriseViewModel || !Number.isFinite(requestedChange) || requestedChange === 0)) {
            throw new Error("The camera turn lesson requires a reprise view model and signed RGB change target");
          }
          const patchbay = await PatchbayPlayer.load(
            patchbayModel, selection, query.get("patchbayContinuityModel") ?? undefined, rotating,
            relationship, envelopeDepth, [offsets[0], offsets[1]], waypoint,
            query.get("patchbayTransitionModel") ?? undefined,
            [eccentricities[0], eccentricities[1]], sourceShape,
            { ceiling, adaptive: query.get("patchbayAdaptiveExcursion") === "1" },
            query.get("patchbayRepriseModel") ?? undefined,
            attackBands,
            attackLesson,
            anchorPlanner,
            start && [start[0], start[1]],
            query.get("patchbayAdaptiveShape") === "1",
            query.get("patchbayAdaptiveBalance") === "1",
          );
          let presentation: PatchbayPresentation | null = null;
          try {
            const articulationModel = query.get("patchbayArticulationModel");
            if (articulationModel) {
              const threshold = query.get("patchbayArticulationThreshold");
              await patchbay.loadArticulationRanker(articulationModel, threshold === null ? null : Number(threshold));
            }
            if (view) presentation = await PatchbayPresentation.load(
              [view[0], view[1], view[2]], presentationModel ?? undefined, repriseView, repriseViewModel ?? undefined,
              restoreCamera ? { restore: true } : cameraModel ? { modelUrl: cameraModel, requestedChange } : undefined,
            );
          } catch (error) {
            await patchbay.release();
            throw error;
          }
          if (disposed) {
            await patchbay.release();
            await presentation?.release();
            return;
          }
          patchbayRef.current = patchbay;
          patchbayPresentationRef.current = presentation;
          setIsModelLoaded(true);
          return;
        }
        const model = new ModelInference();

        const modelResponse = await fetch('/api/model/latest');
        if (!modelResponse.ok) {
          const msg = `Failed to fetch model from API: ${modelResponse.status} ${modelResponse.statusText}`;
          setError(msg);
          setIsModelLoaded(false);
          console.error(msg);
          return;
        }

        const arrayBuffer = await modelResponse.arrayBuffer();

        // Try to get metadata (optional)
        let metadataUrl: string | undefined;
        try {
          const metadataResponse = await fetch('/api/model/metadata');
          if (metadataResponse.ok) {
            const metadataBlob = await metadataResponse.blob();
            metadataUrl = URL.createObjectURL(metadataBlob);
          }
        } catch (e) {
          console.warn('Failed to load metadata:', e);
        }

        await model.loadModel(new Uint8Array(arrayBuffer), metadataUrl);

        modelRef.current = model;
        setIsModelLoaded(true);
        setError(null);
        setModelMetadata(model.getMetadata());
        console.log('✓ Model loaded successfully');
      } catch (err) {
        const errorMsg = err instanceof Error ? err.message : String(err);
        setError(errorMsg);
        setIsModelLoaded(false);
        console.error('Model load failed:', errorMsg);
      }
    };

    loadModel();
    return () => {
      disposed = true;
      const patchbay = patchbayRef.current;
      patchbayRef.current = null;
      void patchbayPresentationRef.current?.release().catch(console.error);
      patchbayPresentationRef.current = null;
      if (patchbay) void patchbay.release().catch(console.error);
    };
  }, []);

  const handleTick = async (tick: AnalysisTick) => {
    if (!rendererRef.current) return;

    try {
      if (patchbayRef.current) {
        const phrase = await patchbayRef.current.inferTick(tick);
        const params = { ...DEFAULT_PARAMS, juliaSeed: phrase.juliaSeed, speed: 0 };
        const presentation = patchbayPresentationRef.current;
        const frame = presentation ? await presentation.apply(params, phrase) : params;
        rendererRef.current?.updateParameters(frame);
        setInferenceFailures(0);
        return;
      }
      if (modelRef.current && modelRef.current.isLoaded()) {
        // Run inference with the model (ordered by the inference queue).
        const params = await modelRef.current.inferTick(tick);
        
        // Update metrics display
        const modelMetrics = modelRef.current.getMetrics();
        setMetrics(modelMetrics);
        
        // Warn if inference is taking too long for live performance
        if (modelMetrics.lastInferenceTime > 30) {
          console.warn(
            `⚠️ Slow inference: ${modelMetrics.lastInferenceTime.toFixed(1)}ms (avg: ${modelMetrics.averageInferenceTime.toFixed(1)}ms)`
          );
        }

        // Reset failure counter on success
        setInferenceFailures(0);
        
        // Update renderer
        rendererRef.current.updateParameters(params);
      } else {
        // Fallback: use default parameters if model not available
        rendererRef.current.updateParameters(DEFAULT_PARAMS);
        setInferenceFailures(prev => prev + 1);
      }
    } catch (err) {
      console.error('Inference error:', err);
      setInferenceFailures(prev => {
        const newCount = prev + 1;
        if (newCount % 10 === 0) {
          console.warn(`⚠️ Inference failures: ${newCount}. Using fallback visualization.`);
        }
        return newCount;
      });
      
      // Use fallback visualization
      rendererRef.current.updateParameters(DEFAULT_PARAMS);
    }
  };

  const toggleVisualization = () => {
    setIsVisualizing(!isVisualizing);
    
    // Update metrics periodically while visualizing
    if (!isVisualizing) {
      if (metricsUpdateRef.current !== null) {
        clearInterval(metricsUpdateRef.current);
        metricsUpdateRef.current = null;
      }
    } else {
      metricsUpdateRef.current = window.setInterval(() => {
        if (modelRef.current?.isLoaded()) {
          setMetrics(modelRef.current.getMetrics());
        }
      }, 500);
    }
  };

  useEffect(() => {
    return () => {
      if (metricsUpdateRef.current !== null) {
        clearInterval(metricsUpdateRef.current);
      }
    };
  }, []);

  return (
    <div style={{ width: '100%', height: '100vh', display: 'flex', flexDirection: 'column' }}>
      <div style={{ padding: '10px', background: '#1a1a1a', color: '#fff', borderBottom: '1px solid #444' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <h1 style={{ margin: '0 0 10px 0' }}>FractalSync - Julia Set Music Visualizer</h1>
            <div style={{ display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' }}>
              <button
                onClick={toggleVisualization}
                disabled={!isModelLoaded}
                style={{
                  padding: '10px 20px',
                  fontSize: '16px',
                  background: isVisualizing ? '#ff4444' : '#44ff44',
                  color: '#000',
                  border: 'none',
                  borderRadius: '5px',
                  cursor: isModelLoaded ? 'pointer' : 'not-allowed',
                  fontWeight: 'bold'
                }}
              >
                {isVisualizing ? '■ Stop' : '▶ Start'} Visualization
              </button>

              <label style={{
                padding: '8px 16px',
                background: '#444',
                borderRadius: '5px',
                cursor: 'pointer',
                fontSize: '14px'
              }}>
                {audioFile ? `📁 ${audioFile.name}` : '🎵 Choose Audio File'}
                <input
                  type="file"
                  accept="audio/*"
                  onChange={(e) => setAudioFile(e.target.files ? e.target.files[0] : null)}
                  style={{ display: 'none' }}
                />
              </label>

              {/* Temporary shading controls for experimentation */}
              <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                <label style={{ color: '#ddd', fontSize: '13px' }}>
                  <div style={{ fontSize: '11px' }}>Height</div>
                  <input type="range" min="0.2" max="8" step="0.1" defaultValue="8.0" onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    rendererRef.current?.setHeightScale(v);
                  }} />
                </label>

                <label style={{ color: '#ddd', fontSize: '13px' }}>
                  <div style={{ fontSize: '11px' }}>FD ε (px)</div>
                  <input type="range" min="0.1" max="3" step="0.1" defaultValue="0.6" onChange={(e) => {
                    const v = parseFloat(e.target.value);
                    rendererRef.current?.setFdEps(v);
                  }} />
                </label>

                <label style={{ color: '#ddd', fontSize: '13px' }}>
                  <div style={{ fontSize: '11px' }}>FD Iter</div>
                  <input type="range" min="32" max="512" step="8" defaultValue="160" onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    rendererRef.current?.setFdIter(v);
                  }} />
                </label>


                <label style={{ color: '#ddd', fontSize: '13px' }}>
                  <div style={{ fontSize: '11px' }}>Fresnel Power</div>
                  <input type="range" min="0.5" max="8" step="0.1" defaultValue="3.0" onChange={(e) => {
                    const p = parseFloat(e.target.value);
                    rendererRef.current?.setFresnelPower(p);
                  }} />
                </label>

                <label style={{ color: '#ddd', fontSize: '13px' }}>
                  <div style={{ fontSize: '11px' }}>Fresnel Boost</div>
                  <input type="range" min="0" max="2" step="0.01" defaultValue="0.25" onChange={(e) => {
                    const b = parseFloat(e.target.value);
                    rendererRef.current?.setFresnelBoost(b);
                  }} />
                </label>

                <label style={{ color: '#ddd', fontSize: '13px' }}>
                  <div style={{ fontSize: '11px' }}>Rim</div>
                  <input type="range" min="0" max="1" step="0.01" defaultValue="0.08" onChange={(e) => {
                    const r = parseFloat(e.target.value);
                    rendererRef.current?.setRimIntensity(r);
                  }} />
                </label>


                <label style={{ color: '#ddd', fontSize: '13px' }} title="If checked, the renderer will prefer gradient-derived normals when computing shading; otherwise analytic normals will be used">
                  <div style={{ fontSize: '11px' }}>Prefer Gradient Normals</div>
                  <input type="checkbox" defaultChecked={true} disabled={gradMode === 'off'} onChange={(e) => {
                    rendererRef.current?.setPreferGradientNormals(e.target.checked);
                  }} />
                </label>

              </div>

              <label style={{ color: '#ddd', fontSize: '13px' }}>
                <div style={{ fontSize: '11px' }}>Grad Mode</div>
                <select defaultValue={'full'} onChange={(e) => {
                  const v = e.target.value as 'off' | 'cheap' | 'full';
                  rendererRef.current?.setGradientMode(v);
                  setGradMode(v);
                }}>
                  <option value="off">Off (fast)</option>
                  <option value="cheap">Cheap (gated FD)</option>
                  <option value="full">Full (accurate)</option>
                </select>
              </label>

              {audioFile && (
                <button
                  onClick={() => setAudioFile(null)}
                  style={{
                    padding: '8px 12px',
                    background: '#ff4444',
                    color: '#fff',
                    border: 'none',
                    borderRadius: '3px',
                    cursor: 'pointer',
                    fontSize: '12px'
                  }}
                >
                  Use Microphone
                </button>
              )}
              
              {!isModelLoaded && (
                <span style={{ color: '#ffff00' }}>⏳ Loading model...</span>
              )}
              
              {isModelLoaded && (
                <span style={{ color: '#44ff44' }}>✓ Ready</span>
              )}
              
              {error && (
                <span style={{ color: '#ff4444' }}>✗ {error.substring(0, 40)}...</span>
              )}
              
              {inferenceFailures > 0 && (
                <span style={{ color: '#ffaa00' }}>⚠️ {inferenceFailures} failures (fallback mode)</span>
              )}
            </div>
          </div>
          
          <button
            onClick={() => setShowMetrics(!showMetrics)}
            style={{
              padding: '5px 10px',
              background: '#444',
              color: '#fff',
              border: 'none',
              borderRadius: '3px',
              cursor: 'pointer',
              fontSize: '12px'
            }}
          >
            {showMetrics ? 'Hide' : 'Show'} Metrics
          </button>

          <button
            onClick={() => setShowModelInfo(!showModelInfo)}
            style={{
              padding: '5px 10px',
              background: '#444',
              color: '#fff',
              border: 'none',
              borderRadius: '3px',
              cursor: 'pointer',
              fontSize: '12px',
              marginLeft: '5px'
            }}
            title="Show model information"
          >
            {showModelInfo ? 'Hide' : 'Show'} Model
          </button>
          
          <button
            onClick={() => {
              const newState = !audioReactiveEnabled;
              setAudioReactiveEnabled(newState);
              if (modelRef.current) {
                modelRef.current.setAudioReactivePostProcessing(newState);
              }
            }}
            style={{
              padding: '5px 10px',
              background: audioReactiveEnabled ? '#4CAF50' : '#666',
              color: '#fff',
              border: 'none',
              borderRadius: '3px',
              cursor: 'pointer',
              fontSize: '12px',
              marginLeft: '10px'
            }}
            title="Toggle audio-reactive post-processing (MR #8 / commit 75c1a43)"
          >
            Audio-Reactive: {audioReactiveEnabled ? 'ON' : 'OFF'}
          </button>
        </div>

        {showMetrics && metrics && (
          <div style={{
            marginTop: '10px',
            padding: '10px',
            background: '#000',
            border: '1px solid #444',
            fontFamily: 'monospace',
            fontSize: '12px',
            color: '#0f0'
          }}>
            <div>Last inference: {metrics.lastInferenceTime.toFixed(2)}ms</div>
            <div>Average inference: {metrics.averageInferenceTime.toFixed(2)}ms</div>
            <div>Breakdown: norm={metrics.normalizationTime.toFixed(2)}ms infer={metrics.inferenceTime.toFixed(2)}ms post={metrics.postProcessingTime.toFixed(2)}ms</div>
            {metrics.averageInferenceTime > 16 && (
              <div style={{ color: '#ff4444' }}>⚠️ Average inference exceeds 16ms frame budget (60 FPS)</div>
            )}
          </div>
        )}

        {showModelInfo && modelMetadata && (
          <div style={{
            marginTop: '10px',
            padding: '10px',
            background: '#1a3a1a',
            border: '1px solid #44ff44',
            fontFamily: 'monospace',
            fontSize: '12px',
            color: '#44ff44',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center'
          }}>
            <div>
              <strong>📦 Model Loaded:</strong>
              {modelMetadata.epoch && <span> Epoch {modelMetadata.epoch}</span>}
              {modelMetadata.window_frames && <span> | Window: {modelMetadata.window_frames}</span>}
              {modelMetadata.input_dim && <span> | Input: {modelMetadata.input_dim}</span>}
              {modelMetadata.output_dim && <span> | Output: {modelMetadata.output_dim}</span>}
              {modelMetadata.timestamp && (
                <span> | {new Date(modelMetadata.timestamp).toLocaleString()}</span>
              )}
              {modelMetadata.git_hash && (
                <span style={{ marginLeft: '10px', color: '#88ff88' }}>
                  #{modelMetadata.git_hash.substring(0, 8)}
                </span>
              )}
            </div>
            <button
              onClick={() => setShowModelInfo(false)}
              style={{
                background: 'transparent',
                color: '#44ff44',
                border: '1px solid #44ff44',
                borderRadius: '3px',
                padding: '2px 8px',
                cursor: 'pointer',
                fontSize: '11px'
              }}
            >
              ✕
            </button>
          </div>
        )}
      </div>

      <div style={{ flex: 1, width: '100%', height: '100%', display: 'flex', position: 'relative' }}>
        <canvas
          ref={canvasRef}
          style={{
            flex: 1,
            width: '100%',
            height: '100%',
            display: 'block',
            background: '#000'
          }}
          id="visualizerCanvas"
        />

        <FullscreenToggle targetId="visualizerCanvas" position="top-right" />
      </div>

      {isVisualizing && (
        <AudioCapture onTick={handleTick} enabled={isVisualizing} audioFile={audioFile} />
      )}
    </div>
  );
}

// Reproducible Map path loading/editing measurement, not a realtime SLA.
// Build the selected Rust binary before running. No audio, preview raster or
// render frames are prepared, and there is no performance pass/fail threshold.
// Usage: node scripts/project/benchmark-map.mjs [anchors=32] [repeats=5]
// FRACTALSYNC_PROJECT_BIN selects another binary, including a release build.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {cpus} from 'node:os';
import {join, resolve} from 'node:path';
import {performance} from 'node:perf_hooks';
import {ProjectEngine, repositoryRoot} from './project-files.mjs';

const count = Number(process.argv[2] || 32);
const repeats = Number(process.argv[3] || 5);
if (!Number.isInteger(count) || count < 4 || count > 512) throw Error('Use 4..512 anchors.');
if (!Number.isInteger(repeats) || repeats < 1 || repeats > 30) throw Error('Use 1..30 repeats.');
const binary = resolve(process.env.FRACTALSYNC_PROJECT_BIN || join(repositoryRoot, 'target', 'debug', `fractalsync_project${process.platform === 'win32' ? '.exe' : ''}`));
const binaryHash = createHash('sha256').update(await readFile(binary)).digest('hex');
const duration = count;
const create = {op:'new', id:'map-benchmark', title:'Map benchmark', duration_seconds:duration};
const elapsed = async operation => {
  const start = performance.now();
  const result = await operation();
  return {ms:performance.now() - start, result};
};
const summarize = timings => {
  const sorted = [...timings].sort((a,b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return {runs:timings.length, median_ms:sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2,
    min_ms:sorted[0], max_ms:sorted.at(-1), samples_ms:timings};
};
const diagnostics = async engine => {
  const result = await engine.request({op:'map_authoring', action:'inspect', axis:'real'});
  assert(Array.isArray(result.diagnostics), 'Rebuild the Rust binary: Map diagnostics are missing.');
  assert(result.diagnostics.every(d => typeof d.reused === 'boolean'), 'Rebuild the Rust binary: span reuse diagnostics are missing.');
  return result.diagnostics;
};
const reused = details => details.filter(d => d.reused).length;

const start = performance.now();
const engine = new ProjectEngine(binary);
let coldEngine;
try {
  const constant = await engine.request(create);
  const newConstantMs = performance.now() - start;
  assert(constant.instrument.c_path, 'Rebuild the Rust binary: native Map paths are unavailable.');
  const project = structuredClone(constant);
  project.instrument.c_path.nodes = Array.from({length:count}, (_,i) => ({id:`c.node.${i}`, time:i,
    c:i % 2 ? [-0.746,0.187] : [-0.745,0.186]}));

  const constantLoads = [];
  for (let i=0; i<repeats; i++) constantLoads.push((await elapsed(() => engine.request({op:'load',project:constant}))).ms);

  // This process has no compiled project or previously loaded geometry. The
  // timer includes spawn, lazy raster initialization and its identity hash.
  const coldStart = performance.now();
  coldEngine = new ProjectEngine(binary);
  await coldEngine.request({op:'load',project});
  const coldPathMs = performance.now() - coldStart;
  const coldDetails = await diagnostics(coldEngine);
  assert.equal(reused(coldDetails), 0);
  coldEngine.close(); coldEngine = null;

  // Reset to a one-node constant before every load, so each run must solve all
  // spatial spans. The already running process and raster remain warm.
  const freshLoads = [];
  for (let i=0; i<repeats; i++) {
    await engine.request({op:'load',project:constant});
    freshLoads.push((await elapsed(() => engine.request({op:'load',project}))).ms);
    assert.equal(reused(await diagnostics(engine)), 0);
  }
  const freshDetails = await diagnostics(engine);

  const unchangedLoads = [];
  for (let i=0; i<repeats; i++) {
    unchangedLoads.push((await elapsed(() => engine.request({op:'load',project}))).ms);
    assert.equal(reused(await diagnostics(engine)), count - 1);
  }

  const middle = Math.floor(count / 2);
  const retimed = structuredClone(project);
  retimed.instrument.c_path.nodes[middle].time += 0.125;
  const timeEdits = [];
  for (let i=0; i<repeats; i++) {
    await engine.request({op:'load',project});
    timeEdits.push((await elapsed(() => engine.request({op:'load',project:retimed}))).ms);
    assert.equal(reused(await diagnostics(engine)), count - 1);
  }

  const moved = structuredClone(project);
  moved.instrument.c_path.nodes[middle].c[0] -= 0.00002;
  const coordinateEdits = [];
  for (let i=0; i<repeats; i++) {
    await engine.request({op:'load',project});
    coordinateEdits.push((await elapsed(() => engine.request({op:'load',project:moved}))).ms);
    assert.equal(reused(await diagnostics(engine)), count - 3);
  }

  // The ordinary authoring request returns a validated draft and its diagnostic
  // report; it does not install a project. Measure it separately from full load.
  await engine.request({op:'load',project});
  const draftEdits = [];
  for (let i=0; i<repeats; i++) {
    const measured = await elapsed(() => engine.request({op:'map_authoring',action:'move',axis:'real',
      nodes:[{id:project.instrument.c_path.nodes[middle].id,time_seconds:middle,physical_value:moved.instrument.c_path.nodes[middle].c[0]}]}));
    draftEdits.push(measured.ms);
    assert.equal(reused(measured.result.diagnostics), count - 3);
  }

  console.log(JSON.stringify({
    environment:{platform:process.platform,arch:process.arch,cpu:cpus()[0]?.model,node:process.version,binary,
      binary_sha256:binaryHash,build_profile:binary.includes('/target/debug/') ? 'debug (unoptimized)' : 'custom binary; see build command'},
    fixture:{engine_version:project.engine_version,anchors:count,spans:count-1,duration_seconds:duration,
      document_bytes:Buffer.byteLength(JSON.stringify(project)),audio_sources:0,geometry:project.instrument.c_path.geometry,
      solver_versions:[...new Set(freshDetails.map(d => d.solver_version))],
      solved_steps:freshDetails.reduce((n,d) => n + d.steps,0),
      resolution_limited_spans:freshDetails.filter(d => d.unresolved_samples > 0).length},
    process_start_and_new_constant_ms:newConstantMs,
    process_start_and_fresh_path_load_ms:coldPathMs,
    constant_load:summarize(constantLoads),
    warm_process_fresh_path_load:{...summarize(freshLoads),reused_spans:0},
    unchanged_path_load:{...summarize(unchangedLoads),reused_spans:count-1},
    node_time_edit:{...summarize(timeEdits),reused_spans:count-1},
    node_coordinate_edit:{...summarize(coordinateEdits),reused_spans:count-3},
    node_coordinate_authoring_draft:{...summarize(draftEdits),reused_spans:count-3},
    measurement:'Node JSON serialization + local IPC + Rust deserialize/validate/compile + normalized JSON response. Diagnostics inspections and reset loads are outside each timed sample. No audio, raster preview, render frames, browser or file reads beyond binary identity.',
    limitation:'Alternating nearby anchors exercise a well-conditioned local path, not worst-case geodesic solving. No performance threshold or realtime guarantee.'
  },null,2));
} finally { coldEngine?.close(); engine.close(); }

// Reproducible Scale/Twist project load/edit measurements, not a realtime SLA.
// Build the selected Rust executable, then run this alone after tests finish:
// FRACTALSYNC_PROJECT_BIN=/tmp/fractalsync-release/release/fractalsync_project \
//   node scripts/project/benchmark-scale-twist.mjs [anchors=8] [repeats=3]
// No audio preparation, preview raster, rendered frames or browser work.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {cpus, release, tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {performance} from 'node:perf_hooks';
import {ProjectEngine, repositoryRoot} from './project-files.mjs';

const count = Number(process.argv[2] || 8);
const repeats = Number(process.argv[3] || 3);
if (!Number.isInteger(count) || count < 4 || count > 128) throw Error('Use 4..128 anchors.');
if (!Number.isInteger(repeats) || repeats < 1 || repeats > 30) throw Error('Use 1..30 repeats.');
const binary = resolve(process.env.FRACTALSYNC_PROJECT_BIN || join(repositoryRoot, 'target', 'debug', `fractalsync_project${process.platform === 'win32' ? '.exe' : ''}`));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const binaryHash = hash(await readFile(binary));
const reference = JSON.parse(await readFile(join(repositoryRoot, 'examples', 'native-map-handles-project.fractalsync'), 'utf8'));
const duration = count - 1;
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
const reuseCount = diagnostics => {
  assert(Array.isArray(diagnostics), 'Native Map diagnostics are required.');
  assert.equal(diagnostics.length, count - 1, 'The fixture must have one diagnostic per span.');
  assert(diagnostics.every(d => typeof d.reused === 'boolean'), 'Native reuse diagnostics are required.');
  return diagnostics.filter(d => d.reused).length;
};
const inspect = engine => engine.request({op:'map_authoring', action:'inspect', axis:'scale'});
const directory = await mkdtemp(join(tmpdir(), 'fractalsync-scale-twist-benchmark-'));
const start = performance.now();
const engine = new ProjectEngine(binary);
let coldEngine;
try {
  const constant = await engine.request({op:'new', id:'scale-twist-benchmark', title:'Scale and Twist benchmark', duration_seconds:duration});
  const newConstantMs = performance.now() - start;
  assert.equal(constant.version, 5, 'Rebuild the Rust binary with native v5 support.');
  assert.equal(constant.instrument.scale_twist_path.chart, 'julia-scale-twist/1');

  // Author the exact same local control polygon as the earlier Map benchmark,
  // then ask Rust to convert its saved coordinates. No JavaScript chart math.
  const legacy = structuredClone(constant);
  delete legacy.instrument.scale_twist_path;
  legacy.instrument.c_path = structuredClone(reference.instrument.c_path);
  legacy.instrument.c_path.nodes = Array.from({length:count}, (_,i) => {
    const c = i % 2 ? [-0.746,0.187] : [-0.745,0.186];
    return {id:`c.node.${i}`, time:i, c,
      ...(i > 0 ? {incoming:{time:i-1/3,c:[...c]}} : {}),
      ...(i < count-1 ? {outgoing:{time:i+1/3,c:[...c]}} : {})};
  });
  await engine.request({op:'load',project:legacy});
  const converted = await engine.request({op:'map_authoring',action:'convert_coordinates',axis:'scale'});
  assert(converted.project.instrument.scale_twist_path && !converted.project.instrument.c_path);
  assert.equal(converted.project.routing.routes.length, 0);

  // Match the editor's JSON save bytes, and read the file through the native
  // parser before timing. File creation/read and conversion are setup costs.
  const savedBytes = Buffer.from(`${JSON.stringify(converted.project,null,2)}\n`);
  const fixturePath = join(directory, 'scale-twist-benchmark.fractalsync');
  await writeFile(fixturePath, savedBytes);
  const project = await engine.request({op:'read',path:fixturePath});
  assert.deepEqual(project, converted.project, 'Native saved-file round trip must retain authored data.');
  const path = project.instrument.scale_twist_path;

  const constantLoads = [];
  for (let i=0; i<repeats; i++) constantLoads.push((await elapsed(() => engine.request({op:'load',project:constant}))).ms);

  // No compiled project or raster has been loaded in this new process. The
  // timer includes spawning it and initializing/hash-checking the raster.
  const coldStart = performance.now();
  coldEngine = new ProjectEngine(binary);
  await coldEngine.request({op:'load',project});
  const coldPathMs = performance.now() - coldStart;
  const coldDetails = (await inspect(coldEngine)).diagnostics;
  assert.equal(reuseCount(coldDetails), 0);
  coldEngine.close(); coldEngine = null;

  // Each reset removes compiled spans while retaining the warm process and
  // geometry raster. Inspections and resets are outside every timed sample.
  const freshLoads = [];
  let freshDetails;
  for (let i=0; i<repeats; i++) {
    await engine.request({op:'load',project:constant});
    freshLoads.push((await elapsed(() => engine.request({op:'load',project}))).ms);
    freshDetails = (await inspect(engine)).diagnostics;
    assert.equal(reuseCount(freshDetails), 0);
  }
  const unchangedLoads = [];
  for (let i=0; i<repeats; i++) {
    unchangedLoads.push((await elapsed(() => engine.request({op:'load',project}))).ms);
    assert.equal(reuseCount((await inspect(engine)).diagnostics), count - 1);
  }

  const middle = Math.floor(count / 2);
  const node = path.nodes[middle];
  const influencedSpans = [middle-2,middle-1,middle,middle+1].filter(i => i>=0 && i<count-1).length;
  const expectedReuse = count - 1 - influencedSpans;
  const retime = {op:'map_authoring',action:'move',axis:'scale',nodes:[{
    id:node.id,time_seconds:node.time+0.125,physical_value:node.scale_twist[0],
  }]};
  const timeEdits = [];
  for (let i=0; i<repeats; i++) {
    const measured = await elapsed(() => engine.request(retime));
    timeEdits.push(measured.ms);
    assert.equal(reuseCount(measured.result.diagnostics), expectedReuse);
    const edited = measured.result.project.instrument.scale_twist_path.nodes[middle];
    assert.deepEqual(edited.scale_twist, node.scale_twist, 'Retiming must retain saved coordinates exactly.');
    for (const side of ['incoming','outgoing']) {
      assert.deepEqual(edited[side].scale_twist, node[side].scale_twist);
      assert.equal(edited[side].time, node[side].time + 0.125);
    }
  }

  // A visible timeline handle changes one authored coordinate; Rust performs
  // the inverse chart, intrinsic handle coupling, and full candidate compile.
  const control = {op:'map_authoring',action:'control',axis:'scale',node_id:node.id,side:'outgoing',
    physical_value:node.outgoing.scale_twist[0]-0.00001};
  const controlEdits = [];
  for (let i=0; i<repeats; i++) {
    const measured = await elapsed(() => engine.request(control));
    controlEdits.push(measured.ms);
    assert.equal(reuseCount(measured.result.diagnostics), expectedReuse);
    const edited = measured.result.project.instrument.scale_twist_path.nodes[middle];
    assert.deepEqual(edited.scale_twist, node.scale_twist);
    assert.equal(edited.outgoing.scale_twist[0], control.physical_value);
    assert.equal(edited.outgoing.scale_twist[1], node.outgoing.scale_twist[1]);
    assert.equal(edited.outgoing.time, node.outgoing.time);
  }
  assert.deepEqual((await inspect(engine)).project, project, 'Authoring requests must leave the installed baseline unchanged.');

  console.log(JSON.stringify({
    environment:{platform:process.platform,arch:process.arch,kernel:release(),cpu:cpus()[0]?.model,node:process.version,binary,
      binary_sha256:binaryHash,build_profile:process.env.FRACTALSYNC_BENCHMARK_PROFILE || 'selected binary; build flags not inferred',
      ...(process.env.FRACTALSYNC_BENCHMARK_BUILD_COMMAND ? {build_command:process.env.FRACTALSYNC_BENCHMARK_BUILD_COMMAND} : {})},
    fixture:{engine_version:project.engine_version,path_version:path.version,coordinate_chart:path.chart,
      anchors:count,spans:count-1,duration_seconds:duration,
      document_bytes:Buffer.byteLength(JSON.stringify(project)),saved_document_bytes:savedBytes.length,saved_document_sha256:hash(savedBytes),
      serialization:'document_bytes is compact request JSON; saved_document_bytes is the actual editor-style pretty JSON file including its final newline.',
      native_save_roundtrip_verified:true,audio_sources:0,geometry:path.geometry,
      solver_versions:[...new Set(freshDetails.map(d => d.solver_version))],
      solved_steps:freshDetails.reduce((n,d) => n + d.steps,0),
      resolution_limited_spans:freshDetails.filter(d => d.unresolved_samples > 0).length,
      setup:'Eight nearby alternating c anchors by default, collapsed spatial controls, converted through native convert_coordinates before saving. Setup and conversion are outside measured samples.'},
    process_start_and_new_constant_ms:newConstantMs,
    process_start_and_fresh_path_load_ms:coldPathMs,
    constant_load:summarize(constantLoads),
    warm_process_fresh_path_load:{...summarize(freshLoads),reused_spans:0},
    unchanged_path_load:{...summarize(unchangedLoads),reused_spans:count-1},
    node_time_authoring_draft:{...summarize(timeEdits),reused_spans:expectedReuse,clock_offset_seconds:0.125},
    node_scale_control_authoring_draft:{...summarize(controlEdits),reused_spans:expectedReuse,scale_offset:-0.00001},
    measurement:'Node JSON serialization + local IPC + Rust deserialize/validate/compile + normalized JSON response. Draft timings also include native node/control projections and diagnostics returned by the editing API. Setup conversion, saved-file creation/read, binary hashing, reset loads and separate inspections are outside timed samples. No audio, preview raster, rendered frames or browser drawing.',
    limitation:'This small local path is not a worst-case geodesic solve or a realtime guarantee. Its controls initially coincide spatially with their anchors. One edit can invalidate four spans through neighboring shared acceleration and jerk. Cold and warm samples are separate observations; this is not a cross-version speed comparison. Geometry diagnostics remain resolution limited.'
  },null,2));
} finally {
  coldEngine?.close();
  engine.close();
  await rm(directory,{recursive:true,force:true});
}

// Exercise the installed native pipeline, including the geometry-changing
// control, shared authored path, landmark camera, seeking and saved export.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ProjectWorkspace } from './serve.mjs';
import { fingerprint } from './project-files.mjs';

const permeabilityId = 'map.shore_permeability';
const parameter = (project, id) => project.routing.parameters.find(value => value.id === id);
const difference = (a, b) => Math.hypot(...a.map((value, axis) => value - b[axis]));
const envelope = (id, a, b) => ({ kind: 'envelope', interpolation: 'septic', keys: [
  { id: `${id}.start`, time: 0, value: a }, { id: `${id}.end`, time: 4, value: b },
] });

test('native sensitivity choreography shares authoring, routed permeability, camera and exact-time export', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-sensitivity-'));
  const workspace = await new ProjectWorkspace(directory).initialize();
  t.after(async () => { workspace.close(); await rm(directory, { recursive: true, force: true }); });
  await workspace.create({ title: 'Sensitivity choreography', duration_seconds: 4 });
  const query = (op, values) => workspace.query(op, { revision: workspace.revision, ...values });
  const install = project => workspace.update({ revision: workspace.revision, project });
  const frame = time_seconds => workspace.frame({ revision: workspace.revision, time_seconds });
  const control = parameter(workspace.project, permeabilityId);
  assert(control, 'New projects expose Shore permeability without a metric selection step.');
  assert.equal(workspace.project.version, 7);
  assert.equal(control.edit_coordinate, 'natural_log');
  assert.equal(control.composition, 'multiply_one_plus');
  assert(workspace.project.instrument.scale_twist_path.geometry.sensitivity_metric);
  assert(!workspace.project.instrument.c_path);

  const startId = workspace.project.instrument.scale_twist_path.nodes[0].id;
  let draft = await query('map_authoring', { action: 'move_point', axis: 'scale', node_id: startId, c: [-2.1, 0] });
  await install(draft.project);
  draft = await query('map_authoring', { action: 'convert', axis: 'scale', id_prefix: 'phrase' });
  await install(draft.project);
  const endId = workspace.project.instrument.scale_twist_path.nodes[1].id;
  draft = await query('map_authoring', { action: 'move_point', axis: 'scale', node_id: endId, c: [-1.9, 0] });
  parameter(draft.project, permeabilityId).authored = { kind: 'constant', value: .2 };
  await install(draft.project);
  const authoredPath = structuredClone(workspace.project.instrument.scale_twist_path);
  const low = await frame(1.75), departure = await frame(0), arrival = await frame(4);
  const higher = structuredClone(workspace.project);
  parameter(higher, permeabilityId).authored.value = 2;
  await install(higher);
  const high = await frame(1.75);
  assert(difference(low.c_projection.authored, high.c_projection.authored) > 1e-9,
    'Permeability changes compiled motion, not just a displayed scalar.');
  assert.deepEqual(workspace.project.instrument.scale_twist_path, authoredPath,
    'Changing geometry preserves the authored shared nodes and handles.');
  assert(difference((await frame(0)).c_projection.authored, departure.c_projection.authored) < 1e-10);
  assert(difference((await frame(4)).c_projection.authored, arrival.c_projection.authored) < 1e-10);

  // The same generic Bezier authoring API owns the logarithmic control.
  let automated = await query('bezier_authoring', { authored_id: permeabilityId,
    action: 'convert', clock: 'song_seconds', coordinate: 'natural_log', id_prefix: 'permeability' });
  await install(automated.project);
  automated = await query('bezier_authoring', { authored_id: permeabilityId, action: 'move',
    nodes: [{ id: 'permeability.0', time_seconds: 0, physical_value: .2 }] });
  const routed = automated.project;
  routed.routing.sources.push({ id: 'gesture', label: 'Permeability phrase',
    port: { kind: 'control', semantic: 'normalized_level', unit: 'normalized_amplitude', bounds: { min: 0, max: 1 } },
    clock: { kind: 'song_seconds' }, provenance: { kind: 'unknown' } });
  routed.source_bindings.push({ source_id: 'gesture', provider: { kind: 'authored', value: envelope('gesture', 0, 1) } });
  const descriptor = (await workspace.session()).registry.find(value => value.id === permeabilityId);
  routed.routing.routes.push({ id: 'gesture-permeability', label: 'Permeability phrase', source_id: 'gesture',
    parameter_id: permeabilityId, depth: { parameter_id: 'gesture-permeability.depth', label: 'Depth',
      unit: descriptor.route_depth_unit, bounds: descriptor.preferred_depth_bounds,
      authored: { kind: 'constant', value: .5 } }, bypassed: false });
  await install(routed);
  const moving = await frame(1.75);
  assert(moving.parameters[permeabilityId] > moving.authored[permeabilityId]);
  assert.equal(moving.parameter_stacks[permeabilityId].layers[0].route_id, 'gesture-permeability');
  assert(difference(moving.c_projection.authored, high.c_projection.authored) > 1e-9);
  assert.deepEqual(workspace.project.instrument.scale_twist_path, authoredPath);

  // Landmark tracking follows this same resolved path; camera controls are
  // still authored independently and exported in the same native frame.
  const landmark = await query('landmark_authoring', { action: 'latch', time_seconds: .25,
    event_id: 'follow', transition_seconds: .25, landmark: 'marked_fixed_point' });
  const withCamera = structuredClone(workspace.project);
  withCamera.landmark_camera = landmark.landmark_camera;
  parameter(withCamera, 'camera.center_real').authored.value = .1;
  parameter(withCamera, 'camera.zoom').authored = envelope('zoom', 1.35, 2);
  await install(withCamera);
  const expected = await frame(1.75);
  assert.equal(expected.camera_tracking.reference.landmark, 'marked_fixed_point');
  await frame(3.4); await frame(.1);
  assert.deepEqual(await frame(1.75), expected, 'Seeking has no traversal-history dependence.');
  const document = structuredClone(workspace.project);
  const revision = workspace.revision;
  const invalid = structuredClone(document);
  parameter(invalid, permeabilityId).authored = { kind: 'constant', value: 0 };
  await assert.rejects(install(invalid));
  assert.equal(workspace.revision, revision);
  assert.deepEqual(workspace.project, document);
  assert.deepEqual(await frame(1.75), expected);

  await workspace.save({ revision: workspace.revision, name: 'Sensitivity choreography' });
  assert.deepEqual(JSON.parse(await readFile(join(directory, 'Sensitivity choreography.fractalsync'), 'utf8')), document);
  await workspace.create({ title: 'Temporary project', duration_seconds: 1 });
  await workspace.openSaved('Sensitivity choreography');
  assert.deepEqual(workspace.project, document);
  assert.deepEqual(await frame(1.75), expected);
  const output = JSON.parse(await readFile(await workspace.export('performance', { fps: 4 }), 'utf8'));
  assert.deepEqual(output.frames[7], expected, 'Preview and export use the identical native evaluation.');
  const archive = await workspace.export('portable');
  await workspace.importFile(archive);
  assert.deepEqual(await frame(1.75), expected);
});

test('prepared audio publishes reprojected coupled handles before saving or exporting', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-sensitivity-audio-'));
  const workspace = await new ProjectWorkspace(directory).initialize();
  t.after(async () => { workspace.close(); await rm(directory, { recursive: true, force: true }); });
  if (!workspace.capabilities.audio_decode) return t.skip('FFmpeg/ffprobe are not installed');
  await workspace.create({ title: 'Prepared sensitivity handles', duration_seconds: 4 });
  const install = project => workspace.update({ revision: workspace.revision, project });
  const edit = async values => {
    const result = await workspace.query('map_authoring', { revision: workspace.revision, axis: 'scale', ...values });
    await install(result.project);
    return result;
  };
  const firstId = workspace.project.instrument.scale_twist_path.nodes[0].id;
  await edit({ action: 'move_point', node_id: firstId, c: [-2.1, .05] });
  await edit({ action: 'convert', id_prefix: 'audio-phrase' });
  await edit({ action: 'move_point', node_id: workspace.project.instrument.scale_twist_path.nodes[1].id, c: [-1.9, .08] });
  await edit({ action: 'insert', node_id: 'moving', time_seconds: 2 });
  await edit({ action: 'control', node_id: 'moving', side: 'outgoing', time_seconds: 2.7, c: [-1.96, .1] });
  const sampleRate = 48000, count = sampleRate * 4, wav = Buffer.alloc(44 + count * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24); wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(count * 2, 40);
  for (let i = 0; i < count; i++) wav.writeInt16LE(Math.round(6000 * Math.sin(2 * Math.PI * 120 * i / sampleRate)), 44 + 2 * i);
  const upload = join(directory, '.tmp', 'permeability-tone.wav');
  await writeFile(upload, wav);
  const { asset } = await workspace.addAsset({ path: upload, sha256: await fingerprint(upload), byte_length: wav.length }, 'Permeability tone.wav');
  const project = structuredClone(workspace.project);
  project.assets.push(asset);
  project.routing.sources.push({ id: 'audio', label: 'Audio permeability',
    port: { kind: 'control', semantic: 'normalized_level', unit: 'normalized_amplitude', bounds: { min: 0, max: 1 } },
    clock: { kind: 'song_seconds' }, provenance: { kind: 'unknown' } });
  project.source_bindings.push({ source_id: 'audio', provider: { kind: 'audio_rms', asset_id: asset.id,
    band: 'low', low_hz: 250, high_hz: 2000, rms_window_seconds: .045, normalization_gain: 4 } });
  const descriptor = (await workspace.session()).registry.find(value => value.id === permeabilityId);
  project.routing.routes.push({ id: 'audio-permeability', label: 'Audio permeability', source_id: 'audio', parameter_id: permeabilityId,
    depth: { parameter_id: 'audio-permeability.depth', label: 'Depth', unit: descriptor.route_depth_unit,
      bounds: descriptor.preferred_depth_bounds, authored: { kind: 'constant', value: 3 } }, bypassed: false });
  const invalidBytes = Buffer.from('Deliberately invalid audio for transaction rollback.');
  const invalidUpload = join(directory, '.tmp', 'invalid-audio.wav');
  await writeFile(invalidUpload, invalidBytes);
  const { asset: invalidAsset } = await workspace.addAsset({ path: invalidUpload,
    sha256: await fingerprint(invalidUpload), byte_length: invalidBytes.length }, 'Invalid audio.wav');
  const withLateFailure = document => {
    const candidate = structuredClone(document);
    candidate.assets.push(invalidAsset);
    candidate.routing.sources.push({ ...structuredClone(candidate.routing.sources[0]), id: 'late-failure', label: 'Late decode failure' });
    candidate.source_bindings.push({ source_id: 'late-failure', provider: { ...candidate.source_bindings[0].provider, asset_id: invalidAsset.id } });
    return candidate;
  };
  await install(withLateFailure(project));
  await workspace.save({ revision: workspace.revision, name: 'Before failed preparation' });
  const unready = structuredClone(workspace.project), unreadyRevision = workspace.revision;
  let interim;
  const request = workspace.engine.request.bind(workspace.engine);
  workspace.engine.request = async input => {
    const result = await request(input);
    if (input.op === 'audio' && input.source_id === 'audio') interim = await request({ op: 'document' });
    return result;
  };
  try { await assert.rejects(workspace.prepare(unreadyRevision), /ffprobe/); }
  finally { workspace.engine.request = request; }
  assert(interim, 'The earlier geometry source was installed before the late decode failed.');
  assert.notDeepEqual(interim.instrument.scale_twist_path.nodes[1].incoming,
    unready.instrument.scale_twist_path.nodes[1].incoming);
  assert.equal(workspace.revision, unreadyRevision);
  assert.equal(workspace.dirty, false);
  assert.equal((await workspace.session()).prepared, false);
  assert.deepEqual(workspace.project, unready);
  assert.deepEqual(await request({ op: 'document' }), unready, 'Failure restores the native authored document.');
  await assert.rejects(workspace.frame({ revision: workspace.revision, time_seconds: 2 }), /prepar|audio/i);
  // Removing the failed unrelated source must not reveal media retained from
  // the rolled-back partial transaction. A retry may reuse its valid cache.
  await install(project);
  await assert.rejects(workspace.frame({ revision: workspace.revision, time_seconds: 2 }), /prepar|audio/i);
  await workspace.save({ revision: workspace.revision, name: 'Before preparation' });
  const before = structuredClone(workspace.project), revision = workspace.revision;
  const prepared = await workspace.prepare(revision).catch(error => { throw new Error('Initial audio preparation failed', { cause: error }); });
  assert(prepared.session.revision > revision, 'A changed native authored document needs a new revision.');
  assert.equal(prepared.session.dirty, true);
  assert.equal(prepared.session.prepared, true);
  const path = workspace.project.instrument.scale_twist_path;
  const oldPath = before.instrument.scale_twist_path;
  assert.deepEqual(path.nodes.map(node => [node.id, node.time, node.scale_twist]), oldPath.nodes.map(node => [node.id, node.time, node.scale_twist]));
  assert.deepEqual(path.nodes[1].outgoing, oldPath.nodes[1].outgoing);
  assert.notDeepEqual(path.nodes[1].incoming.scale_twist, oldPath.nodes[1].incoming.scale_twist);
  assert.deepEqual(await workspace.engine.request({ op: 'document' }), workspace.project);
  assert.deepEqual(JSON.parse(await readFile(join(directory, '.recovery.json'), 'utf8')).project, workspace.project);
  await assert.rejects(workspace.frame({ revision, time_seconds: 2 }), /changed/);
  const frame = await workspace.frame({ revision: workspace.revision, time_seconds: 2.25 });
  const normalized = structuredClone(workspace.project), normalizedRevision = workspace.revision;
  await workspace.prepare(workspace.revision);
  assert.equal(workspace.revision, normalizedRevision);
  assert.deepEqual(workspace.project, normalized, 'Preparation has a stable normalized document.');

  await install(withLateFailure(normalized));
  const readyDocument = structuredClone(workspace.project), readyRevision = workspace.revision;
  const readyFrame = await workspace.frame({ revision: readyRevision, time_seconds: 2.25 });
  await assert.rejects(workspace.prepare(readyRevision), /ffprobe/);
  assert.equal(workspace.revision, readyRevision);
  assert.deepEqual(workspace.project, readyDocument);
  assert.deepEqual(await request({ op: 'document' }), readyDocument);
  assert.deepEqual(await workspace.frame({ revision: readyRevision, time_seconds: 2.25 }), readyFrame,
    'A later preparation failure preserves already prepared sources and their executed frame.');
  await install(normalized);
  await workspace.prepare(workspace.revision);
  await workspace.save({ revision: workspace.revision, name: 'Prepared sensitivity handles' });
  assert.deepEqual(JSON.parse(await readFile(join(directory, 'Prepared sensitivity handles.fractalsync'), 'utf8')), normalized);
  const output = JSON.parse(await readFile(await workspace.export('performance', { fps: 4 }), 'utf8'));
  assert.deepEqual(output.frames[9], frame);
  assert.deepEqual(output.project.instrument.scale_twist_path, normalized.instrument.scale_twist_path);
  await workspace.create({ title: 'Temporary project', duration_seconds: 1 });
  await workspace.openSaved('Prepared sensitivity handles').catch(error => { throw new Error('Opening saved audio choreography failed', { cause: error }); });
  assert.deepEqual(workspace.project, normalized, 'Opening does not reinterpret saved handles without their audio.');
  await workspace.prepare(workspace.revision).catch(error => { throw new Error('Repreparing saved audio choreography failed', { cause: error }); });
  assert.deepEqual(workspace.project, normalized, 'The same audio recipe must reproduce the saved coupled handles.');
  assert.deepEqual(await workspace.frame({ revision: workspace.revision, time_seconds: 2.25 }), frame);
});

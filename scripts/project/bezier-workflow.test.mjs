import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startServer } from './serve.mjs';

async function httpWorkspace(t) {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-bezier-http-'));
  const { server, origin } = await startServer({ directory, port: 0 });
  t.after(async () => { await new Promise(resolve => server.close(resolve)); await rm(directory, { recursive: true, force: true }); });
  const session = async () => (await fetch(`${origin}/api/session`)).json();
  const post = async (path, body, expectedStatus = 200) => {
    const response = await fetch(`${origin}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const result = await response.json();
    assert.equal(response.status, expectedStatus, JSON.stringify(result));
    return result;
  };
  const edit = async (authored_id, action, values = {}, expectedStatus = 200) => post('/api/bezier-authoring', { revision: (await session()).revision, authored_id, action, ...values }, expectedStatus);
  const install = async project => post('/api/update', { revision: (await session()).revision, project });
  return { directory, origin, session, post, edit, install };
}
const parameter = (project, id) => project.routing.parameters.find(value => value.id === id);
const near = (actual, expected) => assert(Math.abs(actual - expected) < 1e-10, `${actual} != ${expected}`);
const source = id => ({ id, label: id, port: { kind: 'control', semantic: 'normalized_level', unit: 'normalized_amplitude', bounds: { min: 0, max: 1 } }, clock: { kind: 'song_seconds' }, provenance: { kind: 'unknown' } });
const route = (id, source_id) => ({ id, label: id, source_id, parameter_id: 'camera.zoom', depth: { parameter_id: `${id}.depth`, label: 'Depth', unit: 'unitless', bounds: { min: -.9, max: 1 }, authored: { kind: 'constant', value: .2 } }, bypassed: false });
const preview = (duration, points = 9) => ({ start_seconds: 0, end_seconds: duration, points });

function tone(duration) {
  const sampleRate = 48000, frames = Math.round(sampleRate * duration);
  const wav = Buffer.alloc(44 + frames * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24); wav.writeUInt32LE(sampleRate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
  for (let i = 0; i < frames; i++) wav.writeInt16LE(Math.round(Math.sin(2 * Math.PI * 120 * i / sampleRate) * 4000), 44 + i * 2);
  return wav;
}

test('HTTP Bézier drafts match installed frames, saved files, reopened projects and performance export', async t => {
  const { directory, origin, session, post, edit, install } = await httpWorkspace(t);
  let current = await post('/api/new', { title: 'Bézier round trip', duration_seconds: 4 });
  const project = structuredClone(current.project);
  project.routing.sources.push(source('control'));
  project.source_bindings.push({ source_id: 'control', provider: { kind: 'authored', value: { kind: 'constant', value: .5 } } });
  project.routing.routes.push(route('control-zoom', 'control'));
  current = await install(project);
  const before = structuredClone(current);
  let draft = await edit('camera.zoom', 'convert', { clock: 'song_seconds', coordinate: 'natural_log', id_prefix: 'zoom-bezier', ...preview(4) });
  assert.equal(draft.authored.kind, 'bezier');
  assert.equal(draft.authored.bezier.coordinate, 'natural_log');
  assert.equal(draft.frames.length, 9);
  near(draft.nodes[0].physical_value, 1.35);
  assert.equal(draft.handles[0].time_seconds, 4 / 3);
  assert.deepEqual((await session()).project, before.project);
  assert.equal((await session()).revision, before.revision);
  current = await install(draft.project);
  draft = await edit('camera.zoom', 'move', { nodes: [{ id: 'zoom-bezier.1', time_seconds: 4, physical_value: 4 }], ...preview(4) });
  near(draft.authored.bezier.nodes[1].value, Math.log(4));
  current = await install(draft.project);
  const original = structuredClone(current);
  draft = await edit('camera.zoom', 'handle', { node_id: 'zoom-bezier.0', side: 'outgoing', time_seconds: 1.1, physical_value: 1.8, ...preview(4) });
  assert(draft.frames.some(frame => frame.parameter_stacks['camera.zoom'].layers.length === 1));
  assert.deepEqual((await session()).project, original.project);
  assert.equal((await session()).revision, original.revision);
  current = await install(draft.project);
  const installedTrace = await post('/api/trace', { revision: current.revision, ...preview(4) });
  assert.deepEqual(installedTrace.frames, draft.frames, 'Preview and committed samples use one native evaluator.');
  assert.deepEqual(parameter(current.project, 'camera.zoom').authored, draft.authored);
  const stale = await post('/api/bezier-authoring', { revision: original.revision, authored_id: 'camera.zoom', action: 'inspect' }, 400);
  assert.match(stale.error, /changed/i);
  await post('/api/update', { revision: original.revision, project: original.project }, 400);
  assert.deepEqual((await session()).project, current.project);

  await post('/api/save', { revision: current.revision, name: 'bezier-round-trip' });
  const saved = JSON.parse(await readFile(join(directory, 'bezier-round-trip.fractalsync'), 'utf8'));
  assert.deepEqual(saved, current.project);
  assert(saved.routing.parameters.find(value => value.id === 'camera.zoom').authored.bezier.nodes.every(node => !('velocity' in node) && !('acceleration' in node) && !('jerk' in node)));
  await post('/api/new', { title: 'Temporary', duration_seconds: 1 });
  current = await post('/api/open-saved', { name: 'bezier-round-trip.fractalsync' });
  assert.deepEqual(current.project, saved);
  assert.deepEqual((await post('/api/trace', { revision: current.revision, ...preview(4) })).frames, draft.frames);
  const response = await fetch(`${origin}/api/export?kind=performance&fps=2`);
  assert.equal(response.status, 200, await response.clone().text());
  const performance = await response.json();
  assert.deepEqual(performance.frames, draft.frames.slice(0, 8));
  assert.deepEqual(parameter(performance.project, 'camera.zoom').authored, draft.authored);
});

test('HTTP Bézier insertion and explicit legacy conversion preserve IDs while invalid edits preserve the active revision', async t => {
  const { session, post, edit, install } = await httpWorkspace(t);
  let current = await post('/api/new', { title: 'Bézier transactions', duration_seconds: 4 });
  let draft = await edit('camera.zoom', 'insert', { node_id: 'inserted-zoom', time_seconds: 2, physical_value: 2, ...preview(4) });
  assert.equal(draft.authored.bezier.coordinate, 'natural_log', 'Constant insertion chooses registry geometry.');
  assert.equal(draft.authored.bezier.nodes.length, 3);
  assert.equal(draft.nodes[1].id, 'inserted-zoom');
  near(draft.nodes[1].physical_value, 2);
  current = await install(draft.project);
  const incomingTime = draft.authored.bezier.nodes[1].incoming.time;
  draft = await edit('camera.zoom', 'handle', { node_id: 'inserted-zoom', side: 'outgoing', time_seconds: 2.8, physical_value: 2.1 });
  const smooth = draft.authored.bezier.nodes[1];
  assert.equal(smooth.incoming.time, incomingTime, 'Coupling preserves the opposite time reach.');
  near((smooth.incoming.value - smooth.value) / (smooth.incoming.time - smooth.time), (smooth.outgoing.value - smooth.value) / (smooth.outgoing.time - smooth.time));
  current = await install(draft.project);
  const initialCurve = parameter(current.project, 'camera.zoom').authored;
  draft = await edit('camera.zoom', 'convert', { clock: 'score_quarter_notes', coordinate: 'natural_log', id_prefix: 'unused' });
  assert.deepEqual(draft.authored.bezier.nodes.map(node => node.id), initialCurve.bezier.nodes.map(node => node.id));
  near(draft.authored.bezier.nodes[1].time, 4);
  near(draft.nodes[1].time_seconds, 2);
  near(draft.handles[0].time_seconds, initialCurve.bezier.nodes[0].outgoing.time);
  current = await install(draft.project);
  const before = structuredClone(current);
  for (const values of [
    { node_id: 'inserted-zoom', side: 'outgoing', time_seconds: 2, physical_value: 2 },
    { node_id: 'inserted-zoom', side: 'outgoing', time_seconds: 3, physical_value: -1 },
    { node_id: 'inserted-zoom', side: 'outgoing', time_seconds: 4.1, physical_value: 2 },
    { node_id: 'missing-node', side: 'outgoing', time_seconds: 3, physical_value: 2 },
    { node_id: 'inserted-zoom', side: 'outgoing', time_seconds: 3, physical_value: 2, jerk: 9 },
  ]) {
    await edit('camera.zoom', 'handle', values, 400);
    assert.deepEqual((await session()).project, before.project);
    assert.equal((await session()).revision, before.revision);
  }
  await edit('camera.zoom', 'delete', { node_ids: initialCurve.bezier.nodes.map(node => node.id) }, 400);
  assert.deepEqual((await session()).project, before.project);

  const legacy = structuredClone(current.project);
  const old = { kind: 'envelope', interpolation: 'septic', keys: [{ id: 'legacy-bright-start', time: 0, value: .3 }, { id: 'legacy-bright-end', time: 4, value: .7 }] };
  parameter(legacy, 'color.brightness').authored = old;
  current = await install(legacy);
  assert.deepEqual((await edit('color.brightness', 'inspect')).authored, old);
  await edit('color.brightness', 'handle', { node_id: 'legacy-bright-start', side: 'outgoing', time_seconds: 1, physical_value: .4 }, 400);
  assert.deepEqual(parameter((await session()).project, 'color.brightness').authored, old);
  draft = await edit('color.brightness', 'convert', { clock: 'song_seconds', coordinate: 'linear', id_prefix: 'unused' });
  assert.deepEqual(draft.authored.bezier.nodes.map(node => node.id), old.keys.map(node => node.id));
  assert.deepEqual(parameter((await session()).project, 'color.brightness').authored, old);
  current = await install(draft.project);
  assert.equal(parameter(current.project, 'color.brightness').authored.kind, 'bezier');
});

test('HTTP DSP Bézier drafts enforce supplied bounds and static settings without using stale prepared RMS', async t => {
  const { origin, session, post, edit, install } = await httpWorkspace(t);
  let current = await post('/api/new', { title: 'DSP Bézier isolation', duration_seconds: .5 });
  if (!current.capabilities.audio_decode) return t.skip('FFmpeg/ffprobe are not installed');
  const uploaded = await fetch(`${origin}/api/assets`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': 'bezier-tone.wav' }, body: tone(.5) });
  assert.equal(uploaded.status, 200);
  const { asset } = await uploaded.json();
  const project = structuredClone(current.project);
  project.assets.push(asset);
  project.routing.sources.push(source('low-rms'));
  project.source_bindings.push({ source_id: 'low-rms', provider: { kind: 'audio_rms', asset_id: asset.id, band: 'low', low_hz: 180, high_hz: 1600, rms_window_seconds: .045, normalization_gain: 1 } });
  project.routing.routes.push(route('rms-zoom', 'low-rms'));
  current = await install(project);
  const cutoffId = 'low-rms.dsp.low_hz', gainId = 'low-rms.dsp.normalization_gain';
  let draft = await edit(cutoffId, 'convert', { clock: 'song_seconds', coordinate: 'natural_log', id_prefix: 'cutoff', bounds: { min: 80, max: 400 }, ...preview(.5, 5) });
  assert.deepEqual(draft.project.source_bindings[0].provider.automation.low_hz.bounds, { min: 80, max: 400 });
  assert(draft.frames.every(frame => frame.ready === false && Number.isFinite(frame.authored[cutoffId])));
  assert.deepEqual((await session()).project, current.project);
  current = await install(draft.project);
  const staticEdit = await edit('low-rms.dsp.rms_window_seconds', 'convert', { clock: 'song_seconds', coordinate: 'linear', id_prefix: 'invalid-window', bounds: { min: .005, max: .2 } }, 400);
  assert.match(staticEdit.error, /static|eligible|automation|automatable/i);
  const cutoff = parameter(current.project, cutoffId);
  assert.equal(cutoff, undefined, 'DSP automation belongs to its source, not the renderer parameter list.');
  await edit(cutoffId, 'move', { nodes: [{ id: 'cutoff.1', time_seconds: .5, physical_value: 500 }], bounds: { min: 80, max: 400 } }, 400);
  await edit(cutoffId, 'convert', { clock: 'song_seconds', coordinate: 'natural_log', id_prefix: 'unused', bounds: { min: 80, max: 1800 } }, 400);
  assert.deepEqual((await session()).project, current.project);
  draft = await edit(gainId, 'convert', { clock: 'song_seconds', coordinate: 'linear', id_prefix: 'gain', bounds: { min: 0, max: 4 } });
  current = await install(draft.project);
  const prepared = await post('/api/prepare', { revision: current.revision });
  assert.equal(prepared.session.prepared, true);
  const beforeFrame = await post('/api/frame', { revision: current.revision, time_seconds: .25 });
  assert(beforeFrame.parameters['camera.zoom'] > 1.35);

  // Renderer-only drafts reuse unchanged source analysis, while a changed DSP
  // recipe has no valid prepared signal until that candidate is installed/prepared.
  const rendererDraft = await edit('color.brightness', 'convert', { clock: 'song_seconds', coordinate: 'linear', id_prefix: 'brightness', ...preview(.5, 5) });
  assert(rendererDraft.frames.every(frame => frame.ready !== false));
  assert.deepEqual(rendererDraft.frames[2].sources, beforeFrame.sources);
  draft = await edit(gainId, 'move', { nodes: [{ id: 'gain.1', time_seconds: .5, physical_value: 2 }], bounds: { min: 0, max: 4 }, ...preview(.5, 5) });
  assert(draft.frames.every(frame => frame.ready === false));
  assert(draft.frames.some(frame => frame.authored[gainId] > 1));
  assert(draft.frames.every(frame => Object.keys(frame.sources).length === 0 && Object.keys(frame.parameters).length === 0));
  assert.deepEqual(await post('/api/frame', { revision: current.revision, time_seconds: .25 }), beforeFrame, 'Uninstalled DSP drafts must leave installed prepared analysis intact.');
  assert.deepEqual((await session()).project, current.project);
  current = await install(draft.project);
  assert.equal(current.prepared, false);
  await post('/api/frame', { revision: current.revision, time_seconds: .25 }, 400);
  const rebuilt = await post('/api/prepare', { revision: current.revision });
  assert.equal(rebuilt.session.prepared, true);
  assert.equal(rebuilt.sources[0].cache_hit, false);
  const afterFrame = await post('/api/frame', { revision: current.revision, time_seconds: .25 });
  assert(afterFrame.parameters['camera.zoom'] > beforeFrame.parameters['camera.zoom']);
  near(afterFrame.authored[gainId], draft.frames[2].authored[gainId]);
});

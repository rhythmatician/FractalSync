import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { startServer } from './serve.mjs';

test('HTTP rhythm sources retain semantic criteria through preparation, routing, cache replay and export', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-rhythm-http-'));
  const { server, origin } = await startServer({ directory, port: 0 });
  t.after(async () => {
    await new Promise(resolve => server.close(resolve));
    await rm(directory, { recursive: true, force: true });
  });
  const post = async (path, body, status = 200) => {
    const response = await fetch(`${origin}${path}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const result = await response.json();
    assert.equal(response.status, status, JSON.stringify(result));
    return result;
  };
  let session = await post('/api/new', { title: 'Observed rhythm HTTP fixture', duration_seconds: 12 });
  assert.equal(session.capabilities.audio_decode, true, 'this integration requires ffmpeg and ffprobe');

  // Test media only. Decode, observation, selection and reconstruction all run
  // through the same native provider used by the GUI.
  const rate = 48000, count = rate * 12;
  const wav = Buffer.alloc(44 + count * 2);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(count * 2, 40);
  for (let n = 0; n < count; n++) {
    const time = n / rate;
    const sample = (0.3 + 0.15 * Math.cos(2 * Math.PI * 3 * time)) * Math.cos(2 * Math.PI * 1500 * time);
    wav.writeInt16LE(Math.round(sample * 32767), 44 + n * 2);
  }
  const uploaded = await fetch(`${origin}/api/assets`, {
    method: 'POST', headers: { 'Content-Type': 'audio/wav', 'X-Filename': 'rhythm-fixture.wav' }, body: wav,
  });
  assert.equal(uploaded.status, 200);
  const { asset } = await uploaded.json();
  const sourceId = 'music.rhythm', routeId = 'rhythm.zoom';
  const candidate = structuredClone(session.project);
  candidate.assets.push(asset);
  candidate.routing.sources.push({
    id: sourceId, label: 'Observed rhythm',
    port: { kind: 'control', semantic: 'normalized_level', unit: 'normalized_amplitude', bounds: { min: 0, max: 1 } },
    clock: { kind: 'song_seconds' }, provenance: { kind: 'unknown' },
  });
  candidate.source_bindings.push({ source_id: sourceId, provider: {
    kind: 'audio_rhythm', asset_id: asset.id,
    config: {
      selector: { source_id: 'canonical.temporal-modes', min_hz: 2.7, max_hz: 3.3, min_confidence: 0.2 },
      projection: 'normalized_cosine', smoothing_time_constant_seconds: 1024 / 48000 / 4,
    },
  } });
  session = await post('/api/update', { project: candidate, revision: session.revision });
  assert.equal(session.prepared, false);
  const prepared = await post('/api/prepare', { revision: session.revision });
  session = prepared.session;
  assert.equal(session.prepared, true);
  assert.equal(prepared.sources.length, 1);
  assert.equal(prepared.sources[0].source_id, sourceId);
  assert.equal(prepared.sources[0].cache_hit, false);
  const trace = await post('/api/trace', { revision: session.revision, start_seconds: 3, end_seconds: 11, points: 49 });
  const observed = trace.frames.find(frame => {
    const evidence = frame.source_diagnostics[sourceId];
    return ['acquired', 'tracking', 'reacquired'].includes(evidence?.selection?.status) && evidence.value > 0.05 && !evidence.ended;
  });
  assert(observed, 'the deterministic AM fixture must produce a usable observed rhythm');
  const observation = observed.source_diagnostics[sourceId];
  assert(observation.available.sample_index >= observation.observation.sample_index);
  assert(observation.available.sample_index / observation.available.sample_rate_hz <= observed.time_seconds);
  const initial = await post('/api/frame', { revision: session.revision, time_seconds: 0 });
  assert.equal(initial.source_diagnostics[sourceId].selection, null);
  assert.equal(initial.sources[sourceId].status, 'silent');

  const edit = async change => {
    const document = structuredClone(session.project);
    change(document);
    session = await post('/api/update', { revision: session.revision, project: document });
    return session;
  };
  await edit(document => document.routing.routes.push({
    id: routeId, label: 'Rhythm zoom', source_id: sourceId, parameter_id: 'camera.zoom',
    depth: { parameter_id: `${routeId}.depth`, label: 'Depth', unit: 'unitless', bounds: { min: -0.9, max: 1 }, authored: { kind: 'constant', value: 0 } },
    bypassed: false,
  }));
  assert.equal(session.prepared, true, 'adding a route retains the prepared source');
  await edit(document => { document.routing.routes[0].depth.authored.value = 0.25; });
  assert.equal(session.prepared, true, 'route depth changes retain the prepared source');
  const routed = await post('/api/frame', { revision: session.revision, time_seconds: observed.time_seconds });
  const layer = routed.parameter_stacks['camera.zoom'].layers.find(layer => layer.route_id === routeId);
  assert.notEqual(layer.after, layer.before);
  await edit(document => { document.routing.routes[0].bypassed = true; });
  assert.equal(session.prepared, true, 'bypass retains the prepared source');
  await edit(document => { document.routing.routes[0].bypassed = false; });

  await edit(document => { document.source_bindings[0].provider.config.selector.source_id = 'canonical.recent-temporal-modes'; });
  assert.equal(session.prepared, false, 'a different evidence profile cannot reuse the legacy preparation');
  await edit(document => { document.source_bindings[0].provider.config.selector.max_hz = 3.4; });
  assert.equal(session.prepared, false, 'selector criteria are part of the audio identity');
  const unavailable = await post('/api/frame', { revision: session.revision, time_seconds: observed.time_seconds }, 400);
  assert.match(unavailable.error, /prepared|unavailable|audio|source/i);
  await edit(document => { document.source_bindings[0].provider.config.smoothing_time_constant_seconds = 0.008; });
  const changed = await post('/api/prepare', { revision: session.revision });
  session = changed.session;
  assert.equal(changed.sources[0].cache_hit, false);
  const semanticProvider = session.project.source_bindings[0].provider;
  assert.equal(semanticProvider.config.selector.source_id, 'canonical.recent-temporal-modes');
  assert.equal(JSON.stringify(semanticProvider).includes('mode_id'), false);
  // A long recording's prepared evidence can exceed the document size cap.
  // Preserve real validated evidence, adding only legal JSON whitespace to
  // exercise the separate native and host cache limits without long audio.
  const cacheDirectory = join(directory, '.cache');
  const matchingCaches = [];
  for (const name of await readdir(cacheDirectory)) {
    if (!name.endsWith('.json')) continue;
    const path = join(cacheDirectory, name);
    const bytes = await readFile(path);
    const cache = JSON.parse(bytes.toString('utf8'));
    if (isDeepStrictEqual(cache.audio.config, semanticProvider.config)) matchingCaches.push({ path, bytes });
  }
  assert.equal(matchingCaches.length, 1, 'only pad the cache for the current rhythm configuration');
  const { path: cachePath, bytes: cacheBytes } = matchingCaches[0];
  const paddedCacheBytes = 17 * 1024 * 1024;
  assert(cacheBytes.length < paddedCacheBytes);
  await writeFile(cachePath, Buffer.concat([cacheBytes, Buffer.alloc(paddedCacheBytes - cacheBytes.length, 0x20)]));
  assert.equal((await stat(cachePath)).size, paddedCacheBytes);
  const saved = await post('/api/save', { revision: session.revision, name: 'rhythm.fractalsync' });
  assert.equal(saved.file_name, 'rhythm.fractalsync');
  const document = JSON.parse(await readFile(join(directory, 'rhythm.fractalsync'), 'utf8'));
  assert.deepEqual(document.source_bindings[0].provider, semanticProvider);
  session = await post('/api/open-saved', { name: 'rhythm.fractalsync' });
  assert.equal(session.prepared, false);
  const replayed = await post('/api/prepare', { revision: session.revision });
  session = replayed.session;
  assert.equal(replayed.sources[0].cache_hit, true, 'reopening reuses a native-validated cache larger than the document limit');
  assert.equal((await stat(cachePath)).size, paddedCacheBytes, 'a cache hit must not replace the prepared file with a new analysis');
  assert.deepEqual(session.project.source_bindings[0].provider, semanticProvider);
  const preview = await post('/api/frame', { revision: session.revision, time_seconds: 4 });
  const exported = await fetch(`${origin}/api/export?kind=performance&fps=10`);
  assert.equal(exported.status, 200);
  const performance = await exported.json();
  assert.deepEqual(performance.frames.find(frame => frame.time_seconds === 4), preview, 'preview and performance export carry identical native diagnostics and output');

  const original = await readFile(join(directory, asset.location));
  original[original.length - 1] ^= 1;
  await writeFile(join(directory, asset.location), original);
  const tampered = await post('/api/prepare', { revision: session.revision }, 400);
  assert.match(tampered.error, /match|changed|hash|identity/i, 'the prepared fast path must still authenticate rhythmic source media');
});

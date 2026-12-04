import { createProjectRenderer } from './render.mjs';
import { createPreviewSampler, readPreviewClock } from './editor-playback.mjs';
import { renderTransportEditor } from './editor-transport.mjs';
import { createLandmarkEditor } from './editor-landmark.mjs';
import { renderBezierInspector, renderSplineInspector } from './editor-spline.mjs';
import { createMapPreview, mapAxis, mapHandleKey, mapLayerColor, renderMapHandles, renderMapStack, stackAreaPath } from './editor-map.mjs';

const $ = selector => document.querySelector(selector);
const svgNS = 'http://www.w3.org/2000/svg';
const permeabilityId = 'map.shore_permeability';
const isAudioProvider = provider => ['audio_rms', 'audio_rhythm'].includes(provider?.kind);
const exportMode = new URLSearchParams(location.search).has('export');
const clone = value => structuredClone(value);
const uid = prefix => `${prefix}.${crypto.randomUUID()}`;
const number = value => Number.isFinite(value) ? Number(value.toPrecision(6)).toString() : '—';
const timeLabel = time => `${Math.floor(time / 60)}:${(time % 60).toFixed(2).padStart(5, '0')}`;
const el = (tag, props = {}, children = []) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'text') node.textContent = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key in node && key !== 'list') node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
};
const svgEl = (tag, props = {}, text = '') => {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  return node;
};
const field = (caption, input, hint) => el('label', {}, [el('span', { text: caption }), input, ...(hint ? [el('span', { className: 'hint', text: hint })] : [])]);
const numericInput = (value, onChange, options = {}) => el('input', { type: 'number', step: 'any', value, ...options, onChange: event => onChange(Number(event.target.value)) });
const selectInput = (options, value, onChange, attrs = {}) => el('select', { value, ...attrs, onChange: event => onChange(event.target.value) }, options.map(([v, text]) => el('option', { value: v, text, selected: v === value })));

let session;
let selection = { kind: 'parameter', id: 'camera.zoom' };
let selectedKeys = new Set();
let playhead = 0;
let busy = false;
let playing = false;
let playbackClock = null;
let playbackStart = 0;
let starting = false;
let traceRequest = 0;
let lastFrame = null;
let traceFrames = [];
let projectedNodes = [];
let projectedHandles = [];
let mapPreviewRequest = 0;
let renderer = null;
let drag = null;
let undoStack = [];
let redoStack = [];
let saving = false;
let preparing = false;
let startupRecovery = false;
let activeAudioId = null;
let viewStart = 0;
let viewEnd = 60;
let mapPreview;
let legacySplineOpen = false;
let landmarkEditor;

function errorMessage(error) { return error instanceof Error ? error.message : String(error); }
function showError(error) { $('#error-message').textContent = errorMessage(error); $('#error').hidden = false; }
function clearError() { $('#error').hidden = true; }
function status(text) { $('#status').textContent = text; }
function setBusy(value, message) {
  busy = value;
  if (value) landmarkEditor?.clearSelection();
  landmarkEditor?.sync();
  $('#workspace').setAttribute('aria-busy', String(value));
  for (const selector of ['#new-project', '#open-project', '#save-project', '#save-as', '#export']) $(selector).disabled = value;
  for (const button of document.querySelectorAll('dialog button[type=submit]')) button.disabled = value;
  if (message) status(message);
  updateHistory();
  updateAudioDurationAction();
}
async function request(path, data, extra = {}) {
  const options = { ...extra };
  if (data !== undefined) {
    options.method = options.method ?? 'POST';
    options.headers = { 'Content-Type': 'application/json', ...options.headers };
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    const text = await response.text();
    try { throw new Error(JSON.parse(text).error ?? text); } catch (error) { if (error instanceof SyntaxError) throw new Error(text || `Request failed (${response.status}).`); throw error; }
  }
  return response.json();
}
function project() { return session.project; }
function binding(id, p = project()) { return p.source_bindings.find(item => item.source_id === id); }
function descriptor(id) { return session.registry?.find(item => item.id === id); }
function scaleTwistMode(p = project()) { return !!p.instrument.scale_twist_path; }
function mapPath(p = project()) { return p.instrument.scale_twist_path ?? p.instrument.c_path; }
function mapLaneIds(p = project()) { return scaleTwistMode(p) ? ['julia.scale', 'julia.twist'] : ['julia.seed_real', 'julia.seed_imag']; }
function defaultSelection(p) { return { kind: 'parameter', id: mapPath(p) ? mapLaneIds(p)[0] : p.routing.parameters[0]?.id }; }
function permeabilityParameter(p = project()) { return p.routing.parameters.find(parameter => parameter.id === permeabilityId); }
function sensitivityGeometry(p = project()) { return !!mapPath(p)?.geometry?.sensitivity_metric; }
function mapCoordinates(point, spectral = scaleTwistMode()) { return spectral ? point?.scale_twist : point?.c; }
function mapHasControls(path) { return ['map-path/3', 'scale-twist-map-path/1'].includes(path?.version); }
function mapFrame(frame, item = selected()) { return item?.spectral ? frame?.scale_twist_projection : frame?.c_projection; }
function mapPreviewCandidate(draft) {
  return draft.scale_twist_path ? { scale_twist_path: draft.scale_twist_path } : draft.c_path ? { c_path: draft.c_path } : {};
}
function mapCoordinateLabel(axis) { return scaleTwistMode() ? axis === 0 ? 'Scale' : 'Twist' : axis === 0 ? 'Real' : 'Imaginary'; }
function mapIsConstant(path) {
  if (path.nodes.length !== 1) return false;
  const node = path.nodes[0];
  return Object.values(node.jets ?? {}).every(vector => vector.every(value => value === 0)) && ['incoming', 'outgoing'].every(side => !node[side] || mapCoordinates(node[side], !!node.scale_twist).every((value, axis) => value === mapCoordinates(node, !!node.scale_twist)[axis]));
}
function mapSelection(p = project()) { return selection.kind === 'parameter' && mapLaneIds(p).includes(selection.id) && !!mapPath(p); }
function mapAxisName(axis = mapAxis(selection.id)) { return scaleTwistMode() ? axis === 0 ? 'scale' : 'twist' : axis === 0 ? 'real' : 'imag'; }
function destinationLabel(id) { return descriptor(id)?.label ?? project().routing.parameters.find(item => item.id === id)?.label ?? id; }
function dspBounds(provider, key, entry) {
  if (provider.automation?.[key]) return provider.automation[key].bounds;
  if (!entry.automation_eligible) return entry.bounds;
  const value = provider[key];
  const bounds = { min: Math.min(value, entry.preferred_bounds.min), max: Math.max(value, entry.preferred_bounds.max) };
  if (key === 'low_hz') {
    const high = provider.automation?.high_hz?.bounds.min ?? provider.high_hz;
    if (bounds.max >= high) bounds.max = value + (high - value) / 2;
  }
  if (key === 'high_hz') {
    const low = provider.automation?.low_hz?.bounds.max ?? provider.low_hz;
    if (bounds.min <= low) bounds.min = low + (value - low) / 2;
  }
  return bounds;
}
function selected(p = project()) {
  if (selection.kind === 'parameter') {
    if (mapSelection(p)) {
      const entry = descriptor(selection.id), path = mapPath(p);
      return { owner: entry, descriptor: entry, map: true, spectral: scaleTwistMode(p), axis: mapAxis(selection.id), path, authored: { kind: 'map_path', path }, bounds: entry.bounds, label: entry.label, unit: entry.unit, coordinate: 'linear', authoredId: entry.id, editable: true, kindLabel: 'MAP PATH' };
    }
    const value = p.routing.parameters.find(item => item.id === selection.id);
    return value && { owner: value, authored: value.authored, bounds: value.bounds, label: value.label, unit: value.unit, descriptor: descriptor(value.id), coordinate: value.edit_coordinate, authoredId: value.id, editable: value.authored_editable !== false, legacyMap: mapAxis(value.id) !== null, kindLabel: mapAxis(value.id) !== null ? 'LEGACY CARTESIAN' : 'PARAMETER' };
  }
  if (selection.kind === 'route') {
    const route = p.routing.routes.find(item => item.id === selection.id);
    return route && { owner: route.depth, route, authored: route.depth.authored, bounds: route.depth.bounds, label: route.label, unit: route.depth.unit, coordinate: 'linear', authoredId: route.depth.parameter_id, editable: route.edit_policy?.depth_editable !== false, kindLabel: 'ROUTE DEPTH' };
  }
  if (selection.kind === 'dsp') {
    const entry = descriptor(selection.id);
    const sourceBinding = entry && binding(entry.owner, p);
    if (!sourceBinding || sourceBinding.provider.kind !== 'audio_rms') return null;
    const key = entry.target.setting, provider = sourceBinding.provider;
    const authored = provider.automation?.[key]?.authored ?? { kind: 'constant', value: provider[key] };
    return { owner: entry, authored, bounds: dspBounds(provider, key, entry), label: entry.label, unit: entry.unit, descriptor: entry, coordinate: entry.edit_coordinate, authoredId: entry.id, editable: true, kindLabel: 'DSP CONTROL', sourceBinding, dspKey: key };
  }
  const source = p.routing.sources.find(item => item.id === selection.id);
  const sourceBinding = binding(selection.id, p);
  return source && sourceBinding && { owner: sourceBinding.provider, source, sourceBinding, authored: sourceBinding.provider.kind === 'authored' ? sourceBinding.provider.value : null, bounds: source.port.bounds, label: source.label, unit: source.port.unit, coordinate: 'linear', authoredId: source.id, editable: true, kindLabel: 'SOURCE' };
}
function setAuthored(p, value) {
  const item = selected(p);
  if (!item) throw new Error('The selected item no longer exists.');
  if (selection.kind === 'dsp') {
    const provider = item.sourceBinding.provider;
    if (value.kind === 'constant') {
      provider[item.dspKey] = value.value;
      if (provider.automation) { delete provider.automation[item.dspKey]; if (!Object.keys(provider.automation).length) delete provider.automation; }
    } else {
      provider.automation ??= {};
      provider.automation[item.dspKey] = { bounds: item.bounds, authored: value };
    }
  } else if (selection.kind === 'source') item.sourceBinding.provider.value = value;
  else item.owner.authored = value;
}
function sourceSample(value) {
  if (Number.isFinite(value)) return value;
  if (value?.status === 'valid') return value.value;
  if (value?.status === 'silent') return 0;
  return undefined;
}
function authoredAt(frame, item = selected()) {
  if (!item) return undefined;
  if (item.map) return mapFrame(frame, item)?.authored?.[item.axis] ?? frame?.authored?.[item.authoredId] ?? (mapIsConstant(item.path) ? mapCoordinates(item.path.nodes[0], item.spectral)[item.axis] : undefined);
  if (Number.isFinite(frame?.authored?.[item.authoredId])) return frame.authored[item.authoredId];
  if (selection.kind === 'source') return sourceSample(frame?.sources?.[item.authoredId]);
  if (item.authored?.kind === 'constant') return item.authored.value;
  return undefined;
}
function selectedResolved(frame, item = selected()) {
  if (!item) return undefined;
  if (item.map) return mapFrame(frame, item)?.resolved?.[item.axis];
  if (selection.kind === 'parameter') return frame?.parameters?.[item.owner.id];
  if (selection.kind === 'source') return sourceSample(frame?.sources?.[item.source.id]);
  return undefined;
}
function rememberWorkspace(p) {
  p.workspace = { ...p.workspace, selected: selection, timeline: { start_seconds: viewStart, end_seconds: viewEnd }, audio_asset_id: activeAudioId };
}
function setPlayIcon(active) {
  const icon = svgEl('svg', { width: 13, height: 13, viewBox: '0 0 16 16', 'aria-hidden': true });
  icon.append(svgEl('path', { fill: 'currentColor', d: active ? 'M3 2h4v12H3zm6 0h4v12H9z' : 'M4 2l10 6-10 6z' }));
  $('#play').replaceChildren(icon);
}
function pause({ capture = true } = {}) {
  // Preserve the actual song position, not the last rendered sample.
  if (capture && playing && playbackClock && session) {
    try { playhead = readPreviewClock(playbackClock, performance.now(), $('#audio'), project().duration_seconds).time; }
    catch { /* Keep the last valid transport position. */ }
  }
  playbackStart++;
  starting = false;
  playing = false;
  playbackClock = null;
  previewSampler.invalidate();
  $('#audio').pause();
  setPlayIcon(false);
  $('#play').classList.remove('playing');
  $('#play').setAttribute('aria-label', 'Play');
  if (session) updateTransport();
}
async function accept(next, message, { reset = false } = {}) {
  if (!next?.project) throw new Error('The server returned an invalid project session.');
  if (session) startupRecovery = false;
  if (reset || next.revision !== session?.revision) landmarkEditor?.clearSelection();
  if (next.revision !== session?.revision) { pause(); lastFrame = null; $('#preview-sample-time').textContent = '—'; delete $('#preview').dataset.sampleTime; delete $('#preview').dataset.revision; traceFrames = []; projectedNodes = []; projectedHandles = []; mapPreviewRequest++; mapPreview.pending(); }
  session = next;
  if (!next.recovery_available) startupRecovery = false;
  if (reset) {
    mapPreview.hide(true);
    playhead = 0; lastFrame = null; traceFrames = []; selectedKeys.clear();
    undoStack = []; redoStack = [];
    selection = next.project.workspace?.selected ?? defaultSelection(next.project);
    const timeline = next.project.workspace?.timeline;
    viewStart = Number.isFinite(timeline?.start_seconds) ? Math.max(0, timeline.start_seconds) : 0;
    viewEnd = Number.isFinite(timeline?.end_seconds) ? Math.min(next.project.duration_seconds, timeline.end_seconds) : next.project.duration_seconds;
    if (viewEnd <= viewStart) { viewStart = 0; viewEnd = next.project.duration_seconds; }
    activeAudioId = next.project.workspace?.audio_asset_id ?? next.project.assets[0]?.id ?? null;
  }
  if (!selected()) selection = defaultSelection(next.project);
  playhead = Math.min(playhead, next.project.duration_seconds);
  viewEnd = Math.min(viewEnd, next.project.duration_seconds);
  if (viewEnd <= viewStart) { viewStart = 0; viewEnd = next.project.duration_seconds; }
  render();
  clearError();
  if (next.warning) showError(next.warning);
  if (message) status(message);
  void loadTrace();
  void refreshFrame();
}
async function transact(change, message = 'Project updated', { history = true } = {}) {
  if (!session || busy || drag) return false;
  pause();
  const previous = clone(project());
  const candidate = clone(project());
  try {
    setBusy(true, 'Validating changes…');
    await change(candidate); rememberWorkspace(candidate);
    const next = await request('/api/update', { project: candidate, revision: session.revision });
    if (history) { undoStack.push(previous); if (undoStack.length > 80) undoStack.shift(); redoStack = []; }
    await accept(next, message);
    return true;
  } catch (error) { showError(error); status('Change was not applied'); render(); return false; }
  finally { setBusy(false); }
}
function updateHistory() {
  $('#undo').disabled = busy || !undoStack.length;
  $('#redo').disabled = busy || !redoStack.length;
}
async function travelHistory(from, to) {
  if (busy || !from.length) return;
  pause();
  setBusy(true, 'Restoring edit…');
  try {
    const candidate = clone(from[from.length - 1]);
    rememberWorkspace(candidate);
    const next = await request('/api/update', { project: candidate, revision: session.revision });
    from.pop(); to.push(clone(project()));
    await accept(next, 'Edit restored');
  } catch (error) { showError(error); }
  finally { setBusy(false); }
}
function choose(kind, id) {
  if (busy || drag) return;
  const sameMap = kind === 'parameter' && selection.kind === 'parameter' && mapLaneIds().includes(id) && mapLaneIds().includes(selection.id) && !!mapPath();
  selection = { kind, id }; if (!sameMap) { selectedKeys.clear(); mapPreview.hide(true); }
  projectedNodes = []; projectedHandles = []; mapPreviewRequest++;
  if (lastFrame) renderer?.draw(lastFrame, project());
  renderSources(); renderLanes(); renderRoutes(); renderInspector(); renderTimeline();
  void loadTrace();
}
function optionList(values) { return values.map(([value, text]) => el('option', { value, text })); }
function empty(text) { return el('p', { className: 'empty-state', text }); }

function render() {
  const p = project();
  document.title = `${session.dirty ? '• ' : ''}${p.title} · FractalSync`;
  $('.footer-version').textContent = `FractalSync project / ${p.version}`;
  $('#project-title').value = p.title;
  $('#duration').value = p.duration_seconds;
  $('#time').max = p.duration_seconds;
  $('#scrub').max = p.duration_seconds;
  $('#duration-display').textContent = timeLabel(p.duration_seconds).replace(/\.00$/, '');
  $('#file-label').textContent = session.file_name ? 'PROJECT' : 'UNSAVED';
  $('#recover-project').hidden = !startupRecovery;
  $('#file-label').title = session.file_name ?? 'This project has not been saved';
  $('#save-state').textContent = session.dirty ? 'Unsaved changes' : session.file_name ? `Saved · ${session.file_name}` : 'Not saved to this workspace';
  $('#dirty-indicator').classList.toggle('dirty', !!session.dirty);
  $('#document-stats').textContent = `${p.routing.parameters.length} parameters · ${p.routing.sources.length} sources · ${p.routing.routes.length} routes`;
  $('#instrument-hint').textContent = scaleTwistMode(p)
    ? sensitivityGeometry(p)
      ? 'Scale and Twist shape one shared path in the sensitivity geometry. Shape its nodes and handles, then frame a tracked subject in the Julia preview.'
      : 'Scale and Twist shape one shared Map Surface path. This saved project retains its original geometry.'
    : mapPath(p) ? 'Legacy Map coordinates retain Real / Imaginary authoring and local Scale / Turn signal depths.'
      : 'Legacy Cartesian automation retains its original Real and Imaginary curves.';
  $('#seed-real').textContent = scaleTwistMode(p) ? 'Edit Scale' : 'Edit c · real';
  $('#seed-imag').textContent = scaleTwistMode(p) ? 'Edit Twist' : 'Edit c · imaginary';
  $('#shore-permeability').hidden = !permeabilityParameter(p);
  $('#permeability-readout').hidden = !permeabilityParameter(p);
  $('#adopt-sensitivity').hidden = !mapPath(p) || !!permeabilityParameter(p);
  $('#adopt-sensitivity-hint').hidden = !mapPath(p) || !!permeabilityParameter(p);
  $('#shore-permeability-value').textContent = number(lastFrame?.parameters?.[permeabilityId]);
  $('#path-geometry').textContent = sensitivityGeometry(p)
    ? permeabilityParameter(p) ? 'Sensitivity geometry' : 'Sensitivity geometry · fixed permeability'
    : mapPath(p) ? 'Legacy Shore geometry' : 'Legacy Cartesian curves';
  if (session.capabilities?.video_export && !$('#export').querySelector('[value=video]')) $('#export').append(el('option', { value: 'video', text: 'Video · MP4' }));
  $('#import-audio').disabled = session.capabilities?.audio_decode === false;
  renderTransportEditor($('#reference-transport'), { project: p, transact, el, field, numericInput, selectInput });
  renderAssets(); renderSources(); renderMarkers(); renderLanes(); renderRoutes(); renderInspector(); renderTimeline(); updateTransport(); updateHistory();
  landmarkEditor?.renderEvents();
}
function assetStatus(id) { return session.assets?.find(item => item.id === id)?.status ?? 'available'; }
function updateAudioDurationAction() {
  const audio = $('#audio'), button = $('#extend-to-audio');
  const duration = audio.readyState >= 1 && Number.isFinite(audio.duration) ? Math.ceil(audio.duration * 10) / 10 : null;
  const canExtend = duration !== null && duration <= 86400 && session && duration > project().duration_seconds;
  button.disabled = busy || !canExtend;
  button.title = duration === null ? 'Audio duration is unavailable' : canExtend ? `Extend the song to ${duration} seconds` : 'The recording does not extend beyond the song, or exceeds the maximum duration';
}
function renderAssets() {
  const assets = project().assets;
  const container = $('#audio-assets'); container.replaceChildren();
  if (!assets.length) container.append(empty('No audio imported'));
  for (const asset of assets) {
    const state = assetStatus(asset.id);
    const missing = ['missing', 'unresolved', 'mismatch'].includes(state);
    const row = el('div', { className: 'list-item' }, [
      el('div', { className: 'item-copy' }, [el('span', { className: 'item-label', text: asset.name }), el('span', { className: 'item-meta', text: `${(asset.byte_length / 1048576).toFixed(1)} MB` })]),
      el('span', { className: `asset-status${missing ? ' missing' : ''}`, text: missing ? 'Missing' : state }),
    ]);
    if (missing) row.append(el('button', { className: 'small', text: 'Relink', onClick: () => { $('#audio-file').dataset.assetId = asset.id; $('#audio-file').click(); } }));
    else if (assets.length > 1) row.append(el('button', { className: 'small', text: activeAudioId === asset.id ? 'Monitor' : 'Listen', disabled: activeAudioId === asset.id, onClick: () => { pause(); activeAudioId = asset.id; renderAssets(); status(`Monitoring ${asset.name}`); } }));
    container.append(row);
  }
  const audioSources = project().source_bindings.filter(item => isAudioProvider(item.provider));
  const requiredAssets = new Set(audioSources.map(item => item.provider.asset_id));
  const missingAudio = assets.some(asset => requiredAssets.has(asset.id) && ['missing', 'unresolved', 'mismatch'].includes(assetStatus(asset.id)));
  $('#prepare-audio').disabled = !audioSources.length || preparing || missingAudio;
  $('#prepare-audio').textContent = preparing ? 'Preparing audio…' : 'Prepare audio analysis';
  $('#audio-status').textContent = missingAudio ? 'Relink the missing audio used by a source before preparing analysis.' : audioSources.length ? session.prepared ? 'Audio analysis is ready.' : 'Prepare after adding or changing an audio source.' : assets.length ? 'Add an Audio RMS or observed rhythm source to use this recording as modulation.' : 'Import a song for playback. Add an audio source to drive controls from its recording.';
  if (!assets.some(asset => asset.id === activeAudioId)) activeAudioId = assets[0]?.id ?? null;
  const audio = $('#audio');
  const desired = activeAudioId && !['missing', 'unresolved', 'mismatch'].includes(assetStatus(activeAudioId)) ? `/api/media/${encodeURIComponent(activeAudioId)}` : '';
  if (audio.dataset.source !== desired) {
    pause(); audio.dataset.source = desired;
    if (desired) audio.src = desired;
    else { audio.removeAttribute('src'); audio.load(); }
  }
  updateAudioDurationAction();
}
function renderSources() {
  const container = $('#source-list'); container.replaceChildren();
  if (!project().routing.sources.length) container.append(empty('No sources yet'));
  for (const source of project().routing.sources) {
    const provider = binding(source.id)?.provider;
    const description = provider?.kind === 'audio_rhythm' ? `${number(provider.config.selector.min_hz)}–${number(provider.config.selector.max_hz)} Hz · observed rhythm` : provider?.kind === 'audio_rms' ? `${provider.band} band · RMS` : provider?.value?.kind === 'envelope' ? 'Authored envelope' : 'Authored control';
    container.append(el('button', { className: `list-item${selection.kind === 'source' && selection.id === source.id ? ' active' : ''}`, onClick: () => choose('source', source.id) }, [el('span', { className: 'item-symbol', text: isAudioProvider(provider) ? '≋' : '∿' }), el('span', { className: 'item-copy' }, [el('span', { className: 'item-label', text: source.label }), el('span', { className: 'item-meta', text: description })])]));
  }
}
function renderMarkers() {
  const container = $('#marker-list'); container.replaceChildren();
  if (!project().markers.length) container.append(empty('No markers'));
  for (const marker of [...project().markers].sort((a, b) => a.time_seconds - b.time_seconds)) {
    container.append(el('div', { className: 'marker-row' }, [
      el('button', { className: 'list-item', title: `Seek to ${marker.label}`, onClick: () => seek(marker.time_seconds) }, [el('span', { className: 'item-symbol', text: '◇' }), el('span', { className: 'item-copy' }, [el('span', { className: 'item-label', text: marker.label }), el('span', { className: 'item-meta', text: timeLabel(marker.time_seconds) })])]),
      el('button', { className: 'remove-marker', text: '×', title: `Remove ${marker.label}`, onClick: () => transact(p => { p.markers = p.markers.filter(item => item.id !== marker.id); }, 'Marker removed') }),
    ]));
  }
}
function renderLanes() {
  const container = $('#lane-list'); container.replaceChildren();
  const add = (kind, id, label, authored, extra = '') => container.append(el('button', { className: `lane-button ${extra}${selection.kind === kind && selection.id === id ? ' selected' : ''}`, 'data-lane-id': id, onClick: () => choose(kind, id), title: label }, [el('span', { className: 'lane-icon', text: ['envelope', 'spline', 'bezier', 'map_path'].includes(authored?.kind) ? '∿' : '━' }), document.createTextNode(label), el('span', { className: 'lane-sub', text: authored?.kind === 'map_path' ? `${mapIsConstant(authored.path) ? 'Constant' : `${authored.path.nodes.length} shared node${authored.path.nodes.length === 1 ? '' : 's'}`} · Map Surface` : authored?.kind === 'constant' ? `Constant · ${number(authored.value)}` : authored?.kind === 'envelope' ? `${authored.keys.length} nodes` : authored?.kind === 'spline' ? `${authored.spline.nodes.length} nodes · ${authored.spline.time_coordinate === 'score_quarter_notes' ? 'score' : 'seconds'}` : authored?.kind === 'bezier' ? authored.bezier.nodes.length + ' nodes · Bézier' : authored ? 'Authored expression' : 'Audio signal' })]));
  const group = text => container.append(el('div', { className: 'lane-group-title', text }));
  const addParameter = parameter => {
    add('parameter', parameter.id, parameter.label, parameter.authored);
    for (const route of project().routing.routes.filter(item => item.parameter_id === parameter.id)) add('route', route.id, route.label, route.depth.authored, 'route-lane');
  };
  if (mapPath()) {
    group('Julia path');
    for (const id of mapLaneIds()) add('parameter', id, descriptor(id).label, { kind: 'map_path', path: mapPath() }, 'map-lane');
  }
  const permeability = permeabilityParameter();
  if (permeability) addParameter(permeability);
  const driveRoutes = project().routing.routes.filter(route => ['map_drive', 'map_projection'].includes(descriptor(route.parameter_id)?.target.kind));
  if (driveRoutes.length) {
    group(scaleTwistMode() ? 'Scale / Twist drive depths' : 'c drive depths');
    for (const route of driveRoutes) add('route', route.id, `${destinationLabel(route.parameter_id)} · ${route.label}`, route.depth.authored, 'route-lane');
  }
  group(mapPath() ? 'Camera and color' : 'Parameters');
  for (const parameter of project().routing.parameters.filter(item => item.id !== permeabilityId)) addParameter(parameter);
  if (selection.kind === 'source' || selection.kind === 'dsp') { const item = selected(); if (item) add(selection.kind, selection.id, item.label, item.authored); }
}
function renderRoutes() {
  const container = $('#route-list'); container.replaceChildren();
  $('#routes-empty').hidden = !!project().routing.routes.length;
  for (const route of project().routing.routes) {
    const source = project().routing.sources.find(item => item.id === route.source_id);
    const authored = route.depth.authored;
    const depth = Number.isFinite(lastFrame?.authored?.[route.depth.parameter_id]) ? lastFrame.authored[route.depth.parameter_id] : authored.kind === 'constant' ? authored.value : undefined;
    const state = route.bypassed ? 'Bypassed' : depth === 0 ? 'Zero depth' : 'Configured';
    const row = el('tr', { className: selection.kind === 'route' && selection.id === route.id ? 'selected' : '', tabIndex: 0, onClick: () => choose('route', route.id), onKeydown: event => { if (event.key === 'Enter') choose('route', route.id); } }, [
      el('td', {}, [document.createTextNode(source?.label ?? route.source_id), el('span', { className: 'route-label', text: route.label })]),
      el('td', { text: destinationLabel(route.parameter_id) }),
      el('td', { text: `${number(depth)}${['envelope', 'spline', 'bezier'].includes(authored.kind) ? ' ∿' : ''}`, 'data-route-depth': route.depth.parameter_id, 'data-automated': ['envelope', 'spline', 'bezier'].includes(authored.kind) }),
      el('td', {}, [el('span', { className: `route-state${route.bypassed ? ' bypassed' : ''}`, text: state, 'data-route-state': route.id })]),
      el('td', {}, [el('button', { text: route.bypassed ? 'Enable' : 'Bypass', disabled: route.edit_policy?.bypass_editable === false, onClick: event => { event.stopPropagation(); void transact(p => { p.routing.routes.find(item => item.id === route.id).bypassed = !route.bypassed; }, route.bypassed ? 'Route enabled' : 'Route bypassed'); } })]),
    ]);
    container.append(row);
  }
}
function updateRouteInspection(frame, route) {
  const sample = frame?.sources?.[route.source_id];
  const state = !frame ? 'Unavailable' : sample === undefined ? 'Missing' : typeof sample === 'number' ? 'Valid' : ({ valid: 'Valid', silent: 'Silent', invalid: 'Invalid' }[sample.status] ?? 'Unavailable');
  const layer = frame?.parameter_stacks?.[route.parameter_id]?.layers?.find(value => value.route_id === route.id);
  $('#route-source-state').textContent = state;
  $('#route-source-value').textContent = number(sourceSample(sample));
  const evidence = $('#route-rhythm-evidence');
  if (evidence) {
    const diagnostic = session?.prepared ? frame?.source_diagnostics?.[route.source_id] : undefined;
    evidence.textContent = rhythmEvidenceLabel(diagnostic);
    evidence.title = diagnostic?.selection?.status === 'invalid' ? diagnostic.selection.reason : '';
  }
  $('#route-before').textContent = number(layer?.before);
  $('#route-after').textContent = number(layer?.after);
}
function inspectorSection(title, children) { return el('section', { className: 'inspector-section' }, [el('h3', { text: title }), ...children]); }
function renderInspector() {
  const item = selected();
  const container = $('#inspector-content'); container.replaceChildren();
  if (!item) { $('#selected-label').textContent = 'Select a parameter'; $('#selected-id').textContent = ''; $('#selected-kind').textContent = ''; return; }
  $('#selected-label').textContent = item.label;
  $('#selected-id').textContent = item.authoredId;
  $('#selected-kind').textContent = item.kindLabel;
  $('#lane-caption').textContent = selection.kind === 'route' ? `${item.label} · depth` : item.label;
  if (item.route) {
    const source = project().routing.sources.find(value => value.id === item.route.source_id);
    const provider = project().source_bindings.find(value => value.source_id === item.route.source_id)?.provider;
    container.append(el('div', { className: 'connection-summary' }, [el('span', { text: source?.label ?? item.route.source_id }), document.createTextNode(' → '), el('span', { text: destinationLabel(item.route.parameter_id) })]));
    container.append(inspectorSection('At playhead', [
      el('div', { className: 'value-summary' }, [el('span', { text: 'Source state' }), el('output', { id: 'route-source-state' })]),
      el('div', { className: 'value-summary' }, [el('span', { text: 'Source value' }), el('output', { id: 'route-source-value' })]),
      ...(provider?.kind === 'audio_rhythm' ? [el('div', { className: 'value-summary' }, [el('span', { text: 'Rhythm evidence' }), el('output', { id: 'route-rhythm-evidence' })])] : []),
      el('div', { className: 'value-summary' }, [el('span', { text: 'Before connection' }), el('output', { id: 'route-before' })]),
      el('div', { className: 'value-summary' }, [el('span', { text: 'After connection' }), el('output', { id: 'route-after' })]),
      el('p', { className: 'hint', text: 'Values come from the compiled project at the playhead. A dash means that projection is unavailable.' }),
    ]));
    updateRouteInspection(lastFrame, item.route);
    container.append(field('Connection name', el('input', { value: item.route.label, maxLength: 160, onChange: event => transact(p => { selected(p).route.label = event.target.value; }, 'Connection renamed') })));
    container.append(el('label', { className: 'inline-check' }, [el('input', { type: 'checkbox', checked: item.route.bypassed, disabled: item.route.edit_policy?.bypass_editable === false, onChange: event => transact(p => { selected(p).route.bypassed = event.target.checked; }, event.target.checked ? 'Route bypassed' : 'Route enabled') }), document.createTextNode('Bypass connection')]));
  }
  if (item.source) container.append(field('Source name', el('input', { value: item.source.label, maxLength: 160, onChange: event => transact(p => { selected(p).source.label = event.target.value; }, 'Source renamed') })));
  if (item.authoredId === permeabilityId) container.append(el('p', { className: 'hint', text: 'Higher permeability limits sensitivity more strongly, making sensitive regions easier to traverse. Automate this control or connect a source to change it through the song. The native planner keeps the authored Map nodes and their arrival times.' }));
  if (item.map) renderMapInspector(container, item);
  else if (selection.kind === 'source' && item.sourceBinding?.provider.kind === 'audio_rms') renderAudioInspector(container, item);
  else if (selection.kind === 'source' && item.sourceBinding?.provider.kind === 'audio_rhythm') renderRhythmInspector(container, item);
  else renderAuthoredInspector(container, item);
  if (item.legacyMap) container.append(inspectorSection('Legacy Cartesian path', [
    el('p', { className: 'hint', text: 'This project keeps its original Cartesian automation. Converting a constant c position creates one shared Map Surface path. Existing animated paths and Cartesian input routes require an explicit migration.' }),
    el('button', { text: 'Use Map Surface path', className: 'wide secondary', onClick: () => mapEdit('convert', { id_prefix: uid('map-node') }, 'Map Surface path enabled') }),
  ]));
  if (item.descriptor) container.append(el('p', { className: 'hint', text: `${item.descriptor.description} Unit: ${item.unit.replaceAll('_', ' ')}.` }));
  if (selection.kind === 'dsp') {
    if (item.authored.kind !== 'constant') container.append(inspectorSection('Certified control range', [
      el('div', { className: 'field-pair' }, ['min', 'max'].map(key => field(key === 'min' ? 'Minimum' : 'Maximum', numericInput(item.bounds[key], value => transact(p => { selected(p).sourceBinding.provider.automation[item.dspKey].bounds[key] = value; }, 'DSP control bounds updated'), { 'aria-label': `DSP ${key} bound` })))),
      el('p', { className: 'hint', text: 'The whole curve must remain in this range. Low and high cutoff ranges must stay separate.' }),
    ]));
    container.append(el('button', { className: 'wide secondary', text: 'Back to RMS source', onClick: () => choose('source', item.sourceBinding.source_id) }));
  }
  if (selection.kind === 'parameter') {
    container.append(inspectorSection('Resolution', [
      el('div', { className: 'value-summary' }, [el('span', { text: 'Authored value' }), el('output', { id: 'inspector-authored', text: number(authoredAt(lastFrame, item)) })]),
      el('div', { className: 'value-summary' }, [el('span', { text: 'Resolved value' }), el('output', { id: 'inspector-resolved', text: number(selectedResolved(lastFrame, item)) })]),
      el('p', { className: 'hint', text: item.spectral ? 'The authored path is the base layer. Signed signal contributions add in this coordinate; the resolved line shows their total.' : item.map ? 'The authored path is the bottom layer. Scale and Turn inputs are projected into this lane in the local response frame at each authored c position.' : item.owner.composition === 'add' ? 'The runtime adds incoming contributions to this authored baseline.' : 'The runtime multiplies the positive baseline by incoming factors. The vertical display uses logarithmic coordinates.' }),
    ]));
  }
  if (item.route) container.append(inspectorSection('Connection', [el('p', { className: 'hint', text: 'A zero depth keeps this connection in the project. Bypass preserves its curve.' }), el('button', { className: 'danger wide', text: 'Remove connection', disabled: item.route.edit_policy?.removable === false, onClick: () => transact(p => { p.routing.routes = p.routing.routes.filter(route => route.id !== selection.id); }, 'Connection removed') })]));
  if (item.source) {
    const count = project().routing.routes.filter(route => route.source_id === item.source.id || route.weight_source_id === item.source.id).length;
    container.append(inspectorSection('Source', [el('button', { className: 'danger wide', text: 'Remove source', disabled: count > 0, title: count ? 'Remove this source’s connections first' : 'Remove source', onClick: () => transact(p => { p.routing.sources = p.routing.sources.filter(source => source.id !== selection.id); p.source_bindings = p.source_bindings.filter(value => value.source_id !== selection.id); }, 'Source removed') }), ...(count ? [el('p', { className: 'hint', text: `${count} connection${count === 1 ? '' : 's'} use this source. Remove those connections first.` })] : [])]));
  }
}
function renderAudioInspector(container, item) {
  const provider = item.sourceBinding.provider;
  const update = (key, value) => transact(p => { selected(p).sourceBinding.provider[key] = value; }, 'Audio source updated · prepare analysis to audition');
  container.append(inspectorSection('RMS processor', [
    field('Audio asset', selectInput(project().assets.map(asset => [asset.id, asset.name]), provider.asset_id, value => update('asset_id', value))),
    field('Band', selectInput([['low', 'Low'], ['mid', 'Mid'], ['high', 'High']], provider.band, value => update('band', value))),
    ...session.registry.filter(entry => entry.owner === item.source.id && entry.target.kind === 'audio_rms').map(entry => {
      const key = entry.target.setting, automated = !!provider.automation?.[key];
      return el('div', { className: 'dsp-setting' }, [
        field(`${entry.label} · ${entry.unit.replaceAll('_', ' ')}`, automated ? el('output', { 'data-dsp-value': entry.id, text: number(lastFrame?.authored?.[entry.id]) }) : numericInput(provider[key], value => update(key, value), { min: entry.bounds.min, max: entry.bounds.max, 'aria-label': entry.label })),
        el('button', { className: 'small secondary', text: automated ? 'Edit automation' : entry.automation_eligible ? 'Edit / automate…' : 'Inspect setting', 'aria-label': `Edit ${entry.label}`, onClick: () => choose('dsp', entry.id) }),
      ]);
    }),
    el('p', { className: 'hint', text: 'Crossover, RMS and normalization are evaluated by the Rust runtime. These settings affect every connection from this source.' }),
    el('div', { className: 'value-summary' }, [el('span', { text: 'Current source' }), el('output', { id: 'inspector-source', text: number(sourceSample(lastFrame?.sources?.[item.source.id])) })]),
  ]));
}
function renderRhythmInspector(container, item) {
  const provider = item.sourceBinding.provider, config = provider.config;
  const update = change => transact(p => change(selected(p).sourceBinding.provider), 'Rhythm source updated · prepare analysis to audition');
  const selectorInput = (key, caption, limits) => field(caption, numericInput(config.selector[key], value => update(current => { current.config.selector[key] = value; }), { ...limits, 'aria-label': caption }));
  container.append(inspectorSection('Observed rhythm · experimental', [
    field('Audio asset', selectInput(project().assets.map(asset => [asset.id, asset.name]), provider.asset_id, value => update(current => { current.asset_id = value; }))),
    field('Evidence profile', selectInput([
      ['canonical.recent-temporal-modes', 'Recent evidence'],
      ['canonical.temporal-modes', 'Legacy evidence'],
    ], config.selector.source_id, value => update(current => { current.config.selector.source_id = value; }), { 'aria-label': 'Evidence profile' })),
    selectorInput('min_hz', 'Minimum rhythm frequency (Hz)', { min: 0.0625, max: 8 }),
    selectorInput('max_hz', 'Maximum rhythm frequency (Hz)', { min: 0.0625, max: 8 }),
    selectorInput('min_confidence', 'Minimum confidence', { min: 0, max: 1 }),
    field('Phase projection', selectInput([['normalized_cosine', 'Normalized cosine · 0–1']], config.projection, value => update(current => { current.config.projection = value; }))),
    field('Smoothing time constant (ms)', numericInput(config.smoothing_time_constant_seconds * 1000, value => update(current => { current.config.smoothing_time_constant_seconds = value / 1000; }), { min: 1000 / 48000, 'aria-label': 'Smoothing time constant (ms)' })),
    el('p', { className: 'hint', text: 'Legacy evidence is the default. Recent evidence is experimental and can miss a weaker simultaneous rhythm. Changing the profile requires preparing audio again.' }),
    el('p', { className: 'hint', text: 'The selected mode’s phase drives the projection. Four causal smoothing stages have a mean filter delay of four times the time constant. Missing or ambiguous rhythm releases the output toward zero; the confidence threshold selects admissible modes, and route depth controls their influence.' }),
  ]));
  const values = [
    ['Selection', 'selection-state'], ['Frequency (Hz)', 'frequency'], ['Phase (rad)', 'phase'],
    ['Strength', 'strength'], ['Confidence', 'confidence'], ['Channel support', 'support'],
    ['Latest observation', 'observation'], ['Available at', 'available'],
    ['Projection target', 'target'], ['Smoothed output', 'value'],
  ];
  container.append(inspectorSection('At playhead', [
    ...values.map(([label, key]) => el('div', { className: 'value-summary' }, [el('span', { text: label }), el('output', { id: `rhythm-${key}`, text: '—' })])),
    el('p', { className: 'hint', text: 'Phase and frequency belong to the displayed observation. Seeking reads the prepared causal history. A dash means that evidence is unavailable.' }),
  ]));
  updateRhythmInspection(lastFrame, item.source.id);
}
function rhythmEvidenceLabel(diagnostic) {
  const selection = diagnostic?.selection;
  const labels = { acquired: 'Acquired', tracking: 'Tracking', reacquired: 'Reacquired', missing: 'Missing', ambiguous: 'Ambiguous', invalid: 'Invalid' };
  const state = !diagnostic ? (session?.prepared ? 'Unavailable' : 'Not prepared') : diagnostic.ended ? 'Ended' : !selection ? 'Pending' : labels[selection.status] ?? 'Unavailable';
  return state + (selection?.status === 'ambiguous' && !diagnostic?.ended ? ` · ${selection.eligible_count} candidates` : '');
}
function updateRhythmInspection(frame, sourceId) {
  const diagnostic = session?.prepared ? frame?.source_diagnostics?.[sourceId] : undefined;
  const selection = diagnostic?.selection;
  const value = diagnostic?.ended ? undefined : selection?.value;
  const stamp = value => value && Number.isFinite(value.sample_index) && value.sample_rate_hz > 0
    ? `${number(value.sample_index / value.sample_rate_hz)} s · epoch ${value.stream_epoch}` : '—';
  const text = {
    'selection-state': rhythmEvidenceLabel(diagnostic),
    frequency: number(value?.frequency_hz), phase: number(value?.phase_radians),
    strength: number(value?.strength), confidence: number(value?.confidence), support: number(value?.channel_support),
    observation: stamp(diagnostic?.observation), available: stamp(diagnostic?.available),
    target: number(diagnostic?.target), value: number(diagnostic?.value),
  };
  for (const [key, value] of Object.entries(text)) {
    const output = $(`#rhythm-${key}`);
    if (output) output.textContent = value;
  }
  if ($('#rhythm-selection-state')) $('#rhythm-selection-state').title = selection?.status === 'invalid' ? selection.reason : '';
}
function installMapDraft(candidate, result) {
  if (!result.project?.instrument?.c_path && !result.project?.instrument?.scale_twist_path) throw new Error('The runtime did not return an editable Map path.');
  Object.assign(candidate, result.project);
}
function mapEdit(action, values, message) {
  return transact(async p => {
    const result = await request('/api/map-authoring', { revision: session.revision, axis: mapAxisName(), action, ...values });
    installMapDraft(p, result);
  }, message);
}
function bezierRequest(action, values = {}, item = selected(), revision = session.revision) {
  return { revision, authored_id: item.authoredId, action,
    ...(selection.kind === 'dsp' ? { bounds: item.bounds } : {}), ...values };
}
function installBezierDraft(candidate, result) {
  if (!result.project || result.authored?.kind !== 'bezier') throw new Error('The runtime did not return editable Bézier automation.');
  Object.assign(candidate, result.project);
}
function bezierEdit(action, values, message) {
  return transact(async p => installBezierDraft(p, await request('/api/bezier-authoring', bezierRequest(action, values))), message);
}
function convertBezier(values = {}) {
  const item = selected();
  return bezierEdit('convert', { clock: item.authored.bezier?.time_coordinate ?? item.authored.spline?.time_coordinate ?? 'song_seconds', coordinate: item.authored.bezier?.coordinate ?? (item.unit === 'radians' ? 'unwrapped_radians' : item.coordinate ?? 'linear'), id_prefix: uid('node'), ...values }, 'Bézier automation enabled');
}
function editBezierHandle(handle, values) {
  return bezierEdit('handle', { node_id: handle.node_id, side: handle.side, time_seconds: handle.time_seconds, physical_value: handle.physical_value, ...values }, 'Bézier control point updated');
}
async function moveMapNode(id, property, value, axis = mapAxis(selection.id)) {
  const nodes = projectedNodes;
  if (!nodes.some(node => node.id === id)) { showError('The Map node is still being loaded.'); return false; }
  return mapEdit('move', {
    axis: mapAxisName(axis),
    nodes: nodes.map(node => ({ id: node.id, time_seconds: property === 'time' && node.id === id ? value : node.time_seconds, physical_value: property === 'value' && node.id === id ? value : mapCoordinates(node)[axis] })),
  }, 'Shared Map node updated');
}
function renderMapInspector(container, item) {
  const path = item.path;
  const constant = mapIsConstant(path);
  container.append(el('div', { className: 'mode-controls' }, [
    el('button', { className: constant ? 'active' : '', text: 'Constant', disabled: constant, onClick: () => {
      const value = authoredAt(lastFrame, item);
      if (!Number.isFinite(value)) { showError('Seek to an evaluated frame before removing the Map path automation.'); return; }
      void mapEdit('constant', { value, time_seconds: playhead }, 'Map path held at the playhead');
    } }),
    el('button', { className: constant ? '' : 'active', text: 'Automate', disabled: !constant, onClick: () => mapEdit('convert', { id_prefix: uid('map-node') }, 'Map Surface automation enabled') }),
  ]));
  container.append(el('p', { className: 'hint', text: item.spectral ? 'Scale and Twist edit the same intrinsic spline. A node or handle edit in either lane changes that shared path, and the selected nodes appear in the Mandelbrot editor.' : 'Real and Imaginary edit the same c nodes. Select a node to edit its neighboring path on the Mandelbrot set.' }));
  if (permeabilityParameter()) container.append(el('button', { className: 'wide secondary', text: 'Edit Shore permeability', onClick: () => choose('parameter', permeabilityId) }));
  if (!item.spectral) {
    const hasLegacyDrive = project().routing.routes.some(route => ['julia.scale', 'julia.turn'].includes(route.parameter_id));
    container.append(inspectorSection('Map authoring coordinates', [
      el('p', { className: 'hint', text: hasLegacyDrive
        ? 'This path retains Real / Imaginary coordinates. Its Scale / Turn routes use complex-coordinate depths; remove those connections before converting coordinates.'
        : mapHasControls(path) ? 'Switch the saved nodes and timeline to Scale / Twist while retaining the intrinsic Map Surface construction.'
          : 'Convert to Bézier handles first, then switch the authoring coordinates to Scale / Twist.' }),
      el('button', { className: 'wide secondary', text: 'Use Scale / Twist coordinates', disabled: hasLegacyDrive || !mapHasControls(path), onClick: async () => {
        const axis = item.axis;
        if (await mapEdit('convert_coordinates', {}, 'Map coordinates changed to Scale / Twist')) choose('parameter', axis === 0 ? 'julia.scale' : 'julia.twist');
      } }),
    ]));
  }
  if (constant) {
    container.append(field(`${mapCoordinateLabel(item.axis)} value`, numericInput(mapCoordinates(path.nodes[0], item.spectral)[item.axis], value => mapEdit('constant', { value }, 'Map position updated'), { min: item.bounds.min, max: item.bounds.max })));
    container.append(el('p', { className: 'hint', text: item.spectral ? 'Connect a crossover RMS source to Scale or Twist. Its signed depth adds to the authored coordinate, and the timeline shows the combined result.' : 'Scale and Turn remain signal inputs. Connect a crossover RMS source, then automate its route depth to control the amount.' }));
    if (!selectedKeys.size) return;
  }
  container.append(field('Time coordinate', selectInput([['song_seconds', 'Song seconds'], ['score_quarter_notes', 'Score quarter notes']], path.time_coordinate, clock => mapEdit('convert', { clock, id_prefix: uid('map-node') }, 'Map path clock updated'), { 'aria-label': 'Map path clock' })));
  container.append(el('p', { className: 'hint', text: item.spectral ? 'Select a node to reveal its control points. Both timeline coordinates and the Mandelbrot editor shape the same intrinsic path.' : 'Select a c node to reveal its control points. Real, Imaginary and the Map editor are projections of the same intrinsic path.' }));
  const table = el('table', { className: 'node-table map-node-table' });
  table.append(el('thead', {}, [el('tr', {}, [el('th', { text: '#' }), el('th', { text: 'Time · s' }), el('th', { text: mapCoordinateLabel(0) }), el('th', { text: mapCoordinateLabel(1) })])]));
  const body = el('tbody');
  for (const [index, node] of path.nodes.entries()) {
    const projection = projectedNodes.find(value => value.id === node.id);
    body.append(el('tr', { className: selectedKeys.has(node.id) ? 'selected' : '' }, [
      el('td', {}, [el('button', { text: index + 1, title: node.id, 'aria-label': `Select Map node ${index + 1}`, onClick: event => selectKey(node.id, { extend: event.shiftKey }) })]),
      el('td', {}, [numericInput(projection?.time_seconds ?? '', value => moveMapNode(node.id, 'time', value), { min: 0, max: project().duration_seconds, disabled: !projection, 'aria-label': `Map node ${index + 1} time` })]),
      ...[0, 1].map(axis => el('td', {}, [numericInput(mapCoordinates(node, item.spectral)[axis], value => moveMapNode(node.id, 'value', value, axis), { disabled: !projection, 'aria-label': `Map node ${index + 1} ${mapCoordinateLabel(axis).toLowerCase()}` })])),
    ]));
  }
  table.append(body);
  container.append(table, el('div', { className: 'node-controls' }, [
    el('button', { className: 'small', text: 'Add at playhead', onClick: () => addKey(playhead) }),
    el('button', { className: 'small', text: 'Delete selected', disabled: !selectedKeys.size || selectedKeys.size >= path.nodes.length, onClick: () => deleteKeys(selectedKeys) }),
  ]));
  if (!mapHasControls(path)) {
    container.append(inspectorSection('Bézier controls', [
      el('p', { className: 'hint', text: 'This path retains its original interpolation. Convert explicitly to shape it with Bézier control points. Smoothing changes the path between nodes; Undo restores the original.' }),
      el('button', { className: 'wide secondary', text: 'Convert to Bézier handles', onClick: () => mapEdit('convert_handles', {}, 'Map path converted to Bézier handles') }),
    ]));
    return;
  }
  const controls = el('section', { className: 'bezier-controls', 'aria-label': 'Map Bézier control points' }, [el('h3', { text: 'Selected node handles' })]);
  if (!selectedKeys.size) controls.append(el('p', { className: 'hint', text: 'Select a node number or a timeline node. Shift-click selects several; click the empty chart to hide the handles.' }));
  else controls.append(el('button', { className: 'wide secondary', text: 'Fit selected path on Map', onClick: () => openMapEditor() }));
  for (const handle of projectedHandles.filter(value => selectedKeys.has(value.node_id))) {
    const index = path.nodes.findIndex(node => node.id === handle.node_id);
    const update = values => mapEdit('control', { node_id: handle.node_id, side: handle.side, ...values }, 'Shared Map control point updated');
    controls.append(el('h4', { text: 'Node ' + (index + 1) + ' · ' + handle.side }),
      field('Control time · s', numericInput(handle.time_seconds, time_seconds => update({ time_seconds, physical_value: mapCoordinates(handle, item.spectral)[item.axis] }), { 'aria-label': 'Map node ' + (index + 1) + ' ' + handle.side + ' time' })),
      el('div', { className: 'field-pair' }, [0, 1].map(axis => field(mapCoordinateLabel(axis), numericInput(mapCoordinates(handle, item.spectral)[axis], value => update({ axis: mapAxisName(axis), physical_value: value }), { 'aria-label': 'Map node ' + (index + 1) + ' ' + handle.side + ' ' + mapCoordinateLabel(axis).toLowerCase() })))));
  }
  if (selectedKeys.size) controls.append(el('p', { className: 'map-handle-help', text: 'Drag a square in the timeline to change its time and one component. Drag it on the Map to change its position with time fixed. The opposite handle follows the tangent direction while keeping its own time reach.' }));
  container.append(controls);
}

function openMapEditor() {
  if (busy || drag || !mapSelection()) return;
  syncMapSelection();
  void refreshPinnedMap({ fit: true });
}

function syncMapSelection() {
  const wasActive = mapPreview.active;
  if (!mapSelection() || !selectedKeys.size) {
    mapPreviewRequest++; mapPreview.hide(true);
    if (wasActive && lastFrame) renderer?.draw(lastFrame, project());
    return;
  }
  mapPreview.show(selectedKeys, { pinned: true });
  mapPreview.pin();
  if (!wasActive && lastFrame) renderer?.draw(lastFrame, project());
}

async function refreshPinnedMap({ fit = false, viewport: requestedViewport } = {}) {
  if (!mapPreview.pinned || !mapSelection() || drag) return;
  const serial = ++mapPreviewRequest, revision = session.revision;
  const viewport = requestedViewport ?? (fit ? null : mapPreview.viewport);
  mapPreview.select(selectedKeys); mapPreview.pending();
  try {
    const response = await request('/api/map-preview', {
      revision, axis: mapAxisName(), selected_node_ids: [...selectedKeys], start_seconds: viewStart, end_seconds: viewEnd, points: 420,
      ...(viewport ? { viewport, include_image: !!requestedViewport } : {}),
    });
    if (serial !== mapPreviewRequest || revision !== session.revision || drag || !mapPreview.pinned) return;
    // This response describes the installed revision, so it can also restore
    // the timeline if a gesture invalidated an in-flight trace after Undo.
    traceFrames = response.frames;
    projectedNodes = response.nodes;
    projectedHandles = response.handles ?? [];
    mapPreview.update({ ...response, revision });
    renderTimeline();
  } catch (error) {
    if (serial === mapPreviewRequest && revision === session.revision && !drag) mapPreview.error(error);
  }
}

function zoomMapView(factor) {
  if (busy || drag || !mapPreview.pinned || !mapPreview.viewport) return;
  const view = mapPreview.viewport;
  const centerRe = (view.min_re + view.max_re) / 2, centerIm = (view.min_im + view.max_im) / 2;
  const halfWidth = (view.max_re - view.min_re) * factor / 2, halfHeight = (view.max_im - view.min_im) * factor / 2;
  void refreshPinnedMap({ viewport: { min_re: centerRe - halfWidth, max_re: centerRe + halfWidth, min_im: centerIm - halfHeight, max_im: centerIm + halfHeight } });
}
function renderAuthoredInspector(container, item) {
  const authored = item.authored;
  if (!authored) return;
  const supported = ['constant', 'envelope', 'spline', 'bezier'].includes(authored.kind);
  if (!supported || !item.editable) {
    container.append(el('p', { className: 'readonly', text: !item.editable ? 'This authored value is read-only in its descriptor.' : 'This project uses an authored expression. It is preserved in the file; this editor exposes constants and node-based curves.' }));
    return;
  }
  const allowAutomation = item.route ? item.route.edit_policy?.depth_automatable !== false : item.source ? true : item.owner.automation_eligible;
  container.append(el('div', { className: 'mode-controls' }, [
    el('button', { className: authored.kind === 'constant' ? 'active' : '', text: 'Constant', disabled: authored.kind === 'constant', onClick: () => { const value = authoredAt(lastFrame, item); if (!Number.isFinite(value)) { showError('Seek to a valid evaluated frame before removing automation.'); return; } void transact(p => setAuthored(p, { kind: 'constant', value }), 'Automation removed · retained value at playhead'); } }),
    el('button', { className: authored.kind !== 'constant' ? 'active' : '', text: 'Automate', disabled: !allowAutomation || authored.kind !== 'constant', onClick: () => convertBezier() }),
  ]));
  container.append(el('p', { className: 'bounded', text: `${selection.kind === 'dsp' && item.owner.automation_eligible && authored.kind === 'constant' ? 'Suggested automation range · ' : ''}${number(item.bounds.min)} to ${number(item.bounds.max)}${item.coordinate === 'natural_log' ? ' · logarithmic display' : ''}` }));
  if (authored.kind === 'constant') {
    const limits = selection.kind === 'dsp' ? item.descriptor.bounds : item.bounds;
    container.append(field(selection.kind === 'route' ? 'Depth' : 'Value', numericInput(authored.value, value => transact(p => setAuthored(p, { kind: 'constant', value }), 'Constant updated'), { min: limits.min, max: limits.max })));
    container.append(el('p', { className: 'hint', text: 'A constant has no automation nodes. Incoming modulation remains independent of this value.' }));
    return;
  }
  if (authored.kind === 'bezier') {
    renderBezierInspector(container, item, { project: project(), nodes: projectedNodes, handles: projectedHandles, selectedKeys, el, field, numericInput, selectInput, editKey, editHandle: editBezierHandle, deleteKeys, addKey: () => addKey(playhead), convertBezier, selectKey });
    return;
  }
  container.append(inspectorSection('Bézier controls', [
    el('p', { className: 'hint', text: 'This curve retains its original interpolation. Convert explicitly to shape it with Bézier control points. Smoothing changes the curve between nodes; Undo restores the original.' }),
    el('button', { className: 'wide secondary', text: 'Convert to Bézier handles', disabled: !allowAutomation, onClick: () => convertBezier() }),
  ]));
  if (authored.kind === 'spline') {
    const legacy = el('details', { className: 'legacy-spline-controls', open: legacySplineOpen, onToggle: event => { if (event.target.isConnected) legacySplineOpen = event.target.open; } }, [el('summary', { text: 'Legacy Hermite values' })]);
    renderSplineInspector(legacy, item, { project: project(), selectedKeys, el, field, numericInput, selectInput, transact, editKey, deleteKeys, addKey: () => addKey(playhead), convertSpline, selectKey, setJet });
    container.append(legacy);
    return;
  }
  container.append(el('p', { className: 'hint', text: 'Septic segments join with zero first, second and third derivatives. Add or move nodes on the timeline or enter precise values below.' }));
  const table = el('table', { className: 'node-table' });
  table.append(el('thead', {}, [el('tr', {}, [el('th', { text: '#' }), el('th', { text: 'Time · s' }), el('th', { text: 'Value' }), el('th')])]));
  const body = el('tbody');
  for (const [index, key] of authored.keys.entries()) {
    const row = el('tr', { className: selectedKeys.has(key.id) ? 'selected' : '', onClick: event => { if (event.target.tagName !== 'INPUT' && event.target.tagName !== 'BUTTON') { selectedKeys = new Set([key.id]); renderInspector(); renderTimeline(); } } }, [
      el('td', { text: index + 1, title: key.id }),
      el('td', {}, [numericInput(key.time, value => editKey(key.id, 'time', value), { min: 0, max: project().duration_seconds, 'aria-label': `Node ${index + 1} time` })]),
      el('td', {}, [numericInput(key.value, value => editKey(key.id, 'value', value), { min: item.bounds.min, max: item.bounds.max, 'aria-label': `Node ${index + 1} value` })]),
      el('td', {}, [el('button', { text: '×', title: 'Remove node', disabled: authored.keys.length <= 1, 'aria-label': `Remove node ${index + 1}`, onClick: () => deleteKeys(new Set([key.id])) })]),
    ]);
    body.append(row);
  }
  table.append(body);
  container.append(table, el('div', { className: 'node-controls' }, [el('button', { className: 'small', text: 'Add at playhead', onClick: () => addKey(playhead) }), el('button', { className: 'small', text: 'Delete selected', disabled: !selectedKeys.size || selectedKeys.size >= authored.keys.length, onClick: () => deleteKeys(selectedKeys) })]));
}
function editKey(id, property, value) {
  if (mapSelection()) return moveMapNode(id, property, value);
  if (selected()?.authored?.kind === 'bezier') return bezierEdit('move', {
    nodes: projectedNodes.map(node => ({ id: node.id, time_seconds: property === 'time' && node.id === id ? value : node.time_seconds, physical_value: property === 'value' && node.id === id ? value : node.physical_value })),
  }, 'Automation node updated');
  return transact(p => { const authored = selected(p).authored; const keys = authored.kind === 'spline' ? authored.spline.nodes : authored.keys; const key = keys.find(item => item.id === id); key[property] = value; keys.sort((a, b) => a.time - b.time); }, 'Automation node updated');
}
function selectKey(id, { extend = false } = {}) {
  if (busy || drag) return;
  if (extend) { if (selectedKeys.has(id)) selectedKeys.delete(id); else selectedKeys.add(id); }
  else selectedKeys = new Set([id]);
  syncMapSelection(); renderInspector(); renderTimeline();
  void refreshPinnedMap({ fit: true });
}
function setJet(id, jet) {
  return transact(p => { const node = selected(p).authored.spline.nodes.find(n => n.id === id); [node.velocity, node.acceleration, node.jerk] = jet; }, 'Node derivatives updated');
}
function convertSpline({ clock, coordinate, continuation }) {
  return transact(async p => {
    const item = selected(p);
    const authored = await request('/api/authoring', { revision: session.revision, authored_id: item.authoredId, action: 'convert', clock, coordinate, continuation, id_prefix: uid('node') });
    setAuthored(p, authored);
  }, 'Hermite automation updated');
}
function addKey(time, value) {
  const item = selected();
  if (!item?.editable || (selection.kind === 'source' && isAudioProvider(item.sourceBinding?.provider)) || item.descriptor?.automation_eligible === false) return;
  const id = uid('node');
  const selectAdded = ok => { if (ok) { selectedKeys = new Set([id]); syncMapSelection(); renderInspector(); renderTimeline(); void refreshPinnedMap({ fit: true }); } };
  if (item.map) {
    void mapEdit('insert', { node_id: id, time_seconds: time, ...(value === undefined ? {} : { physical_value: value }) }, 'Shared Map node added').then(selectAdded);
    return;
  }
  if (!['constant', 'envelope', 'spline', 'bezier'].includes(item.authored?.kind)) return;
  if (['constant', 'bezier'].includes(item.authored.kind)) {
    void bezierEdit('insert', { node_id: id, time_seconds: time, ...(value === undefined ? {} : { physical_value: value }) }, 'Automation node added').then(selectAdded);
    return;
  }
  if (item.authored.kind === 'spline') {
    void transact(async p => {
      const result = await request('/api/authoring', { revision: session.revision, authored_id: item.authoredId, action: 'insert', node_id: id, time_seconds: time, ...(value === undefined ? {} : { physical_value: value }) });
      setAuthored(p, result);
    }, value === undefined ? 'Node inserted · existing curve preserved' : 'Automation node added').then(selectAdded);
    return;
  }
  if (value === undefined) value = authoredAt(lastFrame, item);
  if (!Number.isFinite(value)) { showError('Evaluate this time before adding a node, or double-click the timeline to choose its value.'); return; }
  void transact(p => {
    const current = selected(p).authored;
    const keys = current.kind === 'envelope' ? current.keys : [];
    if (keys.some(key => Math.abs(key.time - time) < 1e-8)) throw new Error('A node already exists at that time. Select it to change its value.');
    keys.push({ id, time, value }); keys.sort((a, b) => a.time - b.time);
    setAuthored(p, { kind: 'envelope', interpolation: 'septic', keys });
  }, 'Automation node added').then(selectAdded);
}
function deleteKeys(ids) {
  if (mapSelection()) {
    void mapEdit('delete', { node_ids: [...ids] }, 'Shared Map nodes removed').then(ok => { if (ok) { selectedKeys.clear(); syncMapSelection(); renderInspector(); renderTimeline(); } });
    return;
  }
  if (selected()?.authored?.kind === 'bezier') {
    void bezierEdit('delete', { node_ids: [...ids] }, 'Automation nodes removed').then(ok => { if (ok) { selectedKeys.clear(); renderInspector(); renderTimeline(); } });
    return;
  }
  void transact(p => { const authored = selected(p).authored; if (!['envelope', 'spline', 'bezier'].includes(authored.kind)) return; const owner = authored.kind === 'spline' ? authored.spline : authored; const field = authored.kind === 'spline' ? 'nodes' : 'keys'; const keys = owner[field].filter(key => !ids.has(key.id)); if (!keys.length) throw new Error('Keep at least one node, or switch to Constant to remove automation.'); owner[field] = keys; }, 'Automation nodes removed').then(ok => { if (ok) { selectedKeys.clear(); renderInspector(); renderTimeline(); } });
}

const plot = { left: 50, right: 884, top: 46, bottom: 216, rulerBottom: 27 };
function scales(item = selected()) {
  if (drag?.scale) return drag.scale;
  const supported = item?.bounds ?? { min: 0, max: 1 };
  const preferred = item?.descriptor?.preferred_bounds ?? supported;
  const bounds = { min: Math.max(supported.min, preferred.min), max: Math.min(supported.max, preferred.max) };
  const values = traceFrames.flatMap(frame => {
    if (item?.map) { const projection = mapFrame(frame, item); return [authoredAt(frame, item), projection?.resolved?.[item.axis], ...(projection?.contributions ?? []).flatMap(layer => [layer.lower[item.axis], layer.upper[item.axis]])]; }
    const stack = frame.parameter_stacks?.[item?.authoredId];
    return [authoredAt(frame, item), selectedResolved(frame, item), ...(stack?.layers ?? []).flatMap(layer => [layer.before, layer.after])];
  }).concat(projectedNodes.map(node => item?.map ? mapCoordinates(node, item.spectral)?.[item.axis] : node.physical_value));
  if (item?.authored?.kind === 'constant') values.push(item.authored.value);
  if (item?.authored?.kind === 'bezier') values.push(...projectedHandles.filter(handle => selectedKeys.has(handle.node_id)).map(handle => handle.physical_value));
  if (item?.map) {
    values.push(...item.path.nodes.map(node => mapCoordinates(node, item.spectral)[item.axis]));
    if (mapHasControls(item.path)) values.push(...projectedHandles.filter(handle => selectedKeys.has(handle.node_id)).map(handle => mapCoordinates(handle, item.spectral)[item.axis]));
    const finiteValues = values.filter(Number.isFinite);
    if (finiteValues.length) {
      bounds.min = Math.min(...finiteValues); bounds.max = Math.max(...finiteValues);
      const padding = Math.max(.005, (bounds.max - bounds.min) * .15);
      bounds.min = Math.max(supported.min, bounds.min - padding); bounds.max = Math.min(supported.max, bounds.max + padding);
    }
  }
  for (const value of values) if (Number.isFinite(value)) { bounds.min = Math.min(bounds.min, value); bounds.max = Math.max(bounds.max, value); }
  if (bounds.min >= bounds.max) { bounds.min = supported.min; bounds.max = supported.max; }
  const log = (item?.authored?.bezier?.coordinate ?? item?.coordinate) === 'natural_log';
  const forward = value => log ? Math.log(value) : value;
  const inverse = value => log ? Math.exp(value) : value;
  const low = forward(bounds.min), high = forward(bounds.max);
  return {
    x: time => plot.left + (time - viewStart) / (viewEnd - viewStart) * (plot.right - plot.left),
    time: x => viewStart + (x - plot.left) / (plot.right - plot.left) * (viewEnd - viewStart),
    y: value => plot.bottom - (forward(value) - low) / (high - low || 1) * (plot.bottom - plot.top),
    value: y => inverse(low + (plot.bottom - y) / (plot.bottom - plot.top) * (high - low || 1)),
    low, high, inverse,
  };
}
function tracePath(frames, readValue, scale) {
  let path = '', connected = false;
  for (const frame of frames) {
    const value = readValue(frame);
    if (!Number.isFinite(value) || frame.time_seconds < viewStart || frame.time_seconds > viewEnd) { connected = false; continue; }
    const y = scale.y(value);
    if (!Number.isFinite(y)) { connected = false; continue; }
    path += `${connected ? 'L' : 'M'}${scale.x(frame.time_seconds).toFixed(2)},${y.toFixed(2)} `;
    connected = true;
  }
  return path;
}
function renderScalarStack(group, item, scale) {
  if (selection.kind !== 'parameter') return;
  group.append(svgEl('path', { class: 'authored-area', 'fill-rule': 'evenodd', d: stackAreaPath(traceFrames, frame => [item.coordinate === 'natural_log' ? scale.value(plot.bottom) : 0, authoredAt(frame, item)], scale, viewStart, viewEnd) }));
  const layers = new Map();
  for (const frame of traceFrames) for (const layer of frame.parameter_stacks?.[item.authoredId]?.layers ?? []) if (!layers.has(layer.route_id)) layers.set(layer.route_id, layer);
  for (const [index, layer] of [...layers.values()].entries()) {
    const area = svgEl('path', { class: 'drive-area', 'data-layer': layer.route_id, fill: mapLayerColor(layer, index), 'fill-rule': 'evenodd', d: stackAreaPath(traceFrames, frame => {
      const value = frame.parameter_stacks?.[item.authoredId]?.layers.find(entry => entry.route_id === layer.route_id);
      return [value?.before, value?.after];
    }, scale, viewStart, viewEnd) });
    area.append(svgEl('title', {}, project().routing.routes.find(route => route.id === layer.route_id)?.label ?? layer.route_id));
    group.append(area);
  }
}
function renderTimelineLegend(item) {
  const legend = $('#timeline-legend');
  legend.replaceChildren();
  const add = (text, color, line = false) => legend.append(el('span', { className: `key${line ? ' line-key' : ' area-key'}`, style: `background:${color}` }), document.createTextNode(text));
  add('Authored', item?.map ? '#77a9d3' : '#b9a3ff');
  if (item?.map) {
    const axes = new Set(traceFrames.flatMap(frame => (mapFrame(frame, item)?.contributions ?? []).filter(layer => !item.spectral || layer.axis === mapAxisName(item.axis)).map(layer => layer.axis)));
    if (axes.has('scale')) add('Scale', '#cc745b');
    if (axes.has('turn')) add('Turn', '#81b977');
    if (axes.has('twist')) add('Twist', '#81b977');
  } else if (selection.kind === 'parameter' && project().routing.routes.some(route => route.parameter_id === item?.authoredId)) add('Drive', '#d8b66a');
  add('Resolved', '#f3c080', true);
}
function renderTimeline() {
  const svg = $('#timeline'); svg.replaceChildren();
  if (!session) return;
  const item = selected(), scale = scales(item);
  svg.classList.toggle('map-projection', !!item?.map);
  renderTimelineLegend(item);
  svg.append(svgEl('rect', { class: 'plot-bg', x: 0, y: 0, width: 900, height: 240 }), svgEl('rect', { class: 'ruler-bg', x: plot.left, y: 0, width: plot.right - plot.left, height: plot.rulerBottom }));
  for (let tick = 0; tick <= 6; tick++) {
    const time = viewStart + (viewEnd - viewStart) * tick / 6;
    const x = scale.x(time);
    svg.append(svgEl('line', { class: 'grid-line', x1: x, x2: x, y1: plot.rulerBottom, y2: plot.bottom }), svgEl('text', { class: 'grid-label', x, y: 18, 'text-anchor': tick === 6 ? 'end' : tick === 0 ? 'start' : 'middle' }, timeLabel(time).replace(/\.00$/, '')));
  }
  for (let tick = 0; tick <= 4; tick++) {
    const y = plot.top + (plot.bottom - plot.top) * tick / 4;
    const value = scale.inverse(scale.high - (scale.high - scale.low) * tick / 4);
    svg.append(svgEl('line', { class: 'grid-line', x1: plot.left, x2: plot.right, y1: y, y2: y }), svgEl('text', { class: 'grid-label', x: plot.left - 7, y: y + 3, 'text-anchor': 'end' }, Number(value.toPrecision(3)).toString()));
  }
  for (const marker of project().markers.filter(value => value.time_seconds >= viewStart && value.time_seconds <= viewEnd)) {
    const x = scale.x(marker.time_seconds);
    svg.append(svgEl('line', { class: 'marker-line', x1: x, x2: x, y1: 27, y2: plot.bottom }), svgEl('text', { class: 'marker-label', x: x + 4, y: 39 }, marker.label));
  }
  for (const event of project().landmark_camera?.events ?? []) {
    if (event.time_seconds < viewStart || event.time_seconds > viewEnd) continue;
    const x = scale.x(event.time_seconds);
    svg.append(svgEl('line', { class: 'landmark-event-line', x1: x, x2: x, y1: 27, y2: plot.bottom }),
      svgEl('path', { class: 'landmark-event-marker', d: 'M'+(x-4)+' 28 L'+x+' 35 L'+(x+4)+' 28 Z' }));
  }
  if (item) {
    const defs = svgEl('defs'); const clip = svgEl('clipPath', { id: 'plot-clip' }); clip.append(svgEl('rect', { x: plot.left, y: plot.top, width: plot.right - plot.left, height: plot.bottom - plot.top })); defs.append(clip); svg.append(defs);
    const paths = svgEl('g', { 'clip-path': 'url(#plot-clip)' });
    if (item.map) renderMapStack(paths, { frames: traceFrames, axis: item.axis, spectral: item.spectral, scale, start: viewStart, end: viewEnd, svgEl, routes: project().routing.routes });
    else renderScalarStack(paths, item, scale);
    paths.append(svgEl('path', { class: 'resolved-trace', d: tracePath(traceFrames, frame => selectedResolved(frame, item), scale) }), svgEl('path', { class: 'authored-trace', d: tracePath(traceFrames, frame => authoredAt(frame, item), scale) }));
    svg.append(paths);
    if ((item.map && mapHasControls(item.path)) || item.authored?.kind === 'bezier') {
      const handles = svgEl('g', { class: 'map-timeline-handles', 'clip-path': 'url(#plot-clip)' });
      renderMapHandles(handles, {
        handles: drag?.handles ?? projectedHandles, nodes: drag?.mapNodes ?? projectedNodes,
        selectedIds: selectedKeys, scalar: !item.map,
        point: handle => [scale.x(handle.time_seconds), scale.y(item.map ? mapCoordinates(handle, item.spectral)[item.axis] : handle.physical_value)],
        anchorPoint: node => [scale.x(node.time_seconds), scale.y(item.map ? mapCoordinates(node, item.spectral)[item.axis] : node.physical_value)], svgEl,
      });
      svg.append(handles);
    }
    const keys = drag?.keys ?? timelineNodes(item);
    for (const key of keys.filter(value => value.time >= viewStart && value.time <= viewEnd)) {
      svg.append(svgEl('circle', { class: `node${selectedKeys.has(key.id) ? ' selected' : ''}${drag ? ' dragging' : ''}`, 'data-key': key.id, cx: scale.x(key.time), cy: scale.y(key.value), r: selectedKeys.has(key.id) ? 5 : 4.5, tabindex: 0, role: 'button', 'aria-label': `Node at ${number(key.time)} seconds, value ${number(key.value)}` }));
    }
    if (!traceFrames.length) svg.append(svgEl('text', { class: 'grid-label', x: (plot.left + plot.right) / 2, y: (plot.top + plot.bottom) / 2, 'text-anchor': 'middle' }, 'Evaluated curve will appear here'));
    $('#timeline-help').textContent = item.map ? 'Circle: position / time · square: Bézier control · selected node opens Map editor · Escape: cancel' : item.authored?.kind === 'bezier' ? 'Circle: node · square: Bézier control · drag in time and value · Shift: select several · Escape: cancel' : item.authored ? 'Ruler: seek · double-click: add · drag nodes · Shift: select several' : 'Read-only source signal. Prepare audio to view its trace.';
  }
  svg.append(svgEl('line', { class: 'playhead', x1: scale.x(playhead), x2: scale.x(playhead), y1: 0, y2: 240 }));
}
async function loadTrace() {
  if (!session) return;
  const serial = ++traceRequest, revision = session.revision;
  try {
    const item = selected();
    const [response, nodes] = await Promise.all([
      request('/api/trace', { start_seconds: viewStart, end_seconds: viewEnd, points: 420, revision }),
      item?.map ? request('/api/map-authoring', { revision, action: 'inspect', axis: mapAxisName(item.axis) }) : item?.authored?.kind === 'bezier' ? request('/api/bezier-authoring', bezierRequest('inspect', {}, item, revision)) : item?.authored ? request('/api/authoring', { authored_id: item.authoredId, revision }) : Promise.resolve({ nodes: [] }),
    ]);
    if (serial !== traceRequest || revision !== session.revision) return;
    traceFrames = Array.isArray(response) ? response : response.frames;
    projectedNodes = nodes.nodes;
    projectedHandles = nodes.handles ?? [];
    if (item?.map || item?.authored?.kind === 'bezier') {
      selectedKeys = new Set([...selectedKeys].filter(id => projectedNodes.some(node => node.id === id)));
      syncMapSelection(); renderInspector();
    }
    renderTimeline();
    void refreshPinnedMap();
  } catch (error) {
    if (serial !== traceRequest || revision !== session.revision) return;
    traceFrames = []; renderTimeline();
    $('#timeline-help').textContent = errorMessage(error);
  }
}
// The installed native CompiledProject is the continuous score authority.
// Preview and export use the same Rust evaluation, at arbitrary seconds.
// This adapter only transports exact sample requests and paints replies.
const previewSampler = createPreviewSampler({
  fetchFrame: requestBody => request('/api/frame', requestBody),
  present(frame, { revision, time_seconds: time }) {
    if (revision !== session?.revision || (!playing && time !== playhead)) return;
    lastFrame = frame;
    showMusicalPosition(frame.musical_position);
    renderer?.draw(frame, project());
    $('#preview-state').textContent = !renderer ? 'RENDERER UNAVAILABLE' : playing ? 'PLAYING' : 'READY';
    landmarkEditor?.sync();
    $('#zoom-value').textContent = number(frame.parameters?.['camera.zoom']);
    $('#brightness-value').textContent = number(frame.parameters?.['color.brightness']);
    $('#shore-permeability-value').textContent = number(frame.parameters?.[permeabilityId]);
    if ($('#inspector-authored')) $('#inspector-authored').textContent = number(authoredAt(frame));
    if ($('#inspector-resolved')) $('#inspector-resolved').textContent = number(selectedResolved(frame));
    for (const output of document.querySelectorAll('[data-dsp-value]')) output.textContent = number(frame.authored?.[output.dataset.dspValue]);
    if ($('#inspector-source')) $('#inspector-source').textContent = number(sourceSample(frame.sources?.[selection.id]));
    if ($('#rhythm-selection-state')) updateRhythmInspection(frame, selection.id);
    if ($('#route-source-state')) updateRouteInspection(frame, selected().route);
    for (const cell of document.querySelectorAll('[data-route-depth]')) cell.textContent = `${number(frame.authored?.[cell.dataset.routeDepth])}${cell.dataset.automated === 'true' ? ' ∿' : ''}`;
    for (const cell of document.querySelectorAll('[data-route-state]')) {
      const route = project().routing.routes.find(item => item.id === cell.dataset.routeState);
      if (route) cell.textContent = route.bypassed ? 'Bypassed' : frame.authored?.[route.depth.parameter_id] === 0 ? 'Zero depth' : 'Configured';
    }
    if (renderer) {
      $('#preview').dataset.sampleTime = String(frame.time_seconds);
      $('#preview').dataset.revision = String(revision);
      $('#preview-sample-time').textContent = frame.time_seconds.toFixed(6) + ' s';
    }
  },
  refuse(error, { revision, time_seconds: time }) {
    if (revision !== session?.revision || (!playing && time !== playhead)) return;
    pause(); $('#preview-state').textContent = 'PREVIEW UNAVAILABLE'; status(errorMessage(error));
    landmarkEditor?.clearSelection(); landmarkEditor?.sync();
    // Musical position remains inspectable even when a resolved frame refuses.
    const positionTime = playhead;
    void request('/api/transport', { revision, time_seconds: positionTime }).then(position => {
      if (revision === session?.revision && positionTime === playhead && !playing) showMusicalPosition(position);
    }).catch(() => { /* A later revision/seek superseded this query. */ });
  },
});
function refreshFrame() {
  if (!session) return Promise.resolve(false);
  return previewSampler.sample(session.revision, playhead);
}
function updateTransport() {
  $('#time-display').textContent = timeLabel(playhead);
  $('#time').value = Number(playhead.toFixed(3));
  $('#scrub').value = playhead;
  const line = $('#timeline .playhead');
  if (line) { const x = scales().x(playhead); line.setAttribute('x1', x); line.setAttribute('x2', x); }
}
function showMusicalPosition(position) {
  if (!position) return;
  $('#musical-position').textContent = `Bar ${position.bar} · beat ${number(position.beat)} · ${position.beats_per_bar}/${position.beat_note} · ${number(position.quarter_notes_per_minute)} BPM`;
  if (document.activeElement !== $('#score-position')) $('#score-position').value = Number(position.quarter_notes.toFixed(6));
}
function timelineNodes(item = selected()) {
  if (item?.map) return projectedNodes.map(node => ({ id: node.id, time: node.time_seconds, value: mapCoordinates(node, item.spectral)[item.axis] }));
  if (item?.authored?.kind === 'envelope') return item.authored.keys;
  if (['spline', 'bezier'].includes(item?.authored?.kind)) return projectedNodes.map(node => ({ id: node.id, time: node.time_seconds, value: node.physical_value }));
  return [];
}
function seek(time) {
  if (!session || !Number.isFinite(time)) return;
  pause(); landmarkEditor?.clearSelection(); playhead = Math.max(0, Math.min(project().duration_seconds, time));
  landmarkEditor?.sync();
  if (activeAudioId && Number.isFinite($('#audio').duration)) $('#audio').currentTime = Math.min(playhead, $('#audio').duration);
  updateTransport(); void refreshFrame();
}
async function togglePlay() {
  if (!session || busy) return;
  if (playing || starting) { pause(); void refreshFrame(); landmarkEditor?.sync(); return; }
  landmarkEditor?.clearSelection();
  if (playhead >= project().duration_seconds) playhead = 0;
  previewSampler.invalidate();
  const serial = ++playbackStart, revision = session.revision;
  const audio = $('#audio');
  const source = audio.dataset.source ? 'media' : 'monotonic';
  starting = true;
  try {
    if (source === 'media') {
      if (Number.isFinite(audio.duration) && playhead >= audio.duration)
        throw Error('The monitored recording has ended. Seek within it before playing.');
      audio.currentTime = playhead;
      await audio.play();
    }
    if (serial !== playbackStart || revision !== session?.revision) return;
    if (source === 'media' && (audio.paused || audio.ended))
      throw Error('The monitored recording is not playing.');
    playbackClock = { source, now: performance.now(), time: playhead };
    playing = true;
    playhead = readPreviewClock(playbackClock, performance.now(), audio, project().duration_seconds).time;
    updateTransport();
    landmarkEditor?.sync();
    setPlayIcon(true); $('#play').classList.add('playing'); $('#play').setAttribute('aria-label', 'Pause');
    status('Previewing the current project');
    // An immediate first request, then coalesce at animation cadence.
    void refreshFrame();
  } catch (error) {
    if (serial !== playbackStart) return;
    pause();
    showError('Playback could not start: ' + errorMessage(error));
  } finally {
    if (serial === playbackStart) starting = false;
  }
}
let lastAnimationRequest = 0;
function tick(now) {
  if (playing) {
    try {
      const position = readPreviewClock(playbackClock, now, $('#audio'), project().duration_seconds);
      playhead = position.time;
      if (position.stopped) {
        pause({ capture: false });
        if (position.mediaEnded) status('Monitored recording ended · seek to resume');
        void refreshFrame();
      } else {
        updateTransport();
        // Requests may complete slower than rendering cadence. Keep at most
        // one active and one latest request, with no synthetic interpolation.
        if (now - lastAnimationRequest >= 16) { lastAnimationRequest = now; void refreshFrame(); }
      }
    } catch (error) {
      pause({ capture: false });
      showError(error);
    }
  }
  requestAnimationFrame(tick);
}
function eventPoint(event) {
  const bounds = $('#timeline').getBoundingClientRect();
  return { x: (event.clientX - bounds.left) / bounds.width * 900, y: (event.clientY - bounds.top) / bounds.height * 240 };
}
function startDrag(event) {
  landmarkEditor?.clearSelection();
  if (busy || drag || event.button !== 0) return;
  const point = eventPoint(event), item = selected();
  if (point.y <= plot.rulerBottom) { seek(scales().time(point.x)); return; }
  const handleTarget = event.target.closest('[data-map-handle], [data-bezier-handle]');
  if (handleTarget) { startHandleDrag(event, handleTarget.dataset.mapHandle ?? handleTarget.dataset.bezierHandle, 'timeline'); return; }
  const id = event.target.dataset.key;
  if (!id || !item?.editable || !['envelope', 'spline', 'bezier', 'map_path'].includes(item.authored?.kind)) {
    if (!id && selectedKeys.size) {
      selectedKeys.clear(); syncMapSelection(); renderInspector(); renderTimeline();
    }
    return;
  }
  event.preventDefault(); pause();
  if (event.shiftKey) { if (selectedKeys.has(id)) selectedKeys.delete(id); else selectedKeys.add(id); }
  else if (!selectedKeys.has(id)) selectedKeys = new Set([id]);
  if (!selectedKeys.size) { syncMapSelection(); renderInspector(); renderTimeline(); return; }
  const nodes = timelineNodes(item);
  const scale = scales(item);
  drag = { pointerId: event.pointerId, point, original: clone(nodes), keys: clone(nodes), moved: false, selection: clone(selection), scale, revision: session.revision, map: !!item.map, bezier: item.authored.kind === 'bezier', axis: item.axis, spectral: item.spectral, originalFrames: traceFrames, originalPreview: mapPreview.response, selectedIds: [...selectedKeys], requested: 0, previewPending: false, captureTarget: $('#timeline'), surface: 'timeline' };
  if (item.map) {
    traceRequest++; mapPreviewRequest++;
    syncMapSelection();
    drag.point = eventPoint(event);
    if (mapPreview.pinned) drag.viewport = mapPreview.viewport;
    void updateMapDragPreview(drag);
  } else if (drag.bezier) traceRequest++;
  $('#timeline').setPointerCapture(event.pointerId); renderInspector(); renderTimeline();
}

function startHandleDrag(event, key, surface) {
  landmarkEditor?.clearSelection();
  const item = selected();
  if (busy || drag || event.button !== 0 || !(item?.map && mapHasControls(item.path)) && item?.authored?.kind !== 'bezier') return;
  if (surface === 'map' && mapPreview.response?.revision !== session.revision) return;
  const handles = surface === 'map' ? mapPreview.response?.handles : projectedHandles;
  const handle = handles?.find(value => mapHandleKey(value) === key);
  if (!handle) return;
  event.preventDefault(); event.stopPropagation(); pause();
  selectedKeys = new Set([handle.node_id]);
  const captureTarget = surface === 'map' ? $('[data-map-overlay]') : $('#timeline');
  const nodes = timelineNodes(), point = surface === 'map' ? { x: event.clientX, y: event.clientY } : eventPoint(event);
  drag = {
    pointerId: event.pointerId, point, original: clone(nodes), keys: clone(nodes), moved: false,
    selection: clone(selection), scale: scales(), revision: session.revision, map: !!item.map, bezier: !item.map,
    axis: item.axis, spectral: item.spectral, originalFrames: traceFrames, originalPreview: mapPreview.response,
    selectedIds: [...selectedKeys], requested: 0, previewPending: false,
    captureTarget, surface, handle: clone(handle), handleValue: item.map ? mapCoordinates(handle, item.spectral)[item.axis] : handle.physical_value, handleTime: handle.time_seconds,
    handleC: item.map ? clone(handle.c) : null, mapPoint: surface === 'map' ? mapPreview.coordinateAt(event) : null,
    handles: clone(handles), mapNodes: surface === 'map' ? mapPreview.response.nodes : projectedNodes,
  };
  traceRequest++; mapPreviewRequest++;
  syncMapSelection();
  if (mapPreview.pinned) drag.viewport = mapPreview.viewport;
  captureTarget.setPointerCapture(event.pointerId);
  if (item.map) void updateMapDragPreview(drag);
  renderInspector(); renderTimeline();
}

function mapGestureRequest(gesture) {
  if (gesture.mapNode) return {
    revision: gesture.revision, action: 'move_point', axis: mapAxisName(gesture.axis),
    node_id: gesture.mapNode.id, c: clone(gesture.handleC),
  };
  if (gesture.handle) return {
    revision: gesture.revision, action: 'control', axis: mapAxisName(gesture.axis),
    node_id: gesture.handle.node_id, side: gesture.handle.side,
    ...(gesture.surface === 'map' ? { c: clone(gesture.handleC) } : { time_seconds: gesture.handleTime, physical_value: gesture.handleValue }),
  };
  return {
    revision: gesture.revision, action: 'move', axis: mapAxisName(gesture.axis),
    nodes: gesture.keys.map(key => ({ id: key.id, time_seconds: key.time, physical_value: key.value })),
  };
}

function startMapNodeDrag(event, id) {
  landmarkEditor?.clearSelection();
  if (busy || drag || event.button !== 0 || !mapSelection() || mapPreview.response?.revision !== session.revision) return;
  const node = mapPreview.response?.nodes.find(value => value.id === id);
  if (!node) return;
  if (event.altKey && selectedKeys.has(id)) {
    const handles = mapPreview.response.c_path?.version === 'map-path/3' ? mapPreview.response.handles?.filter(handle => handle.node_id === id) : [];
    const handle = handles?.find(value => value.side === 'outgoing') ?? handles?.[0];
    if (handle) { startHandleDrag(event, mapHandleKey(handle), 'map'); return; }
  }
  event.preventDefault(); event.stopPropagation();
  if (event.shiftKey) { selectKey(id, { extend: true }); return; }
  pause(); selectedKeys = new Set([id]);
  const nodes = timelineNodes(), captureTarget = $('[data-map-overlay]');
  drag = {
    pointerId: event.pointerId, point: { x: event.clientX, y: event.clientY },
    original: clone(nodes), keys: clone(nodes), moved: false, selection: clone(selection),
    scale: scales(), revision: session.revision, map: true, axis: selected().axis, spectral: selected().spectral,
    originalFrames: traceFrames, originalPreview: mapPreview.response, selectedIds: [id],
    requested: 0, previewPending: false, captureTarget, surface: 'map', mapNode: clone(node),
    handleC: clone(node.c), mapPoint: mapPreview.coordinateAt(event), viewport: mapPreview.viewport,
    handles: mapPreview.response.handles, mapNodes: mapPreview.response.nodes,
  };
  traceRequest++; mapPreviewRequest++; syncMapSelection();
  captureTarget.setPointerCapture(event.pointerId);
  void updateMapDragPreview(drag); renderInspector(); renderTimeline();
}

async function updateMapDragPreview(gesture) {
  if (gesture.previewPending || drag !== gesture) return;
  gesture.previewPending = true;
  try {
    do {
      const requested = gesture.requested, edit = mapGestureRequest(gesture);
      mapPreview.pending();
      try {
        const draft = gesture.moved ? await request('/api/map-authoring', edit) : {};
        if (drag !== gesture || gesture.revision !== session.revision) return;
        const preview = await request('/api/map-preview', {
          revision: gesture.revision, axis: mapAxisName(gesture.axis), ...mapPreviewCandidate(draft), selected_node_ids: gesture.selectedIds,
          start_seconds: viewStart, end_seconds: viewEnd, points: 420,
          ...(gesture.viewport ? { viewport: gesture.viewport, include_image: false } : {}),
        });
        if (drag !== gesture || gesture.revision !== session.revision) return;
        // The first view is retained for the complete gesture, including when
        // another pointer update arrived while the first raster was loading.
        gesture.viewport ??= preview.viewport;
        gesture.image ??= preview.image;
        if (requested === gesture.requested) {
          mapPreview.update({ ...preview, revision: gesture.revision, ...(!mapPreview.response && gesture.image && !preview.image ? { image: gesture.image } : {}) });
          traceFrames = preview.frames;
          gesture.handles = preview.handles ?? draft.handles ?? [];
          gesture.mapNodes = preview.nodes ?? draft.nodes ?? projectedNodes;
          if (gesture.mapNode) gesture.keys = gesture.mapNodes.map(node => ({ id: node.id, time: node.time_seconds, value: mapCoordinates(node, gesture.spectral)[gesture.axis] }));
          gesture.applied = requested; gesture.lastDraft = draft;
          renderTimeline();
        }
      } catch (error) {
        if (drag !== gesture) return;
        if (requested === gesture.requested) {
          mapPreview.error(error); traceFrames = []; renderTimeline();
          $('#timeline-help').textContent = `Invalid Map edit: ${errorMessage(error)}`;
        }
      }
      if (requested === gesture.requested) break;
    } while (drag === gesture);
  } finally { gesture.previewPending = false; }
}
function bezierGestureRequest(gesture) {
  const values = gesture.handle
    ? { node_id: gesture.handle.node_id, side: gesture.handle.side, time_seconds: gesture.handleTime, physical_value: gesture.handleValue }
    : { nodes: gesture.keys.map(key => ({ id: key.id, time_seconds: key.time, physical_value: key.value })) };
  return bezierRequest(gesture.handle ? 'handle' : 'move', {
    ...values, start_seconds: viewStart, end_seconds: viewEnd, points: 420,
  }, selected(), gesture.revision);
}
async function updateBezierDragPreview(gesture) {
  if (gesture.previewPending || drag !== gesture) return;
  gesture.previewPending = true;
  try {
    do {
      const requested = gesture.requested;
      try {
        const draft = await request('/api/bezier-authoring', bezierGestureRequest(gesture));
        if (drag !== gesture || gesture.revision !== session.revision) return;
        if (requested === gesture.requested) {
          traceFrames = draft.frames;
          gesture.handles = draft.handles;
          gesture.mapNodes = draft.nodes;
          gesture.keys = draft.nodes.map(node => ({ id: node.id, time: node.time_seconds, value: node.physical_value }));
          gesture.applied = requested; gesture.lastDraft = draft;
          renderTimeline();
        }
      } catch (error) {
        if (drag !== gesture) return;
        if (requested === gesture.requested) {
          traceFrames = []; renderTimeline();
          $('#timeline-help').textContent = `Invalid Bézier edit: ${errorMessage(error)}`;
        }
      }
      if (requested === gesture.requested) break;
    } while (drag === gesture);
  } finally { gesture.previewPending = false; }
}
function moveDrag(event) {
  if (!drag || event.pointerId !== drag.pointerId) return;
  if (drag.handle || drag.mapNode) {
    const point = drag.surface === 'map' ? { x: event.clientX, y: event.clientY } : eventPoint(event);
    const dy = point.y - drag.point.y;
    const dx = point.x - drag.point.x;
    if (Math.abs(dx) + Math.abs(dy) < 2 && !drag.moved) return;
    drag.moved = true;
    if (drag.surface === 'map') {
      const c = mapPreview.coordinateAt(event);
      if (!c || !drag.mapPoint) return;
      drag.handleC = (drag.handle ?? drag.mapNode).c.map((value, axis) => value + c[axis] - drag.mapPoint[axis]);
    } else {
      const originalValue = drag.map ? mapCoordinates(drag.handle, drag.spectral)[drag.axis] : drag.handle.physical_value;
      drag.handleValue = drag.scale.value(drag.scale.y(originalValue) + dy);
      drag.handleTime = drag.handle.time_seconds + drag.scale.time(point.x) - drag.scale.time(drag.point.x);
    }
    drag.requested++;
    if (drag.map) void updateMapDragPreview(drag); else void updateBezierDragPreview(drag);
    return;
  }
  const point = eventPoint(event), scale = scales(), item = selected();
  if (Math.abs(point.x - drag.point.x) + Math.abs(point.y - drag.point.y) < 2 && !drag.moved) return;
  drag.moved = true;
  let dt = scale.time(point.x) - scale.time(drag.point.x);
  const chosen = drag.original.filter(key => selectedKeys.has(key.id));
  dt = Math.max(-Math.min(...chosen.map(key => key.time)), Math.min(project().duration_seconds - Math.max(...chosen.map(key => key.time)), dt));
  // Limit the group at unselected neighbors. Equal times are invalid in the
  // document; selection gestures never silently merge or delete nodes.
  for (const key of chosen) {
    for (const other of drag.original.filter(value => !selectedKeys.has(value.id))) {
      if (other.time < key.time) dt = Math.max(dt, other.time - key.time + 1e-7);
      else dt = Math.min(dt, other.time - key.time - 1e-7);
    }
  }
  const dy = point.y - drag.point.y;
  let limitedDy = dy;
  for (const key of chosen) limitedDy = Math.max(plot.top - scale.y(key.value), Math.min(plot.bottom - scale.y(key.value), limitedDy));
  drag.keys = drag.original.map(key => selectedKeys.has(key.id) ? { ...key, time: key.time + dt, value: Math.max(item.bounds.min, Math.min(item.bounds.max, scale.value(scale.y(key.value) + limitedDy))) } : key);
  if (drag.map) { drag.requested++; void updateMapDragPreview(drag); }
  else if (drag.bezier) { drag.requested++; void updateBezierDragPreview(drag); }
  renderTimeline();
}
function endDrag(event, cancel = false) {
  if (!drag || event.pointerId !== drag.pointerId) return;
  const previous = drag; drag = null;
  if (previous.bezier) traceFrames = previous.originalFrames;
  if (previous.map) {
    mapPreview.hide(); traceFrames = previous.originalFrames;
    if (mapPreview.pinned && previous.originalPreview) mapPreview.update(previous.originalPreview);
  }
  if (previous.captureTarget.hasPointerCapture(event.pointerId)) previous.captureTarget.releasePointerCapture(event.pointerId);
  if (cancel || !previous.moved) {
    renderTimeline();
    if (previous.map && !projectedNodes.length) void loadTrace();
    else if (previous.map && mapPreview.pinned) void refreshPinnedMap();
    else if (previous.bezier && !projectedNodes.length) void loadTrace();
    return;
  }
  void transact(async p => {
    const item = selected(p);
    if (previous.map) {
      const verified = previous.applied === previous.requested && previous.lastDraft?.project;
      const result = verified ? previous.lastDraft : await request('/api/map-authoring', mapGestureRequest(previous));
      if (!verified) await request('/api/map-preview', {
        revision: previous.revision, axis: mapAxisName(previous.axis), ...mapPreviewCandidate(result), selected_node_ids: previous.selectedIds,
        start_seconds: viewStart, end_seconds: viewEnd, points: 420, include_image: false,
        ...(previous.viewport ? { viewport: previous.viewport } : {}),
      });
      installMapDraft(p, result);
    } else if (previous.bezier) {
      const verified = previous.applied === previous.requested && previous.lastDraft?.project;
      const result = verified ? previous.lastDraft : await request('/api/bezier-authoring', bezierGestureRequest(previous));
      installBezierDraft(p, result);
    } else if (item.authored.kind === 'spline') {
      const authored = await request('/api/authoring', { revision: session.revision, authored_id: item.authoredId, action: 'move', nodes: previous.keys.map(key => ({ id: key.id, time_seconds: key.time, physical_value: key.value })) });
      setAuthored(p, authored);
    } else item.authored.keys = previous.keys.sort((a, b) => a.time - b.time);
  }, previous.handle ? 'Bézier control point updated' : previous.map ? 'Shared Map nodes moved' : 'Automation nodes moved').then(() => { if (mapPreview.pinned) void refreshPinnedMap(); });
}

function confirmReplace() { return !session?.dirty || window.confirm('This project has unsaved changes. Replace it without saving?'); }
async function openDialog() {
  if (busy || !confirmReplace()) return;
  pause(); $('#saved-files').replaceChildren(empty('Loading saved projects…')); $('#open-dialog').showModal();
  try {
    const result = await request('/api/files');
    const files = Array.isArray(result) ? result : result.files ?? [];
    $('#saved-files').replaceChildren(...files.map(value => {
      const name = typeof value === 'string' ? value : value.name;
      return el('button', { className: 'saved-file', onClick: () => openSaved(name) }, [el('span', { text: name }), el('small', { text: 'Open →' })]);
    }));
    if (!files.length) $('#saved-files').append(empty('No saved projects in this workspace yet.'));
    if (startupRecovery) $('#saved-files').prepend(el('button', { className: 'saved-file', onClick: recoverProject }, [el('span', { text: 'Recover last unsaved project' }), el('small', { text: 'Recovery copy →' })]));
  } catch (error) { $('#saved-files').replaceChildren(empty(errorMessage(error))); }
}
async function recoverProject() {
  if (busy || !confirmReplace()) return;
  pause(); setBusy(true, 'Opening recovery copy…');
  try {
    const next = await request('/api/recover', {});
    startupRecovery = false;
    await accept(next, 'Recovered unsaved project · save to keep this version', { reset: true }); $('#open-dialog').close();
  } catch (error) { showError(error); }
  finally { setBusy(false); }
}
async function openSaved(name) {
  setBusy(true, 'Opening project…');
  try { const next = await request('/api/open-saved', { name }); await accept(next, `Opened ${name}`, { reset: true }); $('#open-dialog').close(); }
  catch (error) { showError(error); }
  finally { setBusy(false); }
}
async function openFile(file) {
  if (!file) return;
  pause(); setBusy(true, `Opening ${file.name}…`);
  try {
    const next = await request('/api/open', undefined, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(file.name) }, body: file });
    await accept(next, `Opened ${file.name}`, { reset: true }); $('#open-dialog').close();
  } catch (error) { showError(error); status('Open failed · current project preserved'); }
  finally { $('#project-file').value = ''; setBusy(false); }
}
function suggestedName() { return `${project().title.replace(/[^a-z0-9._ -]/gi, '').trim() || 'Untitled project'}.fractalsync`; }
function showSaveAs() { $('#save-name').value = session.file_name ?? suggestedName(); $('#save-dialog').showModal(); $('#save-name').select(); }
async function save(name = session.file_name) {
  if (busy || saving) return;
  if (!name) { showSaveAs(); return; }
  pause(); saving = true; setBusy(true, 'Saving project…');
  try {
    const candidate = clone(project()); rememberWorkspace(candidate);
    if (JSON.stringify(candidate.workspace) !== JSON.stringify(project().workspace)) session = await request('/api/update', { project: candidate, revision: session.revision });
    let next;
    try { next = await request('/api/save', { name, revision: session.revision }); }
    catch (error) {
      if (!errorMessage(error).includes('filename already exists') || !window.confirm(`Replace the existing project “${name}”?`)) throw error;
      next = await request('/api/save', { name, revision: session.revision, overwrite: true });
    }
    await accept(next, `Saved ${next.file_name ?? name}`); $('#save-dialog').close();
  } catch (error) { showError(error); status('Save failed · changes remain unsaved'); render(); }
  finally { saving = false; setBusy(false); }
}
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const anchor = el('a', { href: url, download: name }); document.body.append(anchor); anchor.click(); anchor.remove(); setTimeout(() => URL.revokeObjectURL(url), 30000);
}
async function exportProject(kind) {
  if (!kind || busy) return;
  pause();
  if (kind === 'document') {
    const document = clone(project()); rememberWorkspace(document);
    download(new Blob([JSON.stringify(document, null, 2) + '\n'], { type: 'application/json' }), suggestedName());
    status('Downloaded an editable project copy; referenced audio remains external'); return;
  }
  setBusy(true, kind === 'video' ? 'Rendering video… this may take several minutes' : 'Preparing export…');
  try {
    const response = await fetch(`/api/export?kind=${encodeURIComponent(kind)}${kind === 'video' ? '&fps=30&width=1280&height=720' : ''}`);
    if (!response.ok) throw new Error(await response.text());
    const blob = await response.blob();
    const disposition = response.headers.get('Content-Disposition');
    const filename = disposition?.match(/filename="([^"]+)"/)?.[1] ?? `${project().title.replace(/[^a-z0-9._-]/gi, '-')}.${kind === 'portable' ? 'zip' : kind === 'video' ? 'mp4' : 'performance.json'}`;
    download(blob, filename);
    await accept(await request('/api/session'), `${kind === 'portable' ? 'Portable project' : kind === 'video' ? 'Video' : 'Performance data'} exported`);
  } catch (error) { showError(error); status('Export failed'); }
  finally { setBusy(false); }
}
async function importAudio(file, existingId) {
  if (!file || busy) return;
  pause(); setBusy(true, existingId ? 'Checking replacement audio…' : 'Importing audio…');
  try {
    const headers = { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(file.name) };
    if (existingId) headers['X-Asset-Id'] = existingId;
    const result = await request('/api/assets', undefined, { method: 'POST', headers, body: file });
    const next = result.session ?? (result.project ? result : await request('/api/session'));
    const asset = result.asset;
    if (!next.project.assets.some(value => value.id === asset.id)) {
      const candidate = clone(next.project); candidate.assets.push(asset);
      const updated = await request('/api/update', { project: candidate, revision: next.revision });
      activeAudioId = asset.id; await accept(updated, `Imported ${asset.name}`);
    } else { activeAudioId = asset.id; await accept(next, existingId ? `Relinked ${asset.name}` : `Imported ${asset.name}`); }
    if (!existingId) { $('#source-name').value = `${file.name.replace(/\.[^.]+$/, '')} · low`; openSourceDialog('audio_rms'); }
  } catch (error) { showError(error); status(existingId ? 'Relink failed · project unchanged' : 'Audio import failed'); }
  finally { $('#audio-file').value = ''; delete $('#audio-file').dataset.assetId; setBusy(false); }
}
async function prepareAudio() {
  if (busy || preparing) return;
  pause(); preparing = true; setBusy(true, 'Preparing audio analysis…'); renderAssets();
  try {
    const result = await request('/api/prepare', { revision: session.revision });
    const next = result.session ?? (result.project ? result : await request('/api/session'));
    previewSampler.invalidate();
    await accept(next, 'Audio analysis ready');
  } catch (error) { showError(error); status('Audio preparation failed'); }
  finally { preparing = false; setBusy(false); renderAssets(); }
}
function openSourceDialog(kind = 'authored') {
  $('#source-type').value = kind;
  $('#source-asset').replaceChildren(...optionList(project().assets.map(asset => [asset.id, asset.name])));
  if (activeAudioId) $('#source-asset').value = activeAudioId;
  sourceTypeChanged(); $('#source-dialog').showModal();
}
function sourceTypeChanged() {
  const kind = $('#source-type').value, audio = isAudioProvider({ kind }), rhythm = kind === 'audio_rhythm';
  $('#source-audio-fields').hidden = !audio;
  $('#source-asset').disabled = !audio;
  $('#source-rms-fields').hidden = kind !== 'audio_rms';
  $('#source-band').disabled = kind !== 'audio_rms';
  $('#source-rhythm-fields').hidden = !rhythm;
  for (const input of $('#source-rhythm-fields').querySelectorAll('input,select')) {
    input.disabled = !rhythm;
    input.required = rhythm;
  }
  $('#source-hint').textContent = rhythm
    ? 'Select one observed temporal mode in this frequency range. Missing or ambiguous evidence remains visible. Prepare analysis before auditioning.'
    : audio ? 'Causal crossover and RMS analysis of a linked recording. Prepare analysis before auditioning.'
      : 'A normalized 0–1 control with a constant value or an editable Bézier curve.';
}

function openRouteDialog() {
  if (!project().routing.sources.length) { openSourceDialog(); status('Add a source first, then connect it'); return; }
  $('#route-source').replaceChildren(...optionList(project().routing.sources.map(item => [item.id, item.label])));
  $('#route-destination').replaceChildren(...optionList(session.registry.filter(item => item.modulation_eligible).map(item => [item.id, item.label])));
  if (selection.kind === 'source') $('#route-source').value = selection.id;
  if (selection.kind === 'parameter' && descriptor(selection.id)?.modulation_eligible) $('#route-destination').value = selection.id;
  else if (mapSelection()) $('#route-destination').value = 'julia.scale';
  $('#route-dialog').showModal();
}

async function initialize() {
  $('#dismiss-error').onclick = clearError;
  mapPreview = createMapPreview($('#map-preview'));
  $('[data-map-close]').onclick = () => {
    if (drag?.map) endDrag({ pointerId: drag.pointerId }, true);
    selectedKeys.clear(); syncMapSelection(); renderInspector(); renderTimeline();
  };
  $('[data-map-fit]').onclick = () => { if (!drag) void refreshPinnedMap({ fit: true }); };
  $('[data-map-zoom-in]').onclick = () => zoomMapView(.5);
  $('[data-map-zoom-out]').onclick = () => zoomMapView(2);
  const mapOverlay = $('[data-map-overlay]');
  mapOverlay.addEventListener('pointerdown', event => {
    if (!mapPreview.pinned || busy || drag || event.button !== 0) return;
    const handle = event.target.closest('[data-map-handle]');
    if (handle) { startHandleDrag(event, handle.dataset.mapHandle, 'map'); return; }
    const id = event.target.dataset.mapNode;
    if (id) startMapNodeDrag(event, id);
    else { selectedKeys.clear(); syncMapSelection(); renderInspector(); renderTimeline(); }
  });
  mapOverlay.addEventListener('pointermove', moveDrag);
  mapOverlay.addEventListener('pointerup', event => endDrag(event));
  mapOverlay.addEventListener('pointercancel', event => endDrag(event, true));
  mapOverlay.addEventListener('lostpointercapture', event => { if (drag) endDrag(event, true); });
  const activateControl = event => {
    if (!['Enter', ' '].includes(event.key) || busy || drag) return;
    const handle = event.target.closest('[data-map-handle], [data-bezier-handle]');
    const id = handle?.dataset.nodeId ?? event.target.dataset.mapNode ?? event.target.dataset.key;
    if (!id) return;
    event.preventDefault(); event.stopPropagation();
    selectKey(id, { extend: event.shiftKey });
    if (handle) {
      const map = mapSelection(), index = projectedNodes.findIndex(node => node.id === id);
      $(`[aria-label="${map ? 'Map node' : 'Node'} ${index + 1} ${handle.dataset.side} ${map ? mapCoordinateLabel(selected().axis).toLowerCase() : 'value'}"]`)?.focus();
    }
  };
  mapOverlay.addEventListener('keydown', activateControl);
  $('#timeline').addEventListener('keydown', activateControl);
  try { renderer = await createProjectRenderer($('#preview'), { fixedSize: exportMode }); }
  catch (error) { if (exportMode) throw error; showError(error); }
  window.projectCanvas = $('#preview');
  window.projectRenderFrame = async (frame, p, dimensions) => {
    if (!renderer) throw new Error('Julia renderer unavailable');
    renderer.draw(frame, p, dimensions); return true;
  };
  window.projectRendererReady = !!renderer;
  if (exportMode) return;
  landmarkEditor = createLandmarkEditor({
    state: () => ({ session, playhead, busy, playing, drag, frame: lastFrame }),
    request, transact, seek, uid, el, timeLabel, showError, status,
  });

  for (const button of document.querySelectorAll('[data-close]')) button.onclick = () => document.getElementById(button.dataset.close).close();
  $('#new-project').onclick = () => { if (confirmReplace()) { pause(); $('#new-dialog').showModal(); $('#new-title').select(); } };
  $('#open-project').onclick = openDialog;
  $('#browse-project').onclick = () => $('#project-file').click();
  $('#project-file').onchange = event => openFile(event.target.files[0]);
  $('#save-project').onclick = () => save();
  $('#save-as').onclick = showSaveAs;
  $('#recover-project').onclick = recoverProject;
  $('#export').onchange = event => { const kind = event.target.value; event.target.value = ''; void exportProject(kind); };
  $('#save-form').onsubmit = event => { event.preventDefault(); void save($('#save-name').value.trim()); };
  $('#new-form').onsubmit = async event => {
    event.preventDefault(); if (busy) return; setBusy(true, 'Creating project…');
    try { const next = await request('/api/new', { title: $('#new-title').value.trim(), duration_seconds: Number($('#new-duration').value) }); await accept(next, 'New project ready', { reset: true }); $('#new-dialog').close(); }
    catch (error) { showError(error); }
    finally { setBusy(false); }
  };
  $('#project-title').onchange = event => transact(p => { p.title = event.target.value; }, 'Project renamed');
  $('#duration').onchange = event => transact(p => { p.duration_seconds = Number(event.target.value); }, 'Duration updated');
  $('#score-position').onchange = async event => {
    const revision = session.revision;
    try {
      const position = await request('/api/transport', { revision, quarter_notes: Number(event.target.value) });
      if (revision === session.revision) { seek(position.seconds); showMusicalPosition(position); }
    } catch (error) { showError(error); }
  };
  $('#seed-real').onclick = () => choose('parameter', mapLaneIds()[0]);
  $('#seed-imag').onclick = () => choose('parameter', mapLaneIds()[1]);
  $('#shore-permeability').onclick = () => choose('parameter', permeabilityId);
  $('#adopt-sensitivity').onclick = async () => {
    if (await mapEdit('adopt_sensitivity', {}, 'Sensitivity choreography enabled')) choose('parameter', 'julia.scale');
  };
  $('#time').onchange = event => seek(Number(event.target.value));
  $('#scrub').oninput = event => seek(Number(event.target.value));
  $('#rewind').onclick = () => seek(0);
  $('#play').onclick = togglePlay;
  $('#stop').onclick = () => seek(0);
  $('#undo').onclick = () => travelHistory(undoStack, redoStack);
  $('#redo').onclick = () => travelHistory(redoStack, undoStack);
  $('#import-audio').onclick = () => { delete $('#audio-file').dataset.assetId; $('#audio-file').click(); };
  $('#audio-file').onchange = event => importAudio(event.target.files[0], event.target.dataset.assetId);
  $('#audio').addEventListener('loadedmetadata', updateAudioDurationAction);
  $('#audio').addEventListener('emptied', updateAudioDurationAction);
  $('#audio').addEventListener('error', updateAudioDurationAction);
  $('#extend-to-audio').onclick = async () => {
    const duration = Math.ceil($('#audio').duration * 10) / 10;
    if (!Number.isFinite(duration) || duration <= project().duration_seconds || duration > 86400) return;
    if (await transact(p => { p.duration_seconds = duration; }, 'Song extended to the monitored audio')) {
      viewStart = 0; viewEnd = project().duration_seconds; renderTimeline(); void loadTrace();
    }
  };
  $('#prepare-audio').onclick = prepareAudio;
  $('#add-source').onclick = () => { $('#source-name').value = 'Modulation'; openSourceDialog(); };
  $('#source-type').onchange = sourceTypeChanged;
  $('#source-form').onsubmit = async event => {
    event.preventDefault(); const id = uid('source'); const kind = $('#source-type').value;
    if (isAudioProvider({ kind }) && !$('#source-asset').value) { showError('Import an audio asset before adding an audio source.'); return; }
    const result = await transact(p => {
      p.routing.sources.push({ id, label: $('#source-name').value.trim(), port: { kind: 'control', semantic: 'normalized_level', unit: 'normalized_amplitude', bounds: { min: 0, max: 1 } }, clock: { kind: 'song_seconds' }, provenance: { kind: 'live' } });
      const provider = kind === 'authored' ? { kind, value: { kind: 'constant', value: .5 } }
        : kind === 'audio_rhythm' ? {
          kind, asset_id: $('#source-asset').value,
          config: {
            selector: { source_id: 'canonical.temporal-modes', min_hz: Number($('#source-rhythm-min-hz').value), max_hz: Number($('#source-rhythm-max-hz').value), min_confidence: Number($('#source-rhythm-confidence').value) },
            projection: $('#source-rhythm-projection').value,
            smoothing_time_constant_seconds: Number($('#source-rhythm-smoothing-ms').value) / 1000,
          },
        }
          : { kind, asset_id: $('#source-asset').value, band: $('#source-band').value, low_hz: 250, high_hz: 2000, rms_window_seconds: .045, normalization_gain: 4 };
      p.source_bindings.push({ source_id: id, provider });
    }, isAudioProvider({ kind }) ? 'Audio source added · prepare analysis to audition' : 'Authored source added');
    if (result) { $('#source-dialog').close(); choose('source', id); }
  };
  $('#add-route').onclick = openRouteDialog;
  $('#route-form').onsubmit = async event => {
    event.preventDefault(); const id = uid('route');
    const result = await transact(p => {
      const source = p.routing.sources.find(item => item.id === $('#route-source').value);
      const descriptor = session.registry.find(d => d.id === $('#route-destination').value);
      p.routing.routes.push({ id, label: source.label, source_id: source.id, parameter_id: descriptor.id, depth: { parameter_id: `${id}.depth`, label: 'Depth', unit: descriptor.route_depth_unit, bounds: descriptor.preferred_depth_bounds, authored: { kind: 'constant', value: 0 } }, bypassed: false });
    }, 'Connection added at zero depth · set its depth to introduce modulation');
    if (result) { $('#route-dialog').close(); choose('route', id); }
  };
  $('#add-marker').onclick = () => { const label = window.prompt('Marker name', 'Section'); if (label?.trim()) void transact(p => { p.markers.push({ id: uid('marker'), label: label.trim(), time_seconds: playhead }); }, 'Marker added'); };
  $('#fit-view').onclick = () => { viewStart = 0; viewEnd = project().duration_seconds; renderTimeline(); void loadTrace(); };
  $('#timeline').addEventListener('pointerdown', startDrag);
  $('#timeline').addEventListener('pointermove', moveDrag);
  $('#timeline').addEventListener('pointerup', event => endDrag(event));
  $('#timeline').addEventListener('pointercancel', event => endDrag(event, true));
  $('#timeline').addEventListener('lostpointercapture', event => { if (drag) endDrag(event, true); });
  $('#timeline').addEventListener('dblclick', event => { const point = eventPoint(event); if (!event.target.dataset.key && !event.target.closest('[data-map-handle], [data-bezier-handle]') && point.y >= plot.top && point.y <= plot.bottom && point.x >= plot.left && point.x <= plot.right) { const scale = scales(); addKey(scale.time(point.x), scale.value(point.y)); } });
  $('#timeline').addEventListener('wheel', event => {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault(); if (drag) return;
    const point = eventPoint(event), scale = scales(); const center = scale.time(point.x);
    const factor = event.deltaY > 0 ? 1.2 : 1 / 1.2;
    const span = Math.min(project().duration_seconds, Math.max(.1, (viewEnd - viewStart) * factor));
    const ratio = Math.max(0, Math.min(1, (point.x - plot.left) / (plot.right - plot.left)));
    viewStart = Math.max(0, Math.min(project().duration_seconds - span, center - ratio * span)); viewEnd = viewStart + span;
    renderTimeline(); clearTimeout(window.projectZoomTimer); window.projectZoomTimer = setTimeout(() => void loadTrace(), 150);
  }, { passive: false });
  window.addEventListener('keydown', event => {
    const typing = event.target.matches('input,select,textarea,[contenteditable=true]');
    const modifier = event.ctrlKey || event.metaKey;
    if (event.key === 'Escape' && drag) { endDrag({ pointerId: drag.pointerId }, true); return; }
    if (drag) return;
    if (event.key === 'Escape' && mapPreview.pinned && !typing) { selectedKeys.clear(); syncMapSelection(); renderInspector(); renderTimeline(); return; }
    if (modifier && event.key.toLowerCase() === 's') { event.preventDefault(); if (event.shiftKey) showSaveAs(); else void save(); return; }
    if (typing || document.querySelector('dialog[open]')) return;
    if (modifier && event.key.toLowerCase() === 'o') { event.preventDefault(); void openDialog(); }
    else if (modifier && event.key.toLowerCase() === 'n') { event.preventDefault(); $('#new-project').click(); }
    else if (modifier && event.key.toLowerCase() === 'z') { event.preventDefault(); void (event.shiftKey ? travelHistory(redoStack, undoStack) : travelHistory(undoStack, redoStack)); }
    else if (modifier && event.key.toLowerCase() === 'y') { event.preventDefault(); void travelHistory(redoStack, undoStack); }
    else if (event.code === 'Space') { event.preventDefault(); void togglePlay(); }
    else if (event.key === 'Delete' && selectedKeys.size) { event.preventDefault(); deleteKeys(selectedKeys); }
  });
  window.addEventListener('beforeunload', event => { if (session?.dirty || busy) { event.preventDefault(); event.returnValue = ''; } });
  window.addEventListener('blur', () => { if (drag) endDrag({ pointerId: drag.pointerId }, true); });
  window.addEventListener('resize', () => { if (lastFrame) renderer?.draw(lastFrame, project()); landmarkEditor?.resize(); });
  try { const initial = await request('/api/session'); startupRecovery = !!initial.recovery_available; await accept(initial, startupRecovery ? 'An unsaved project is available to recover' : 'Project ready', { reset: true }); }
  catch (error) { showError(error); status('Project could not be opened'); }
  finally { setBusy(false); }
  requestAnimationFrame(tick);
}
initialize().catch(error => { showError(error); status('Workspace initialization failed'); window.projectRendererError = errorMessage(error); });

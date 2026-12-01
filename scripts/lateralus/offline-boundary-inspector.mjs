// Read-only historical export evidence. The host owns playback and identities.
const fields = [
  ['c_re', 'c real', 'parameter units'],
  ['c_im', 'c imaginary', 'parameter units'],
  ['center_re', 'Camera center real', 'Julia-plane units'],
  ['center_im', 'Camera center imaginary', 'Julia-plane units'],
  ['log_zoom', 'Camera log zoom', 'natural log zoom'],
  ['view_rotation_rad', 'Camera rotation', 'unwrapped radians'],
  ['palette_phase_cycles', 'Palette phase', 'unwrapped cycles'],
  ['saturation', 'Saturation', 'linear'],
  ['light_mix', 'Brightness', 'linear'],
  ['offline_style', 'Offline renderer style', 'mix'],
];

function text(tag, value, className) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}

function format(value) {
  // Preserve the full round-trippable stored precision, especially for c at
  // deep zoom; display-only rounding can hide material seed differences.
  return Number.isFinite(value) ? String(value) : 'Unavailable';
}

/** Mount the source-bound, historical export boundary inspector.
 * `activeExportIdentity` may be supplied ONLY after the host has verified
 * both file hashes from actual content; mere metadata is not verification.
 */
export function mountOfflineBoundaryInspector(container, evidence, referenceSha256, activeExportIdentity = null, options = {}) {
  container.replaceChildren();
  container.classList.add('offline-boundary-inspector');
  const requiredHashes = ['reference_sha256', 'matched_export_score_sha256', 'offline_clip_sha256', 'full_hd_clip_sha256'];
  const validHash = hash => typeof hash === 'string' && /^[a-f0-9]{64}$/.test(hash);
  if (!evidence || evidence.kind !== 'frozen_offline_clip_boundary_constraints' ||
      evidence.reference_sha256 !== referenceSha256 || !requiredHashes.every(key => validHash(evidence[key])) ||
      !Array.isArray(evidence.fields) || !fields.every(([key], i) => evidence.fields[i] === key) ||
      evidence.fields.length !== fields.length || !Array.isArray(evidence.nodes) || evidence.nodes.length !== 2 ||
      evidence.nodes.some((n, i) => n.boundary !== ['entry', 'exit'][i] || !Number.isFinite(n.song_seconds) ||
        ['values', 'first_derivative_per_second', 'second_derivative_per_second_squared'].some(k =>
          !Array.isArray(n[k]) || n[k].length !== fields.length || !n[k].every(Number.isFinite)))) {
    container.append(text('p', 'Offline boundary evidence is unavailable or does not match this choreography.', 'offline-warning'));
    return { available: false, identityVerified: false };
  }
  const verified = activeExportIdentity?.contentVerified === true &&
    activeExportIdentity.matchedExportScoreSha256 === evidence.matched_export_score_sha256 &&
    (options.fullHdOnly ? evidence.full_hd_clip_sha256 === activeExportIdentity.offlineClipSha256 : [evidence.offline_clip_sha256, evidence.full_hd_clip_sha256].includes(activeExportIdentity.offlineClipSha256));
  container.append(text('p', (options.label ?? 'Historical matched export') + ': frozen clip handoff constraints', 'offline-heading'));
  container.append(text('p', verified
    ? 'The host verified this matched-export score and offline clip. These nodes constrain the export; they do not edit the clip.'
    : 'Reference evidence only. The active matched-export score and clip have not been verified here. These are not the current live rehearsal settings.', 'offline-warning'));
  container.append(text('p', 'Values, velocity and acceleration come from the original parameter track. Endpoint derivatives are one-sided seven-sample estimates at 30 fps; palette rate and held presentation values are authored constants. Rotation and phase are unwrapped. Zoom is natural log zoom.', 'offline-explanation'));
  const hashes = document.createElement('details');
  hashes.append(text('summary', 'Source identities and renderer settings'));
  for (const [label, value] of [
    ['Matched export score', evidence.matched_export_score_sha256],
    ['Historical clip', evidence.offline_clip_sha256],
    ['Full-HD clip', evidence.full_hd_clip_sha256],
  ]) hashes.append(text('p', `${label}: ${value}`, 'offline-hash'));
  const constants = evidence.offline_renderer_constants || {};
  hashes.append(text('p', `Renderer: ${constants.renderer_precision || 'unknown'}; ${constants.iteration_limit ?? 'unknown'} iterations; palette cycle ${constants.palette_cycle ?? 'unknown'}; CSS palette ${constants.css_palette ?? 'unknown'}.`));
  container.append(hashes);
  for (const node of evidence.nodes) {
    const section = document.createElement('section');
    section.append(text('h4', `${node.boundary === 'entry' ? 'Entry' : 'Exit'} · ${node.song_seconds.toFixed(2)} s · clip frame ${node.clip_frame}`));
    const wrapper = document.createElement('div'); wrapper.className = 'offline-table-wrap';
    const table = document.createElement('table'); table.className = 'offline-table';
    const head = document.createElement('thead');
    const header = document.createElement('tr');
    for (const label of ['Parameter', 'Value', 'Velocity / s', 'Acceleration / s²']) header.append(text('th', label));
    head.append(header); table.append(head);
    const body = document.createElement('tbody');
    fields.forEach(([, label, unit], i) => {
      const row = document.createElement('tr');
      const name = text('th', label); name.title = unit; row.append(name);
      for (const values of [node.values, node.first_derivative_per_second, node.second_derivative_per_second_squared]) row.append(text('td', format(values[i])));
      body.append(row);
    });
    const palette = document.createElement('tr'); palette.append(text('th', 'Palette mode'));
    palette.append(text('td', String(evidence.discrete_palette?.value ?? 'Unavailable')),
      text('td', 'Not applicable'), text('td', 'Not applicable'));
    body.append(palette); table.append(body); wrapper.append(table); section.append(wrapper); container.append(section);
  }
  return { available: true, identityVerified: verified };
}

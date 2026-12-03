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

function mountKnotDraft(container, evidence) {
  const paths=evidence.adjacent_paths;
  const validPaths=Array.isArray(paths) && paths.length===2 && paths.every((path,index)=>
    path.side===['pre','post'][index] && path.interpolation==='piecewise quintic Hermite in declared field spaces' &&
    Array.isArray(path.times) && path.times.length>=2 && path.times.every(Number.isFinite) &&
    path.times.every((t,i)=>i===0||t>path.times[i-1]) && Array.isArray(path.knot_jets) &&
    path.knot_jets.length===path.times.length && path.knot_jets.every(jet=>Array.isArray(jet)&&jet.length===3&&
      jet.every(row=>Array.isArray(row)&&row.length===fields.length&&row.every(Number.isFinite))));
  if(!validPaths || !Number.isInteger(evidence.discrete_palette?.value)) {
    container.append(text('p','Editable handoff path evidence is unavailable.','offline-warning'));
    return;
  }
  // Keep the frozen boundary jets intact and operate on an independent draft.
  const draft={kind:'historical_offline_join_candidate',reference_sha256:evidence.reference_sha256,
    matched_export_score_sha256:evidence.matched_export_score_sha256,
    offline_clip_sha256:evidence.offline_clip_sha256,full_hd_clip_sha256:evidence.full_hd_clip_sha256,
    discrete_palette:evidence.discrete_palette.value,
    adjacent_paths:paths.map(({side,times,knot_jets,interpolation})=>({side,times:[...times],
      knot_jets:knot_jets.map(jet=>jet.map(row=>[...row])),interpolation}))};
  const editor=document.createElement('section');editor.className='offline-knot-draft';
  editor.append(text('h4','Draft historical export handoffs'));
  editor.append(text('p','Edit intermediate values and derivatives. Boundary jets and times stay locked. This draft does not change or preview the live choreography; validate the actual score and clip with the explicit matched-export workflow before rendering.','offline-warning'));
  const controls=document.createElement('div');controls.className='offline-draft-controls';
  const pathLabel=text('label','Handoff '),pathSelect=document.createElement('select');
  pathSelect.setAttribute('aria-label','Handoff path');
  for(const [value,label] of [['0','Before clip'],['1','After clip']]){const option=text('option',label);option.value=value;pathSelect.append(option);}
  pathLabel.append(pathSelect);controls.append(pathLabel);
  const fieldLabel=text('label','Parameter '),fieldSelect=document.createElement('select');
  fieldSelect.setAttribute('aria-label','Handoff parameter');
  fields.forEach(([key,label],index)=>{const option=text('option',label);option.value=String(index);option.dataset.field=key;fieldSelect.append(option);});
  fieldLabel.append(fieldSelect);controls.append(fieldLabel);editor.append(controls);
  const unit=text('p','','offline-explanation');editor.append(unit);
  const wrapper=document.createElement('div');wrapper.className='offline-table-wrap';
  const table=document.createElement('table');table.className='offline-table offline-draft-table';
  const head=document.createElement('thead'),headRow=document.createElement('tr');
  for(const label of ['Time (s)','Value','Velocity / s','Acceleration / s²'])headRow.append(text('th',label));
  head.append(headRow);table.append(head);const body=document.createElement('tbody');table.append(body);wrapper.append(table);editor.append(wrapper);
  const status=text('p','Draft only; no media identity or C² validation has been performed.','offline-explanation');
  status.setAttribute('role','status');editor.append(status);
  const download=text('button','Download draft candidate');download.type='button';download.className='offline-draft-download';editor.append(download);
  const render=()=>{
    body.replaceChildren();const pathIndex=Number(pathSelect.value),fieldIndex=Number(fieldSelect.value),path=draft.adjacent_paths[pathIndex];
    unit.textContent=`${fields[fieldIndex][1]}: ${fields[fieldIndex][2]}. Values are in the source field space.`;
    path.times.forEach((time,knotIndex)=>{
      const row=document.createElement('tr'),locked=knotIndex===0||knotIndex===path.times.length-1;
      row.append(text('th',`${format(time)}${locked?' · locked':''}`));
      for(let order=0;order<3;order++){
        const cell=document.createElement('td'),input=document.createElement('input');
        input.type='number';input.step='any';input.value=format(path.knot_jets[knotIndex][order][fieldIndex]);
        input.readOnly=locked;input.dataset.knot=String(knotIndex);input.dataset.derivative=String(order);
        input.setAttribute('aria-label',`${fields[fieldIndex][1]} ${['value','velocity','acceleration'][order]} at ${format(time)} seconds${locked?' locked':''}`);
        input.addEventListener('change',()=>{
          if(!Number.isFinite(input.valueAsNumber)){
            input.value=format(path.knot_jets[knotIndex][order][fieldIndex]);
            status.textContent='Enter a finite number; the last valid value was restored.';return;
          }
          path.knot_jets[knotIndex][order][fieldIndex]=input.valueAsNumber;
          status.textContent='Draft changed. Export validation and visual review are still required; live choreography is unchanged.';
        });
        cell.append(input);row.append(cell);
      }
      body.append(row);
    });
  };
  pathSelect.addEventListener('change',render);fieldSelect.addEventListener('change',render);
  download.addEventListener('click',()=>{
    const url=URL.createObjectURL(new Blob([JSON.stringify(draft,null,2)+'\n'],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='historical-offline-join-candidate.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  render();container.append(editor);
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
  mountKnotDraft(container, evidence);
  return { available: true, identityVerified: verified };
}

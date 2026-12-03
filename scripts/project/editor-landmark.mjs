// Julia-preview picking and event presentation. Rust owns candidate identity,
// viewport geometry, reference transitions, and release-offset capture.
export function createLandmarkEditor({state, request, transact, seek, uid, el, timeLabel, showError, status}) {
  const $ = selector => document.querySelector(selector);
  const canvas = $('#preview'), overlay = $('#landmark-overlay');
  const picker = $('#landmark-select'), latch = $('#landmark-latch'), release = $('#landmark-release');
  const includeInverse = $('#landmark-include-inverse'), checkPath = $('#landmark-validate');
  const movingChart = $('#landmark-moving-chart');
  let serial = 0, selection = null, selectedId = null, loading = false, checking = false, checked = null;
  const viewport = () => ({width: Math.round(canvas.clientWidth), height: Math.round(canvas.clientHeight)});
  let lastViewport = viewport();
  const labels = {
    marked_fixed_point: 'Marked fixed point',
    marked_opposite_preimage: 'Marked opposite preimage',
    other_fixed_point: 'Other fixed point',
    other_opposite_preimage: 'Other opposite preimage',
    rehearsal_period_two: 'Rehearsal period-two root',
  };
  function ready(s = state()) {
    return !!s.session && !s.busy && !s.playing && !s.drag &&
      s.frame?.time_seconds === s.playhead && $('#preview-state').textContent === 'READY';
  }
  function current(s = state()) {
    const size = viewport();
    return ready(s) && selection?.revision === s.session.revision &&
      selection?.time === s.playhead && selection?.width === size.width && selection?.height === size.height &&
      selection?.includeInverse === includeInverse.checked;
  }
  const isInverse = reference => reference?.kind === 'inverse_branch' || reference?.kind === 'moving_inverse';
  const isTracking = reference => reference?.kind === 'landmark' || isInverse(reference);
  function active(s = state()) {
    return isTracking(s.frame?.camera_tracking?.reference);
  }
  function label(reference) {
    if (reference?.kind === 'moving_inverse') return 'Moving inverse branch · depth ' + reference.branch.word.depth;
    if (reference?.kind === 'inverse_branch') {
      return (reference.branch.anchor === 'marked_fixed_point' ? 'Marked' : 'Other') +
        ' inverse branch · depth ' + reference.branch.depth;
    }
    return reference?.kind === 'landmark' ? labels[reference.landmark] ?? reference.landmark : 'Independent camera';
  }
  const selected = () => selection?.candidates.find(candidate => candidate.id === selectedId);
  function validationText(validation, atlases = []) {
    const disjoint = validation.intervals?.length > 1;
    const prefix = atlases.length ? 'Moving atlas: ' + atlases.reduce((n,a)=>n+a.charts,0) + ' charts · ' : '';
    return prefix + 'Sampled path check: ' + validation.sample_count + ' frames' +
      (disjoint ? ' in ' + validation.intervals.length + ' tracking intervals' : '') + ', ' +
      timeLabel(validation.start_seconds) + ' to ' + timeLabel(validation.end_seconds) +
      ' (at most ' + (validation.max_gap_seconds * 1000).toFixed(1) + ' ms apart' +
      (disjoint ? ' within each interval)' : ')');
  }
  function clearSelection() {
    serial++; selection = null; selectedId = null; loading = false; checking = false; checked = null;
    overlay.replaceChildren(); overlay.hidden = true;
  }
  function renderOverlay() {
    const focusedId = overlay.contains(document.activeElement) ? document.activeElement.dataset.landmarkId : null;
    overlay.replaceChildren();
    overlay.hidden = !current();
    if (overlay.hidden) return 0;
    const width = canvas.clientWidth, height = canvas.clientHeight, min = Math.min(width, height);
    let visible = 0;
    for (const candidate of selection.candidates) {
      const [dx,dy] = candidate.viewport_offset;
      const x = width/2 + min*dx, y = height/2 + min*dy;
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x > width || y > height) continue;
      visible++;
      const button = el('button', {
        type: 'button', className: 'landmark-pick' + (candidate.reference.kind === 'inverse_branch' ? ' inverse-landmark-pick' : ''),
        title: candidate.label + ' · analytic landmark',
        'aria-label': 'Select ' + candidate.label, 'aria-pressed': String(selectedId === candidate.id),
        'data-landmark-id': candidate.id, 'data-landmark-kind': candidate.reference.kind,
        onClick: () => { if (current()) { selectedId = candidate.id; sync(); } },
      });
      button.style.left = x + 'px'; button.style.top = y + 'px';
      overlay.append(button);
    }
    if (focusedId) [...overlay.children].find(b => b.dataset.landmarkId === focusedId)?.focus({preventScroll:true});
    if (selectedId && ![...overlay.children].some(b => b.dataset.landmarkId === selectedId)) selectedId = null;
    return visible;
  }
  function sync() {
    const s = state();
    if (selection && !current(s)) clearSelection();
    const available = ready(s), selecting = current(s);
    const tracking = s.frame?.camera_tracking;
    const transitioning = tracking?.transitioning === true;
    picker.textContent = selecting || loading ? 'Cancel selection' : 'Choose landmark';
    picker.disabled = checking || (!available && !loading && !selecting);
    latch.textContent = active(s) ? 'Retarget' : 'Latch';
    const visible = renderOverlay();
    latch.disabled = checking || !available || transitioning || !selecting || !selectedId;
    release.disabled = checking || !available || transitioning || !active(s);
    includeInverse.disabled = checking || s.busy || s.playing || !!s.drag;
    $('#landmark-planned-release').hidden = !includeInverse.checked;
    $('#landmark-inverse-hint').hidden = !includeInverse.checked;
    $('#landmark-moving-option').hidden = !includeInverse.checked;
    movingChart.disabled = checking || s.busy || s.playing || !!s.drag;
    $('#landmark-release-time').disabled = checking || s.busy || (selectedId && selected()?.reference.kind !== 'inverse_branch');
    checkPath.disabled = checking || !available ||
      !s.session?.project.landmark_camera?.events.some(event => isInverse(event.target));
    checkPath.textContent = checking ? 'Checking path…' : 'Check path';
    if (checked && (checked.revision !== s.session?.revision || checked.time !== s.playhead)) checked = null;
    if (checking) $('#landmark-status').textContent = 'Checking the resolved camera path, including prepared audio Drive…';
    else if (loading) $('#landmark-status').textContent = 'Finding supported landmarks…';
    else if (selecting) $('#landmark-status').textContent = selectedId
      ? 'Selected ' + selected().label + ' · confirm ' + latch.textContent.toLowerCase()
      : visible ? 'Select a highlighted landmark in the Julia preview' : 'No supported landmark is visible at this pose. Zoom out or change c.';
    else if (checked && available) $('#landmark-status').textContent = checked.text;
    else if (s.playing || available) $('#landmark-status').textContent = tracking
      ? (transitioning ? 'Transitioning to ' : 'Reference: ') + label(tracking.reference)
      : 'Independent camera';
    else $('#landmark-status').textContent = 'Pause at a resolved preview frame to edit the camera reference';
  }
  async function choose() {
    if (checking) return;
    if (selection || loading) { clearSelection(); sync(); return; }
    const s = state();
    if (!ready(s)) return;
    const ticket = ++serial, revision = s.session.revision, time = s.playhead;
    const size = viewport(), inverse = includeInverse.checked;
    lastViewport = size;
    loading = true; sync();
    try {
      const result = await request('/api/landmark-authoring', {
        revision, time_seconds: time, action: 'candidates',
        ...(inverse ? {include_inverse:true, viewport_width:size.width, viewport_height:size.height} : {}),
      });
      const next = state();
      const nextSize = viewport();
      if (ticket !== serial || !ready(next) || next.session.revision !== revision || next.playhead !== time ||
          inverse !== includeInverse.checked || size.width !== nextSize.width || size.height !== nextSize.height) return;
      const candidates = result.candidates.map(candidate => ({
        id:candidate.landmark.id, label:candidate.landmark.label, viewport_offset:candidate.viewport_offset,
        reference:{kind:'landmark',landmark:candidate.landmark.id},
      }));
      for (const candidate of result.inverse_catalog?.candidates ?? []) candidates.push({
        id:candidate.id, label:candidate.label, viewport_offset:candidate.viewport_offset,
        reference:{kind:'inverse_branch',branch:candidate.branch},
      });
      selection = { revision, time, ...size, includeInverse:inverse, candidates };
    } catch (error) {
      if (ticket === serial) showError(error);
    } finally {
      if (ticket === serial) { loading = false; sync(); }
    }
  }
  async function author(action) {
    const s = state();
    if (checking || !ready(s) || s.frame?.camera_tracking?.transitioning) return;
    if (action === 'latch' && (!current(s) || !selectedId)) return;
    if (action === 'release' && !active(s)) return;
    const duration = Number($('#landmark-duration').value);
    if (!Number.isFinite(duration) || duration <= 0 || s.playhead + duration > s.session.project.duration_seconds) {
      showError('Choose a positive landmark transition that ends within the project.'); return;
    }
    const payload = {
      revision: s.session.revision, action, time_seconds: s.playhead,
      event_id: uid('landmark'), transition_seconds: duration,
    };
    if (action === 'latch') {
      const reference = selected().reference;
      if (reference.kind === 'inverse_branch') {
        payload.inverse_branch = reference.branch;
        if (movingChart.checked) payload.moving_chart = true;
        const releaseInput = $('#landmark-release-time');
        if (releaseInput.validity.badInput) { showError('Enter a release time in seconds, or leave it blank.'); return; }
        const releaseText = releaseInput.value.trim();
        if (releaseText) {
          const releaseTime = Number(releaseText);
          if (!Number.isFinite(releaseTime) || releaseTime < s.playhead + duration || releaseTime + duration > s.session.project.duration_seconds) {
            showError('Choose a release time after the latch transition and leave room for its release transition within the project.'); return;
          }
          payload.release_time_seconds = releaseTime;
          payload.release_event_id = uid('landmark');
        }
      } else payload.landmark = reference.landmark;
    }
    const message = action === 'release' ? 'Landmark release authored' :
      active(s) ? 'Landmark retarget authored' : 'Landmark latch authored';
    const previousSelection = selection, previousId = selectedId;
    let validation, atlasReports;
    const committed = await transact(async candidate => {
      if (payload.inverse_branch) status('Checking the inverse landmark along the resolved path…');
      const result = await request('/api/landmark-authoring', payload);
      candidate.landmark_camera = result.landmark_camera;
      validation = result.validation; atlasReports = result.atlas_reports;
    }, message);
    if (committed && validation) {
      checked = {revision:state().session.revision, time:s.playhead, text:validationText(validation,atlasReports)};
      status(message + ' · ' + checked.text);
    } else if (!committed && previousSelection) {
      // Keep the choice available after a rejected trajectory check so its
      // release time can be adjusted. current() still rejects stale provenance.
      selection = previousSelection; selectedId = previousId;
    }
    sync();
  }
  async function validatePath() {
    const s = state();
    if (checking || !ready(s) || checkPath.disabled) return;
    clearSelection();
    const ticket = serial, revision = s.session.revision, time = s.playhead;
    checking = true; sync();
    try {
      const result = await request('/api/landmark-authoring', {revision,time_seconds:0,action:'validate_path'});
      const next = state();
      if (ticket !== serial || !ready(next) || next.session.revision !== revision || next.playhead !== time) return;
      checked = {revision,time,text:validationText(result.validation,result.atlas_reports)};
      status(checked.text);
    } catch (error) {
      if (ticket === serial) showError(error);
    } finally {
      if (ticket === serial) { checking = false; sync(); }
    }
  }
  function renderEvents() {
    const container = $('#landmark-events'), events = state().session?.project?.landmark_camera?.events ?? [];
    container.replaceChildren();
    if (!events.length) container.append(el('p', {className:'empty-state', text:'No landmark events'}));
    for (const event of events) {
      const name = isTracking(event.target) ? label(event.target) : 'Release to fixed reference';
      container.append(el('div', {className:'marker-row'}, [
        el('button', {type:'button', className:'list-item', title:'Seek to '+name, onClick:()=>seek(event.time_seconds)}, [
          el('span', {className:'item-symbol', text:'⊙'}),
          el('span', {className:'item-copy'}, [
            el('span', {className:'item-label', text:name}),
            el('span', {className:'item-meta', text:timeLabel(event.time_seconds)+' · '+event.transition_seconds+' s'}),
          ]),
        ]),
        el('button', {type:'button', className:'remove-marker', text:'×', 'aria-label':'Remove landmark event at '+timeLabel(event.time_seconds), onClick:()=>transact(p=>{
          p.landmark_camera.events = p.landmark_camera.events.filter(e=>e.id!==event.id);
          if (!p.landmark_camera.events.length) delete p.landmark_camera;
        },'Landmark event removed')}),
      ]));
    }
    sync();
  }
  picker.onclick = () => void choose();
  latch.onclick = () => void author('latch');
  release.onclick = () => void author('release');
  includeInverse.onchange = () => { clearSelection(); sync(); };
  checkPath.onclick = () => void validatePath();
  window.addEventListener('keydown', event => {
    if (event.key === 'Escape' && (selection || loading)) { clearSelection(); sync(); }
  });
  function resize() {
    const next = viewport();
    if (next.width !== lastViewport.width || next.height !== lastViewport.height) clearSelection();
    lastViewport = next;
    sync();
  }
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(resize).observe(canvas);
  return { clearSelection, sync, renderEvents, resize };
}

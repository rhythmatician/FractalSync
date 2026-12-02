// Julia-preview picking and event presentation. Rust owns candidate identity,
// viewport geometry, reference transitions, and release-offset capture.
export function createLandmarkEditor({state, request, transact, seek, uid, el, timeLabel, showError, status}) {
  const $ = selector => document.querySelector(selector);
  const canvas = $('#preview'), overlay = $('#landmark-overlay');
  const picker = $('#landmark-select'), latch = $('#landmark-latch'), release = $('#landmark-release');
  let serial = 0, selection = null, selectedId = null, loading = false;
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
    return ready(s) && selection?.revision === s.session.revision &&
      selection?.time === s.playhead;
  }
  function active(s = state()) {
    return s.frame?.camera_tracking?.reference?.kind === 'landmark';
  }
  function label(reference) {
    return reference?.kind === 'landmark' ? labels[reference.landmark] ?? reference.landmark : 'Independent camera';
  }
  function clearSelection() {
    serial++; selection = null; selectedId = null; loading = false;
    overlay.replaceChildren(); overlay.hidden = true;
  }
  function renderOverlay() {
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
      const point = candidate.landmark;
      const button = el('button', {
        type: 'button', className: 'landmark-pick', title: point.label + ' · analytic landmark',
        'aria-label': 'Select ' + point.label, 'aria-pressed': String(selectedId === point.id),
        'data-landmark-id': point.id,
        onClick: () => { if (current()) { selectedId = point.id; sync(); } },
      });
      button.style.left = x + 'px'; button.style.top = y + 'px';
      overlay.append(button);
    }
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
    picker.disabled = !available && !loading && !selecting;
    latch.textContent = active(s) ? 'Retarget' : 'Latch';
    const visible = renderOverlay();
    latch.disabled = !available || transitioning || !selecting || !selectedId;
    release.disabled = !available || transitioning || !active(s);
    if (loading) $('#landmark-status').textContent = 'Finding supported landmarks…';
    else if (selecting) $('#landmark-status').textContent = selectedId
      ? 'Selected ' + (labels[selectedId] ?? selectedId) + ' · confirm ' + latch.textContent.toLowerCase()
      : visible ? 'Select a highlighted landmark in the Julia preview' : 'No supported landmark is visible at this pose. Zoom out or change c.';
    else if (s.playing || available) $('#landmark-status').textContent = tracking
      ? (transitioning ? 'Transitioning to ' : 'Reference: ') + label(tracking.reference)
      : 'Independent camera';
    else $('#landmark-status').textContent = 'Pause at a resolved preview frame to edit the camera reference';
  }
  async function choose() {
    if (selection || loading) { clearSelection(); sync(); return; }
    const s = state();
    if (!ready(s)) return;
    const ticket = ++serial, revision = s.session.revision, time = s.playhead;
    loading = true; sync();
    try {
      const result = await request('/api/landmark-authoring', {
        revision, time_seconds: time, action: 'candidates',
      });
      const next = state();
      if (ticket !== serial || !ready(next) || next.session.revision !== revision || next.playhead !== time) return;
      selection = { revision, time, candidates: result.candidates };
    } catch (error) {
      if (ticket === serial) showError(error);
    } finally {
      if (ticket === serial) { loading = false; sync(); }
    }
  }
  async function author(action) {
    const s = state();
    if (!ready(s) || s.frame?.camera_tracking?.transitioning) return;
    if (action === 'latch' && (!current(s) || !selectedId)) return;
    if (action === 'release' && !active(s)) return;
    const duration = Number($('#landmark-duration').value);
    if (!Number.isFinite(duration) || duration <= 0 || s.playhead + duration > s.session.project.duration_seconds) {
      showError('Choose a positive landmark transition that ends within the project.'); return;
    }
    const payload = {
      revision: s.session.revision, action, time_seconds: s.playhead,
      event_id: uid('landmark'), transition_seconds: duration,
      ...(action === 'latch' ? {landmark: selectedId} : {}),
    };
    const message = action === 'release' ? 'Landmark release authored' :
      active(s) ? 'Landmark retarget authored' : 'Landmark latch authored';
    await transact(async candidate => {
      const result = await request('/api/landmark-authoring', payload);
      candidate.landmark_camera = result.landmark_camera;
    }, message);
    sync();
  }
  function renderEvents() {
    const container = $('#landmark-events'), events = state().session?.project?.landmark_camera?.events ?? [];
    container.replaceChildren();
    if (!events.length) container.append(el('p', {className:'empty-state', text:'No landmark events'}));
    for (const event of events) {
      const name = event.target.kind === 'landmark' ? label(event.target) : 'Release to fixed reference';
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
  window.addEventListener('keydown', event => {
    if (event.key === 'Escape' && (selection || loading)) { clearSelection(); sync(); }
  });
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(()=>{ if (selection) sync(); }).observe(canvas);
  return { clearSelection, sync, renderEvents, resize: sync };
}

const rmsOutputs = [
  {band: 'Low', type: 'number', label: 'Low RMS', color: '#76e3ad', y: 100},
  {band: 'Mid', type: 'number', label: 'Mid RMS', color: '#80bdff', y: 190},
  {band: 'High', type: 'number', label: 'High RMS', color: '#ffc27e', y: 280},
];
const typeLabels = {number: 'Number', boolean: 'On/Off', choice: 'Choice'};
const initial = [
  {source: 0, destination: 'seed_real', start: 0, end: 21},
  {source: 1, destination: 'seed_real', start: 15, end: 54},
  {source: 2, destination: 'brightness', start: 5, end: 42},
];
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const seconds = value => {
  const [whole, fraction] = value.toFixed(2).split('.');
  return Math.floor(Number(whole) / 60) + ':' + String(Number(whole) % 60).padStart(2, '0') + '.' + fraction;
};

export function mountPatchbay(panel, grid, rows, jumpToLanes) {
  const destinations = rows.filter(([, , group]) => group !== 'signal' && group !== 'audio')
    .map(([label, parameter, , control], index) => ({
      label,
      id: control?.id ?? parameter,
      type: control?.type ?? 'number',
      y: 46 + index * 25,
    }));
  const destinationsById = new Map(destinations.map(destination => [destination.id, destination]));
  const hiddenControls = new Set(['crossover_low_hz', 'crossover_high_hz']);
  const graphHeight = Math.max(444, destinations.at(-1).y + 17);
  const routes = initial.map(route => ({...route, inputGain: 1}));
  for (const route of routes) {
    const output = rmsOutputs[route.source];
    const destination = destinationsById.get(route.destination);
    if (!output || !destination || output.type !== destination.type) {
      throw new Error('Incompatible patch bay route to ' + route.destination);
    }
  }
  const expanded = new Set();
  const cableLabel = route => rmsOutputs[route.source].label + ' → ' + destinationsById.get(route.destination).label;
  let time = 0;
  let selected = -1;
  let duration = 0;
  let scale = 1;
  let drag;
  let activeKey;
  let bridgeWindows = [];
  let pitchTrace;
  function fades(route) {
    const [outgoing, incoming] = routes;
    const overlap = Math.max(0, Math.min(outgoing.end, incoming.end) - Math.max(outgoing.start, incoming.start));
    const length = route.end - route.start;
    if (overlap > 0 && outgoing.start < incoming.start && outgoing.end < incoming.end) {
      const edge = Math.min(0.5, length - overlap);
      if (route === incoming) return {in: overlap, out: edge};
      if (route === outgoing) return {in: edge, out: overlap};
    }
    const edge = Math.min(0.5, length / 2);
    return {in: edge, out: edge};
  }

  function gainAt(route, at) {
    if (at <= route.start || at >= route.end) return 0;
    const fade = fades(route);
    return route.inputGain * Math.min(1, (at - route.start) / fade.in, (route.end - at) / fade.out);
  }

  const cables = routes.map((route, index) => {
    const from = rmsOutputs[route.source].y;
    const to = destinationsById.get(route.destination).y;
    const path = 'M285 ' + from + ' C317 ' + from + ',324 ' + to + ',355 ' + to;
    return `<g class="patch-cable" data-cable="${index}" role="button" tabindex="0" aria-label="${cableLabel(route)}" style="--wire:${rmsOutputs[route.source].color}">
      <title>${cableLabel(route)} · Open Routing row</title><path class="patch-hit" d="${path}"/><path class="patch-wire" d="${path}"/>
    </g>`;
  }).join('');
  panel.innerHTML = `<div class="patch-heading"><h2 id="patchbay-title">Routing patch bay</h2><span>Prototype data</span>
      <details class="patch-controls-menu"><summary>Controls</summary><div>
        ${destinations.map(({id, label}) => `<label><input type="checkbox" value="${id}" ${hiddenControls.has(id) ? '' : 'checked'}> ${label}</label>`).join('')}
      </div></details></div>
    <p class="muted">The crossover splits the studio mix into three bands. RMS measures each band. Sample routes follow the playhead. Timing edits are for this session and leave rehearsal playback as recorded.</p>
    <div class="patch-graph-scroll"><svg class="patch-graph" viewBox="0 0 567 ${graphHeight}" role="group" aria-label="Crossover and RMS, CycleBank, and offline bass pitch tracking">
      <text class="patch-caption" x="13" y="22">Audio analysis</text><text class="patch-caption" x="366" y="22">Controls</text>
      ${cables}
      <path class="patch-analysis-link" d="M77 190 H93"/>
      <g data-jump="signal:studio_mix" role="button" tabindex="0" aria-label="Jump to Studio mix waveform"><rect x="4" y="174" width="73" height="32" rx="5"/><text x="40.5" y="194" text-anchor="middle">Studio mix</text></g>
      <g data-jump="crossover_low_hz crossover_high_hz" role="button" tabindex="0" aria-label="Jump to crossover thresholds"><rect x="93" y="57" width="107" height="244" rx="6"/>
        <text x="105" y="77">Crossover</text>
        <path class="patch-cutoff-line" d="M105 145 H190 M105 235 H190"/>
        <text class="patch-cutoff" x="111" y="140" data-cutoff="low">180 Hz</text>
        <text class="patch-cutoff" x="111" y="230" data-cutoff="high">1,600 Hz</text>
        ${rmsOutputs.map(output => `<g><text x="191" y="${output.y + 4}" text-anchor="end">${output.band}</text>
          <circle class="patch-band-port" cx="200" cy="${output.y}" r="3.5"/></g>`).join('')}
      </g>
      ${rmsOutputs.map(output => `<g role="group" data-output-type="${output.type}" aria-label="${output.band} crossover output feeds RMS">
        <path class="patch-analysis-link" d="M200 ${output.y} H242"/>
        <rect x="242" y="${output.y - 13}" width="43" height="26" rx="4"/>
        <text x="263.5" y="${output.y + 4}" text-anchor="middle">RMS</text>
        <circle fill="${output.color}" cx="285" cy="${output.y}" r="4"/>
      </g>`).join('')}
      ${destinations.map(destination => `<g data-control="${destination.id}" data-input-type="${destination.type}" data-jump="${destination.id}" role="button" tabindex="0" aria-label="${destination.label}, ${typeLabels[destination.type]}" class="patch-destination ${(destination.id === 'zoom' || routes.some(route => route.destination === destination.id)) ? 'has-route' : ''}"><rect x="355" y="${destination.y - 10}" width="177" height="20" rx="4"/>
        <text x="366" y="${destination.y + 4}">${destination.label}</text>
        <circle class="patch-input-port" cx="355" cy="${destination.y}" r="4"/><title>${destination.label} · ${typeLabels[destination.type]}</title></g>`).join('')}
      <g class="patch-evidence" data-evidence="cyclebank" data-jump="zoom" role="button" tabindex="0" aria-label="Studio mix feeds CycleBank, whose phase drives bridge zoom">
        <title>Select a bridge Camera zoom cell to edit its breathing gain.</title>
        <path class="patch-analysis-link" d="M84 190 V350 H148"/>
        <path class="patch-phase-route" d="M285 350 C344 350,300 46,355 46"><title>Active · CycleBank phase → Camera zoom</title></path>
        <rect x="148" y="337" width="137" height="26" rx="4"/>
        <text x="216.5" y="354" text-anchor="middle">CycleBank</text>
      </g>
      <g class="patch-evidence" data-evidence="pitch" data-jump="signal:bass_contour_provisional" role="button" tabindex="0" aria-label="Offline bass pitch tracking, timeline only">
        <title>Provisional offline bass contour displayed in the timeline.</title>
        <path class="patch-analysis-link" d="M132 396 H148"/>
        <rect x="4" y="383" width="128" height="26" rx="4"/>
        <text x="68" y="400" text-anchor="middle">Bass audio</text>
        <rect x="148" y="383" width="137" height="26" rx="4"/>
        <text x="216.5" y="400" text-anchor="middle">Pitch tracking</text>
        <text class="patch-caption" x="216.5" y="426" text-anchor="middle">Contour (timeline only)</text>
      </g>
    </svg></div>
    <form class="patch-gain-editor" popover>
      <label>Input gain <input type="number" step="any" required></label>
      <button type="submit">Apply</button>
    </form>`;

  const workspace = panel.parentElement;
  const timeline = grid.closest('.gridwrap');
  function divider(axis, label, target, resize) {
    const handle = document.createElement('button');
    handle.type = 'button';
    handle.className = 'patch-divider patch-divider-' + axis;
    handle.setAttribute('aria-label', label);
    handle.title = label + ' by dragging or using arrow keys';
    if (axis === 'height') workspace.after(handle);
    else target.before(handle);
    const coordinate = event => axis === 'width' ? event.clientX : event.clientY;
    let gesture;
    handle.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      gesture = {id: event.pointerId, position: coordinate(event), apply: resize()};
      handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener('pointermove', event => {
      if (gesture?.id === event.pointerId) gesture.apply(coordinate(event) - gesture.position);
    });
    handle.addEventListener('lostpointercapture', () => { gesture = undefined; });
    handle.addEventListener('keydown', event => {
      const [back, forward] = axis === 'width' ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'];
      if (event.key !== back && event.key !== forward) return;
      event.preventDefault();
      resize()(event.key === back ? -20 : 20);
    });
  }
  divider('width', 'Resize preview and patch bay', panel, () => {
    const width = panel.offsetWidth;
    return delta => workspace.style.setProperty('--patch-width',
      clamp(width - delta, 280, workspace.clientWidth - 300) + 'px');
  });
  divider('height', 'Resize top panes and timeline', timeline, () => {
    const top = panel.offsetHeight;
    const bottom = timeline.offsetHeight;
    return delta => {
      const shift = clamp(delta, 200 - top, Math.max(0, bottom - 130));
      workspace.style.setProperty('--pane-height', top + shift + 'px');
      timeline.style.height = bottom - shift + 'px';
      timeline.style.maxHeight = 'none';
    };
  });

  const editor = panel.querySelector('.patch-gain-editor');
  const gainInput = editor.querySelector('input');
  let gainIndex;
  editor.addEventListener('submit', event => {
    event.preventDefault();
    if (!Number.isFinite(gainInput.valueAsNumber)) return;
    routes[gainIndex].inputGain = gainInput.valueAsNumber;
    editor.hidePopover();
    updateTiming();
  });

  const graph = panel.querySelector('.patch-graph');
  function showControls() {
    let count = 0;
    for (const destination of destinations) {
      const node = graph.querySelector('[data-control="' + destination.id + '"]');
      const hidden = hiddenControls.has(destination.id);
      node.toggleAttribute('hidden', hidden);
      if (hidden) continue;
      const y = 46 + count++ * 25;
      node.setAttribute('transform', 'translate(0 ' + (y - destination.y) + ')');
      for (const [index, route] of routes.entries()) {
        if (route.destination !== destination.id) continue;
        const from = rmsOutputs[route.source].y;
        const path = 'M285 ' + from + ' C317 ' + from + ',324 ' + y + ',355 ' + y;
        graph.querySelectorAll('[data-cable="' + index + '"] path').forEach(node => node.setAttribute('d', path));
      }
      if (destination.id === 'zoom') {
        graph.querySelector('.patch-phase-route').setAttribute('d', 'M285 350 C344 350,300 ' + y + ',355 ' + y);
      }
    }
    for (const [index, route] of routes.entries()) {
      graph.querySelector('[data-cable="' + index + '"]').toggleAttribute('hidden', hiddenControls.has(route.destination));
    }
    graph.querySelector('.patch-phase-route').toggleAttribute('hidden', hiddenControls.has('zoom'));
    graph.setAttribute('viewBox', '0 0 567 ' + Math.max(444, 38 + count * 25));
  }
  panel.querySelector('.patch-controls-menu').addEventListener('change', event => {
    const input = event.target;
    if (input.checked) hiddenControls.delete(input.value);
    else hiddenControls.add(input.value);
    showControls();
  });
  showControls();

  const cutoffLabels = [...panel.querySelectorAll("[data-cutoff]")];
  const cutoffFormat = new Intl.NumberFormat("en-US", {maximumFractionDigits: 1});
  const cableNodes = [...panel.querySelectorAll('[data-cable]')];

  const phase = panel.querySelector('[data-evidence="cyclebank"]');
  const pitch = panel.querySelector('[data-evidence="pitch"]');

  function refresh() {
    const phaseActive = bridgeWindows.some(window => time >= window.start && time < window.end);
    const pitchActive = pitchTrace && time >= pitchTrace.start && time < pitchTrace.end;
    phase.classList.toggle('is-active', phaseActive);
    pitch.classList.toggle('is-active', Boolean(pitchActive));
    const gains = routes.map(route => gainAt(route, time));
    const active = gains.map(gain => gain !== 0);
    cableNodes.forEach((node, index) => {
      const route = routes[index];
      const level = route.inputGain === 0 ? 0 : Math.abs(gains[index] / route.inputGain);
      node.style.setProperty('--patch-level', 0.28 + 0.72 * level);
    });
    const key = active.join(',') + selected + phaseActive;
    if (key === activeKey) return;
    activeKey = key;
    cableNodes.forEach((node, index) => {
      node.classList.toggle('is-active', active[index]);
      node.classList.toggle('is-selected', index === selected);
      node.setAttribute('aria-pressed', String(index === selected));
    });
    grid.querySelectorAll('[data-strip]').forEach(strip => {
      const index = Number(strip.dataset.strip);
      strip.classList.toggle('is-active', active[index]);
      strip.classList.toggle('is-selected', index === selected);
      strip.querySelector('.patch-move').setAttribute('aria-pressed', String(index === selected));
    });
  }

  function updateTiming() {
    const start = Math.max(routes[0].start, routes[1].start);
    const end = Math.min(routes[0].end, routes[1].end);
    grid.querySelectorAll('[data-strip]').forEach(strip => {
      const route = routes[Number(strip.dataset.strip)];
      strip.style.left = route.start * scale + 'px';
      strip.style.width = (route.end - route.start) * scale + 'px';
      const fade = fades(route);
      strip.style.setProperty('--fade-in', fade.in * scale + 'px');
      strip.style.setProperty('--fade-out', fade.out * scale + 'px');
      const gainButton = strip.querySelector('[data-edit-gain]');
      gainButton.title = 'Edit Input gain (' + route.inputGain + ')';
      const timing = cableLabel(route) + ' · ' + seconds(route.start) + '–' + seconds(route.end)
        + (route.destination === 'seed_real' && end > start ? ' · Crossfade ' + seconds(start) + '–' + seconds(end) : '');
      const fadeDetails = ' · Input gain ' + route.inputGain + ' · Fade in ' + fade.in.toFixed(2) + ' s · Fade out ' + fade.out.toFixed(2) + ' s';
      for (const button of strip.querySelectorAll('[data-part]')) {
        const action = button.dataset.part === 'move' ? 'Move strip' : 'Trim ' + button.dataset.part;
        button.title = timing + fadeDetails + ' · ' + action + ' by dragging or using ←/→ (0.5 s)';
        button.setAttribute('aria-description', button.title);
      }
    });
    const overlap = grid.querySelector('.patch-overlap');
    if (overlap) {
      overlap.hidden = start >= end;
      overlap.style.left = start * scale + 'px';
      overlap.style.width = Math.max(0, end - start) * scale + 'px';
    }
    refresh();
  }

  function setExpanded(id, open) {
    if (open) expanded.add(id);
    else expanded.delete(id);
    const row = grid.querySelector('[data-routing="' + id + '"]');
    if (!row) return;
    row.classList.toggle('is-open', open);
    row.querySelector('button').setAttribute('aria-expanded', String(open));
  }

  function select(index, reveal = false) {
    selected = index;
    if (reveal) {
      setExpanded(destinationsById.get(routes[index].destination).id, true);
      grid.querySelector('[data-strip="' + index + '"]')?.scrollIntoView({block: 'nearest', inline: 'center'});
    }
    updateTiming();
  }

  panel.querySelector('.patch-graph').addEventListener('click', event => {
    const node = event.target.closest('[data-jump]');
    if (node) {
      if (event.type === 'click' || ['Enter', ' '].includes(event.key)) {
        event.preventDefault();
        jumpToLanes(node.dataset.jump.split(' '));
      }
      return;
    }
    const cable = event.target.closest('[data-cable]');
    if (cable) select(Number(cable.dataset.cable), true);
  });
  panel.querySelector('.patch-graph').addEventListener('keydown', event => {
    const node = event.target.closest('[data-jump]');
    if (node) {
      if (event.type === 'click' || ['Enter', ' '].includes(event.key)) {
        event.preventDefault();
        jumpToLanes(node.dataset.jump.split(' '));
      }
      return;
    }
    const cable = event.target.closest('[data-cable]');
    if (cable && ['Enter', ' '].includes(event.key)) {
      event.preventDefault();
      select(Number(cable.dataset.cable), true);
      grid.querySelector('[data-strip="' + cable.dataset.cable + '"] .patch-move')?.focus({preventScroll:true});
    }
  });

  function setTiming(index, part, original, delta) {
    const route = routes[index];
    const length = original.end - original.start;
    if (part === 'move') {
      route.start = clamp(original.start + delta, 0, duration - length);
      route.end = route.start + length;
    } else if (part === 'start') {
      route.start = clamp(original.start + delta, 0, original.end - 0.5);
    } else {
      route.end = clamp(original.end + delta, original.start + 0.5, duration);
    }
    updateTiming();
  }

  grid.addEventListener('click', event => {
    const toggle = event.target.closest('[data-toggle-routing]');
    if (toggle) setExpanded(toggle.dataset.toggleRouting, !expanded.has(toggle.dataset.toggleRouting));
    const strip = event.target.closest('[data-strip]');
    if (!strip) return;
    const index = Number(strip.dataset.strip);
    select(index);
    const gainButton = event.target.closest('[data-edit-gain]');
    if (gainButton) {
      gainIndex = index;
      gainInput.value = routes[index].inputGain;
      editor.showPopover();
      const bounds = gainButton.getBoundingClientRect();
      editor.style.left = clamp(bounds.left, 0, Math.max(0, window.innerWidth - editor.offsetWidth)) + 'px';
      editor.style.top = clamp(bounds.bottom + 4, 0, Math.max(0, window.innerHeight - editor.offsetHeight)) + 'px';
      gainInput.focus();
    }
  });
  grid.addEventListener('pointerdown', event => {
    const handle = event.target.closest('[data-part]');
    if (!handle || event.button !== 0) return;
    const index = Number(handle.closest('[data-strip]').dataset.strip);
    select(index);
    drag = {index, part: handle.dataset.part, original: {...routes[index]}, x: event.clientX, pointer: event.pointerId};
    handle.setPointerCapture(event.pointerId);
  });
  grid.addEventListener('pointermove', event => {
    if (drag?.pointer !== event.pointerId) return;
    const delta = Math.round((event.clientX - drag.x) / scale * 10) / 10;
    setTiming(drag.index, drag.part, drag.original, delta);
  });
  grid.addEventListener('lostpointercapture', event => {
    if (drag?.pointer === event.pointerId) drag = undefined;
  });
  grid.addEventListener('keydown', event => {
    const handle = event.target.closest('[data-part]');
    if (!handle || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    const index = Number(handle.closest('[data-strip]').dataset.strip);
    select(index);
    setTiming(index, handle.dataset.part, routes[index], event.key === 'ArrowLeft' ? -0.5 : 0.5);
  });

  refresh();
  return {
    setEvidence(windows, contour) {
      bridgeWindows = windows;
      pitchTrace = contour;
      refresh();
    },
    updateTime(value, cutoffs) {
      time = value;
      cutoffs?.forEach((cutoff, index) => {
        const label = cutoffLabels[index];
        const text = cutoffFormat.format(cutoff) + " Hz";
        if (label.textContent !== text) label.textContent = text;
      });
      refresh();
    },
    mountLanes(rows, songDuration, pixelsPerSecond) {
      duration = songDuration;
      scale = pixelsPerSecond;
      for (const destination of destinations) {
        if (!routes.some(route => route.destination === destination.id)) continue;
        const rowIndex = rows.findIndex(([, id]) => id === destination.id);
        const control = grid.querySelector('[data-row="' + rowIndex + '"]')?.parentElement;
        if (!control) continue;
        const row = document.createElement('tr');
        row.className = 'patch-row';
        row.dataset.group = control.dataset.group;
        row.dataset.routing = destination.id;
        row.hidden = control.hidden;
        row.innerHTML = `<th scope="row"><button class="patch-toggle" data-toggle-routing="${destination.id}" aria-controls="patch-track-${destination.id}" aria-label="${destination.label} Routing" title="Show or hide timing strips">Routing</button></th>
          <td colspan="${control.cells.length - 1}"><div class="patch-track" id="patch-track-${destination.id}" style="--second:${scale}px">
          ${destination.id === 'seed_real' ? '<div class="patch-overlap" aria-hidden="true"></div>' : ''}
          ${routes.map((route, index) => {
            if (route.destination !== destination.id) return '';
            const output = rmsOutputs[route.source];
            const track = destination.id === 'seed_real' ? index : 0;
            return `<div class="patch-strip" data-strip="${index}" style="--wire:${output.color};--track:${track}">
              <button class="patch-move" data-part="move" aria-label="Move ${cableLabel(route)}">${output.label}</button>
              <span class="patch-fade" aria-hidden="true"></span>
              <button type="button" class="patch-gain" data-edit-gain aria-label="Edit Input gain for ${cableLabel(route)}">×</button>
              <button class="patch-handle is-start" data-part="start" aria-label="Adjust start of ${cableLabel(route)}"></button>
              <button class="patch-handle is-end" data-part="end" aria-label="Adjust end of ${cableLabel(route)}"></button>
            </div>`;
          }).join('')}</div></td>`;
        control.after(row);
        setExpanded(destination.id, expanded.has(destination.id));
      }
      activeKey = undefined;
      updateTiming();
    },
  };
}

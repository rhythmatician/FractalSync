// Presentation only. Rust supplies the evaluated stack bounds, Map path, and
// Mandelbrot raster. No curve, response-frame, or fractal evaluator lives here.
const COLORS = { authored: '#77a9d3', scale: '#cc745b', turn: '#81b977', twist: '#81b977', correction: '#bd88c8' };
const FALLBACK_COLORS = ['#d8b66a', '#72b7b4', '#d08bac', '#a3a9dc'];
const finitePair = pair => Array.isArray(pair) && pair.length === 2 && pair.every(Number.isFinite);

export const mapAxis = id => ['julia.seed_real', 'julia.scale'].includes(id) ? 0 : ['julia.seed_imag', 'julia.twist'].includes(id) ? 1 : null;
export const mapLayerColor = (layer, index = 0) => COLORS[layer.axis] ?? FALLBACK_COLORS[index % FALLBACK_COLORS.length];
export const mapHandleKey = handle => `${handle.node_id}:${handle.side}`;

// All views render the actual control points projected by Rust. The callbacks
// only turn their coordinates into pixels; curve geometry stays in the compiler.
export function renderMapHandles(group, { handles, nodes, selectedIds, point, anchorPoint, svgEl, interactive = true, scalar = false }) {
  for (const handle of handles ?? []) {
    if (!selectedIds.has(handle.node_id)) continue;
    const node = nodes.find(value => value.id === handle.node_id);
    if (!node || (scalar ? !Number.isFinite(handle.physical_value) : !finitePair(handle.c))) continue;
    const anchor = anchorPoint(node), grip = point(handle);
    if (![...anchor, ...grip].every(Number.isFinite)) continue;
    const collapsed = Math.abs(anchor[0] - grip[0]) + Math.abs(anchor[1] - grip[1]) < .01;
    const gripSize = collapsed ? 14 : 7;
    const control = svgEl('g', {
      class: 'bezier-handle', [scalar ? 'data-bezier-handle' : 'data-map-handle']: mapHandleKey(handle),
      'data-node-id': handle.node_id, 'data-side': handle.side,
      role: 'button', tabindex: interactive ? 0 : -1,
      'aria-label': `${handle.side === 'incoming' ? 'Incoming' : 'Outgoing'} Bézier handle for ${scalar ? '' : 'Map '}node ${nodes.indexOf(node) + 1}`,
    });
    control.append(svgEl('line', { class: 'map-handle-line', x1: anchor[0], y1: anchor[1], x2: grip[0], y2: grip[1] }));
    control.append(svgEl('rect', { class: 'map-handle-hit', x: grip[0] - 9, y: grip[1] - 9, width: 18, height: 18 }));
    control.append(svgEl('rect', { class: `map-handle-grip${collapsed ? ' collapsed' : ''}`, x: grip[0] - gripSize / 2, y: grip[1] - gripSize / 2, width: gripSize, height: gripSize }));
    control.append(svgEl('title', {}, `${handle.side === 'incoming' ? 'Incoming' : 'Outgoing'} control point · drag to shape the path`));
    group.append(control);
  }
}

// Each outline comes directly from the evaluator's before/after coordinates.
// Even-odd filling handles a band's sign crossing without inventing a positive
// contribution or changing the order in which the runtime resolved its routes.
export function stackAreaPath(frames, readBounds, scale, start, end) {
  let before = [], after = [], result = '';
  const flush = () => {
    if (before.length > 1) result += `M${before.join(' L')} L${after.reverse().join(' L')} Z `;
    before = []; after = [];
  };
  for (const frame of frames) {
    const bounds = readBounds(frame);
    if (frame.time_seconds < start || frame.time_seconds > end || !finitePair(bounds)) { flush(); continue; }
    const x = scale.x(frame.time_seconds), low = scale.y(bounds[0]), high = scale.y(bounds[1]);
    if (![x, low, high].every(Number.isFinite)) { flush(); continue; }
    before.push(`${x.toFixed(2)},${low.toFixed(2)}`);
    after.push(`${x.toFixed(2)},${high.toFixed(2)}`);
  }
  flush();
  return result;
}

export function renderMapStack(group, { frames, axis, spectral = false, scale, start, end, svgEl, routes = [] }) {
  const projection = frame => spectral ? frame.scale_twist_projection : frame.c_projection;
  const parameterId = spectral ? axis === 0 ? 'julia.scale' : 'julia.twist' : axis === 0 ? 'julia.seed_real' : 'julia.seed_imag';
  group.append(svgEl('path', {
    class: 'authored-area', 'fill-rule': 'evenodd',
    d: stackAreaPath(frames, frame => [0, projection(frame)?.authored?.[axis] ?? frame.authored?.[parameterId]], scale, start, end),
  }));
  const layers = new Map();
  for (const frame of frames) for (const layer of projection(frame)?.contributions ?? []) if ((!spectral || layer.axis === (axis === 0 ? 'scale' : 'twist')) && !layers.has(layer.route_id)) layers.set(layer.route_id, layer);
  for (const [index, layer] of [...layers.values()].entries()) {
    const path = svgEl('path', {
      class: 'drive-area',
      'data-layer': layer.route_id, 'data-port': layer.axis, fill: mapLayerColor(layer, index), 'fill-rule': 'evenodd',
      d: stackAreaPath(frames, frame => {
        const evaluated = projection(frame)?.contributions?.find(value => value.route_id === layer.route_id);
        return [evaluated?.lower?.[axis], evaluated?.upper?.[axis]];
      }, scale, start, end),
    });
    path.append(svgEl('title', {}, `${routes.find(route => route.id === layer.route_id)?.label ?? layer.route_id} · ${layer.axis === 'scale' ? 'Scale' : layer.axis === 'twist' ? 'Twist' : 'Turn'}`));
    group.append(path);
  }
  if (!spectral && frames.some(frame => frame.c_projection?.correction?.some(value => value !== 0))) {
    const correction = svgEl('path', { class: 'drive-area correction-area', 'data-layer': 'geometric-correction', fill: COLORS.correction, 'fill-rule': 'evenodd', d: stackAreaPath(frames, frame => {
      const result = frame.c_projection;
      return [result?.contributions?.at(-1)?.upper?.[axis] ?? result?.authored?.[axis], result?.resolved?.[axis]];
    }, scale, start, end) });
    correction.append(svgEl('title', {}, 'Geometric correction'));
    group.append(correction);
  }
  return [...layers.values()];
}

export function createMapPreview(container) {
  const canvas = container.querySelector('canvas');
  const overlay = container.querySelector('[data-map-overlay]');
  const caption = container.querySelector('[data-map-caption]');
  const notice = container.querySelector('[data-map-notice]');
  const close = container.querySelector('[data-map-close]');
  const fit = container.querySelector('[data-map-fit]');
  const svgEl = (tag, attrs = {}, text = '') => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    return node;
  };
  let baseImage = null;
  let lastResponse = null;
  let selected = new Set();
  let active = false;
  let pinned = false;

  function reflectPinned() {
    container.dataset.pinned = String(pinned);
    close.hidden = !pinned;
    fit.hidden = !pinned;
    overlay.setAttribute('aria-hidden', String(!pinned));
  }

  function draw(response) {
    if (!active || !response?.viewport) return;
    const raster = response.image;
    if (raster) {
      if (raster.rgba?.length !== raster.width * raster.height * 4) throw new Error('The Map preview returned an invalid raster.');
      canvas.width = raster.width; canvas.height = raster.height;
      baseImage = new ImageData(new Uint8ClampedArray(raster.rgba), raster.width, raster.height);
    }
    if (!baseImage) return;
    const ctx = canvas.getContext('2d');
    ctx.putImageData(baseImage, 0, 0);
    const { min_re, max_re, min_im, max_im } = response.viewport;
    const point = c => [(c[0] - min_re) / (max_re - min_re) * canvas.width, (max_im - c[1]) / (max_im - min_im) * canvas.height];
    overlay.replaceChildren();
    overlay.setAttribute('viewBox', `0 0 ${canvas.width} ${canvas.height}`);
    const samples = response.samples ?? [];
    const line = (key, color, width, dash) => {
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
      let connected = false;
      for (const sample of samples) {
        if (!finitePair(sample[key])) { connected = false; continue; }
        const p = point(sample[key]);
        if (connected) ctx.lineTo(...p); else ctx.moveTo(...p);
        connected = true;
      }
      ctx.stroke(); ctx.setLineDash([]);
    };
    line('resolved', '#f3c080', 1.4, [4, 3]);
    line('authored', COLORS.authored, 2.3, []);
    // Mark sampled times, not equal planar distances. These are presentation
    // markers on Rust's actual samples, rather than a second path sampler.
    const stride = Math.max(1, Math.floor(samples.length / 12));
    for (let index = 0; index < samples.length; index += stride) {
      if (!finitePair(samples[index].authored)) continue;
      ctx.beginPath(); ctx.arc(...point(samples[index].authored), 1.5, 0, Math.PI * 2); ctx.fillStyle = '#d1e7fa'; ctx.fill();
    }
    const orderedNodes = [...(response.nodes ?? [])].sort((a, b) => Number(selected.has(a.id)) - Number(selected.has(b.id)));
    for (const node of orderedNodes) {
      if (!finitePair(node.c)) continue;
      ctx.beginPath(); ctx.arc(...point(node.c), selected.has(node.id) ? 5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = selected.has(node.id) ? '#fff' : '#77a9d3'; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = '#101a29'; ctx.stroke();
    }
    renderMapHandles(overlay, {
      handles: response.c_path?.version === 'map-path/3' ? response.handles : [], nodes: response.nodes ?? [], selectedIds: selected,
      point: handle => point(handle.c), anchorPoint: node => point(node.c), svgEl, interactive: pinned,
    });
    if (pinned) for (const node of orderedNodes) {
      if (!finitePair(node.c)) continue;
      overlay.append(svgEl('circle', {
        class: 'map-anchor-hit', 'data-map-node': node.id,
        cx: point(node.c)[0], cy: point(node.c)[1], r: selected.has(node.id) ? 5 : 7,
        tabindex: 0, role: 'button', 'aria-label': `Move Map node ${(response.nodes ?? []).indexOf(node) + 1} on Map`,
        'aria-pressed': String(selected.has(node.id)),
      }));
      overlay.lastChild.append(svgEl('title', {}, selected.has(node.id) ? 'Drag: move c · Alt-drag: pull a collapsed control point' : 'Drag to select and move c; time stays fixed'));
    }
    caption.textContent = response.scale_twist_path ? 'Scale / Twist path · intrinsic Map Surface' : 'Map Surface path · projected onto the Mandelbrot set';
    const limited = (response.diagnostics ?? []).filter(value => typeof value === 'object' && value.unresolved_samples > 0).length;
    const warnings = (response.diagnostics ?? []).filter(value => typeof value === 'string');
    if (limited) warnings.push(`Raster approximation · ${limited} span${limited === 1 ? '' : 's'} with resolution-limited geometry`);
    if (samples.some(sample => !finitePair(sample.resolved))) warnings.push('Authored path shown · driven preview unavailable');
    const help = pinned
      ? 'Circle: position · square: Bézier control point · time stays fixed in this view'
      : 'Blue: authored path · dashed: driven result · dots: sampled time';
    notice.textContent = [...warnings, help].join(' · ');
    container.dataset.state = 'ready';
    container.dataset.viewport = JSON.stringify(response.viewport);
  }

  return {
    show(nodeIds, options = {}) {
      selected = new Set(nodeIds);
      if (active && pinned) { if (lastResponse) draw(lastResponse); return; }
      active = true; pinned = !!options.pinned; baseImage = null; lastResponse = null;
      reflectPinned();
      container.hidden = false; container.dataset.state = 'pending';
      caption.textContent = 'Evaluating local Map path…'; notice.textContent = 'Selected nodes remain editable here · release a drag to commit · Escape cancels';
      canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
      overlay.replaceChildren();
    },
    update(response) { lastResponse = response; draw(response); },
    select(nodeIds) {
      selected = new Set(nodeIds);
      if (active && lastResponse) draw(lastResponse);
    },
    pin() {
      if (!active) return;
      pinned = true; reflectPinned();
      if (lastResponse) draw(lastResponse);
    },
    pending() { if (active) { container.dataset.state = 'pending'; notice.textContent = 'Updating path and driven contributions…'; } },
    error(error) {
      if (!active) return;
      container.dataset.state = 'invalid';
      caption.textContent = 'This Map edit cannot be applied';
      notice.textContent = error instanceof Error ? error.message : String(error);
    },
    hide(force = false) {
      if (pinned && !force) return;
      active = false; pinned = false; reflectPinned(); container.hidden = true;
      baseImage = null; lastResponse = null; overlay.replaceChildren(); delete container.dataset.viewport;
    },
    coordinateAt(event) {
      if (!lastResponse?.viewport) return null;
      const bounds = canvas.getBoundingClientRect(), view = lastResponse.viewport;
      return [view.min_re + (event.clientX - bounds.left) / bounds.width * (view.max_re - view.min_re),
        view.max_im - (event.clientY - bounds.top) / bounds.height * (view.max_im - view.min_im)];
    },
    get viewport() { return lastResponse?.viewport; },
    get response() { return lastResponse; },
    get pinned() { return pinned; },
    get active() { return active; },
  };
}

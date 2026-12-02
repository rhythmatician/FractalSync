// Presentation only. Rust supplies the evaluated stack bounds, Map path, and
// Mandelbrot raster. No curve, response-frame, or fractal evaluator lives here.
const COLORS = { authored: '#77a9d3', scale: '#cc745b', turn: '#81b977', correction: '#bd88c8' };
const FALLBACK_COLORS = ['#d8b66a', '#72b7b4', '#d08bac', '#a3a9dc'];
const finitePair = pair => Array.isArray(pair) && pair.length === 2 && pair.every(Number.isFinite);

export const mapAxis = id => id === 'julia.seed_real' ? 0 : id === 'julia.seed_imag' ? 1 : null;
export const mapLayerColor = (layer, index = 0) => COLORS[layer.axis] ?? FALLBACK_COLORS[index % FALLBACK_COLORS.length];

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

export function renderMapStack(group, { frames, axis, scale, start, end, svgEl, routes = [] }) {
  group.append(svgEl('path', {
    class: 'authored-area', 'fill-rule': 'evenodd',
    d: stackAreaPath(frames, frame => [0, frame.c_projection?.authored?.[axis] ?? frame.authored?.[axis === 0 ? 'julia.seed_real' : 'julia.seed_imag']], scale, start, end),
  }));
  const layers = new Map();
  for (const frame of frames) for (const layer of frame.c_projection?.contributions ?? []) if (!layers.has(layer.route_id)) layers.set(layer.route_id, layer);
  for (const [index, layer] of [...layers.values()].entries()) {
    const path = svgEl('path', {
      class: 'drive-area',
      'data-layer': layer.route_id, 'data-port': layer.axis, fill: mapLayerColor(layer, index), 'fill-rule': 'evenodd',
      d: stackAreaPath(frames, frame => {
        const evaluated = frame.c_projection?.contributions?.find(value => value.route_id === layer.route_id);
        return [evaluated?.lower?.[axis], evaluated?.upper?.[axis]];
      }, scale, start, end),
    });
    path.append(svgEl('title', {}, `${routes.find(route => route.id === layer.route_id)?.label ?? layer.route_id} · ${layer.axis === 'scale' ? 'Scale' : 'Turn'}`));
    group.append(path);
  }
  if (frames.some(frame => frame.c_projection?.correction?.some(value => value !== 0))) {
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
  const caption = container.querySelector('[data-map-caption]');
  const notice = container.querySelector('[data-map-notice]');
  let baseImage = null;
  let lastResponse = null;
  let selected = new Set();
  let active = false;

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
    for (const node of response.nodes ?? []) {
      if (!finitePair(node.c)) continue;
      ctx.beginPath(); ctx.arc(...point(node.c), selected.has(node.id) ? 5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = selected.has(node.id) ? '#fff' : '#77a9d3'; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = '#101a29'; ctx.stroke();
    }
    caption.textContent = 'Map Surface path · projected onto the Mandelbrot set';
    const limited = (response.diagnostics ?? []).filter(value => typeof value === 'object' && value.unresolved_samples > 0).length;
    const warnings = (response.diagnostics ?? []).filter(value => typeof value === 'string');
    if (limited) warnings.push(`Raster approximation · ${limited} span${limited === 1 ? '' : 's'} with resolution-limited geometry`);
    if (samples.some(sample => !finitePair(sample.resolved))) warnings.push('Authored path shown · driven preview unavailable');
    notice.textContent = warnings.length ? warnings.join(' · ') : 'Blue: authored path · dashed: driven result · dots: sampled time';
    container.dataset.state = 'ready';
    container.dataset.viewport = JSON.stringify(response.viewport);
  }

  return {
    show(nodeIds, anchor) {
      active = true; selected = new Set(nodeIds); baseImage = null; lastResponse = null;
      container.hidden = false; container.dataset.state = 'pending';
      caption.textContent = 'Evaluating local Map path…'; notice.textContent = 'Release to commit · Escape to cancel';
      const width = container.offsetWidth, height = container.offsetHeight;
      // Position once for the gesture. The view never chases the pointer.
      const left = Math.min(window.innerWidth - width - 12, Math.max(12, anchor.x - width / 2));
      const top = anchor.y - height - 18 >= 68 ? anchor.y - height - 18 : Math.min(window.innerHeight - height - 12, anchor.y + 22);
      container.style.left = `${left}px`; container.style.top = `${Math.max(12, top)}px`;
      canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    },
    update(response) { lastResponse = response; draw(response); },
    pending() { if (active) { container.dataset.state = 'pending'; notice.textContent = 'Updating path and driven contributions…'; } },
    error(error) {
      if (!active) return;
      container.dataset.state = 'invalid';
      caption.textContent = 'This position cannot be applied';
      notice.textContent = error instanceof Error ? error.message : String(error);
    },
    hide() { active = false; container.hidden = true; baseImage = null; lastResponse = null; delete container.dataset.viewport; },
    get viewport() { return lastResponse?.viewport; },
  };
}

// Read-only display of source-verified zoom automation. Playback remains in Rust.
export function drawRecoveredZoomSplines({cell, scene, range, ctx, width, height, splines, format}) {
  const toX = t => (t - scene.start) / (scene.end - scene.start) * (width - 1);
  const toY = v => range.max > range.min ? height - 4 - (height - 8) * (v - range.min) / (range.max - range.min) : height / 2;
  for (const spline of splines) {
    if (scene.end <= spline.start_seconds || scene.start > spline.end_seconds) continue;
    const value = time => {
      const u = Math.max(0, Math.min(1, (time - spline.start_seconds) / (spline.end_seconds - spline.start_seconds)));
      const ease = spline.interpolation === 'quintic_smoothstep' ? u ** 3 * (10 - 15 * u + 6 * u * u) : u ** 4 * (35 - 84 * u + 70 * u * u - 20 * u ** 3);
      const v = spline.start + (spline.end - spline.start) * ease;
      return spline.space === 'linear_zoom' ? Math.log(v) : v;
    };
    const left = Math.max(scene.start, spline.start_seconds), right = Math.min(scene.end, spline.end_seconds);
    ctx.strokeStyle = '#77b8ed'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 100; i++) { const t = left + (right - left) * i / 100, x = toX(t), y = toY(value(t)); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
    ctx.stroke();
    for (const t of [spline.start_seconds, spline.end_seconds]) if (t >= scene.start && t < scene.end) {
      const marker = document.createElement('span'); marker.className = 'source-node'; marker.dataset.spline = spline.id; marker.dataset.time = String(t);
      marker.style.left = ((t - scene.start) / (scene.end - scene.start) * 100) + '%'; marker.style.top = (toY(value(t)) / height * 100) + '%';
      marker.title = `Read-only ${spline.label} zoom ${t === spline.start_seconds ? 'start' : 'end'} · ${format(t)} · ${Math.exp(value(t)).toFixed(3)}×. ${spline.limitations}`;
      marker.setAttribute('role', 'img'); marker.setAttribute('aria-label', marker.title); marker.tabIndex = 0; cell.append(marker);
    }
    cell.title += ` - Read-only ${spline.label} zoom automation. ${spline.limitations}`;
  }
}

// Browser-only adapter for the canonical Julia shader. All animation, sources,
// routing and parameter evaluation arrive in the Rust ProjectFrame.
export async function createProjectRenderer(canvas, { fixedSize = false } = {}) {
  const gl = canvas.getContext('webgl', { alpha: false, antialias: false, depth: false, stencil: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error('WebGL is unavailable. Project editing still works.');
  const response = await fetch('/shader');
  if (!response.ok) throw new Error('The Julia shader could not be loaded.');
  const fragment = (await response.text()).replaceAll('__BASE_SPAN__', '2.700000');
  const compile = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const message = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Julia shader compilation failed: ${message}`);
    }
    return shader;
  };
  const vertex = compile(gl.VERTEX_SHADER, 'attribute vec2 a_position; void main(){gl_Position=vec4(a_position,0.0,1.0);}');
  const pixel = compile(gl.FRAGMENT_SHADER, fragment);
  const program = gl.createProgram();
  gl.attachShader(program, vertex);
  gl.attachShader(program, pixel);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`Julia shader linking failed: ${gl.getProgramInfoLog(program)}`);
  gl.deleteShader(vertex);
  gl.deleteShader(pixel);
  gl.useProgram(program);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1,1,-1,-1,1,-1,1,1,-1,1,1]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, 'a_position');
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
  const locations = new Map();
  const location = name => {
    if (!locations.has(name)) locations.set(name, gl.getUniformLocation(program, name));
    return locations.get(name);
  };
  const f = (name, value) => gl.uniform1f(location(name), value);
  const i = (name, value) => gl.uniform1i(location(name), value);
  const v2 = (name, a, b) => gl.uniform2f(location(name), a, b);
  const v4 = (name, a, b, c, d) => gl.uniform4f(location(name), a, b, c, d);
  // Fixed presentation defaults match frontend/src/lib/juliaRenderer.ts.
  i('u_maxIter', 500); f('u_ncycle', 32); f('u_stripe_s', 0); f('u_stripe_sig', .9); f('u_step_s', 0);
  v2('u_viewCenter', 0, 0); f('u_viewRotation', 0); f('u_hue', 0); f('u_sat', 1);
  gl.uniform3f(location('u_presentation'), 0, 0, 0);
  v2('u_light1Angles', 2.356194490192345, .7853981633974483);
  v2('u_light2Angles', -1.0471975511965976, .6108652381980153);
  f('u_light2Size', .4); f('u_lightBalance', .5); f('u_shininess', 40);
  f('u_derivLower', 1e-6); f('u_derivUpper', 1e-3); i('u_useGradientNormals', 1);
  i('u_fdIter', 160); f('u_fdEps', .6); i('u_fdIterLow', 32); f('u_fdEpsLow', 1.5);
  f('u_gradDemThreshold', .02); f('u_heightScale', 8); f('u_fresnelPower', 3);
  f('u_fresnelBoost', .25); f('u_rimIntensity', .08); f('u_preferGradientNormals', 1);

  function draw(frame, project, dimensions = {}) {
    if (dimensions.width && dimensions.height) {
      canvas.width = dimensions.width;
      canvas.height = dimensions.height;
    } else if (!fixedSize) {
      const ratio = Math.min(devicePixelRatio || 1, 1.5);
      const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
      const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    }
    const zoom = frame.parameters?.['camera.zoom'];
    const brightness = frame.parameters?.['color.brightness'];
    const read = id => {
      const value = frame.parameters?.[id];
      if (!Number.isFinite(value)) throw new Error(`The evaluated frame is missing instrument parameter ${id}.`);
      return value;
    };
    read('camera.zoom'); read('color.brightness');
    gl.viewport(0, 0, canvas.width, canvas.height);
    v2('u_resolution', canvas.width, canvas.height);
    v2('u_juliaSeed', read('julia.seed_real'), read('julia.seed_imag'));
    const center = frame.camera_tracking?.center ?? [read('camera.center_real'), read('camera.center_imag')];
    if (!center.every(Number.isFinite)) throw new Error('Invalid resolved landmark camera center.');
    v2('u_viewCenter', center[0], center[1]);
    f('u_viewRotation', read('camera.rotation'));
    f('u_hue', read('color.palette_phase'));
    f('u_sat', read('color.saturation'));
    f('u_time', frame.time_seconds); f('u_zoom', zoom);
    // Native project renderer preset 2 binds the resolved brightness directly.
    // Preview and offline export share this adapter and apply no smoothing.
    v4('u_light1Params', brightness, .15, .6, .7);
    v4('u_light2Params', brightness, .2, .5, .4);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    if (fixedSize) gl.finish();
  }
  return { draw };
}

import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {createServer} from 'node:net';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';

const root = fileURLToPath(new URL('../../', import.meta.url));
const directory = await mkdtemp(join(tmpdir(), 'fractalsync-rehearsal-ui-'));
const children = new Set();
let interrupted = false;
let server;

function launch(program, args, env = {}) {
  if (interrupted) throw new Error('Rehearsal UI checks interrupted.');
  const child = spawn(program, args, {
    cwd: root, env: {...process.env, ...env},
    stdio: ['ignore', 'pipe', 'pipe'], detached: process.platform !== 'win32',
  });
  let output = '';
  for (const stream of [child.stdout, child.stderr]) {
    stream.on('data', chunk => { output = (output + chunk.toString()).slice(-16000); });
  }
  const done = new Promise(resolve => {
    child.once('error', error => resolve({error}));
    child.once('close', (code, signal) => resolve({code, signal}));
  });
  const job = {child, done, get output() { return output; }};
  children.add(job);
  done.then(() => children.delete(job));
  return job;
}

function signal(job, value) {
  if (!job.child.pid) return;
  try {
    if (process.platform === 'win32') job.child.kill(value);
    else process.kill(-job.child.pid, value);
  } catch (error) {
    if (error.code !== 'ESRCH') throw error;
  }
}

async function run(program, args, timeout = 180000) {
  const job = launch(program, args);
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; signal(job, 'SIGKILL'); }, timeout);
  const result = await job.done;
  clearTimeout(timer);
  if (result.error || result.code !== 0 || timedOut) {
    throw new Error(`${program} ${args.join(' ')} ${timedOut ? 'timed out' : 'failed'}: ${result.error?.message ?? result.signal ?? result.code}\n${job.output}`);
  }
  if (job.output.trim()) console.log(job.output.trim());
}

async function unusedPort() {
  const listener = createServer();
  await new Promise((resolve, reject) => {
    listener.once('error', reject);
    listener.listen(0, '127.0.0.1', resolve);
  });
  const port = listener.address().port;
  await new Promise((resolve, reject) => listener.close(error => error ? reject(error) : resolve()));
  return port;
}

const interrupt = () => {
  interrupted = true;
  for (const job of children) signal(job, 'SIGTERM');
};
process.once('SIGINT', interrupt);
process.once('SIGTERM', interrupt);

try {
  const score = join(root, 'docs/research/lateralus/choreography-snapshot.json');
  const bytes = await readFile(score);
  const reference = JSON.parse(bytes);
  const duration = reference.frames.length / reference.fps;
  assert(Number.isFinite(duration) && duration > 10, 'The fixture must support the patchbay seek.');
  const audio = join(directory, 'silence.mp3');
  await run(process.env.FFMPEG_PATH || 'ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=24000:cl=mono',
    '-t', String(Math.ceil(duration)), '-c:a', 'libmp3lame', '-b:a', '24k', audio,
  ]);
  const port = await unusedPort();
  const origin = `http://127.0.0.1:${port}`;
  server = launch(process.execPath, ['scripts/lateralus/serve.mjs', score, audio], {REHEARSAL_PORT: String(port)});
  let ready = false;
  const deadline = Date.now() + 45000;
  while (Date.now() < deadline && !interrupted) {
    if (!children.has(server)) throw new Error('Rehearsal server exited before becoming ready.');
    let response;
    try { response = await fetch(origin + '/__choreography-metadata', {signal: AbortSignal.timeout(1000)}); }
    catch { /* The listener is not ready yet. */ }
    if (response?.ok) {
      const metadata = await response.json();
      assert.equal(metadata.reference_sha256, createHash('sha256').update(bytes).digest('hex'));
      assert.equal(metadata.bands_available, false);
      ready = true;
      break;
    }
    await delay(200);
  }
  assert(ready, 'Rehearsal server did not become ready.');
  // The rehearsal page imports /src/wasm; JuliaRenderer loads /wasm. Both
  // must expose the real build even though this server skips vite.config.ts.
  for (const file of ['orbit_synth_wasm.js', 'orbit_synth_wasm_bg.wasm']) {
    const built = await readFile(join(root, 'frontend/src/wasm', file));
    for (const prefix of ['/src/wasm/', '/wasm/']) {
      const path = prefix + file;
      const response = await fetch(origin + path, {signal: AbortSignal.timeout(10000)});
      assert(response.ok, `${path} returned HTTP ${response.status}; prepare both WASM asset directories.`);
      const served = Buffer.from(await response.arrayBuffer());
      if (prefix === '/wasm/' || file.endsWith('.wasm')) {
        assert(served.equals(built), `${path} must serve the same compiled binding as frontend/src/wasm.`);
      }
    }
  }
  for (const check of ['check_patchbay_prototype.mjs', 'check_recovered_zoom_splines.mjs']) {
    console.log(`Running ${check} against the real rehearsal server.`);
    await run(process.execPath, [join(root, 'scripts/lateralus', check), origin]);
  }
} catch (error) {
  console.error(error.stack ?? error);
  if (server?.output) console.error(`Rehearsal server log (last 16 KB):\n${server.output}`);
  process.exitCode = 1;
} finally {
  await Promise.all([...children].map(async child => {
    signal(child, 'SIGTERM');
    const force = setTimeout(() => signal(child, 'SIGKILL'), 5000);
    await child.done;
    clearTimeout(force);
  }));
  await rm(directory, {recursive: true, force: true});
  process.removeListener('SIGINT', interrupt);
  process.removeListener('SIGTERM', interrupt);
}

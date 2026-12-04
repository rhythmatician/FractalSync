// Isolated developer-browser replay of the optional Rust bank. This never
// opens the user's browser profile or connects to production audio/UI state.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createReadStream } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { cpus } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [wasmDirectory, replayPath, playwrightModule, outputPath, mode] = process.argv.slice(2);
if (!outputPath || (mode && mode !== '--timings')) {
  throw new Error('usage: node scripts/check_analytic_bank_browser.mjs <web-wasm-directory> <native-replay.json> <playwright-module> <output.json> [--timings]');
}
const require = createRequire(import.meta.url);
const { chromium } = require(resolve(playwrightModule));
const scriptDirectory = dirname(fileURLToPath(import.meta.url));
const repo = resolve(scriptDirectory, '..');
const wasmPath = resolve(wasmDirectory, 'orbit_synth_wasm_bg.wasm');
const routes = new Map([
  ['/engine.js', [resolve(wasmDirectory, 'orbit_synth_wasm.js'), 'text/javascript']],
  ['/orbit_synth_wasm_bg.wasm', [wasmPath, 'application/wasm']],
  ['/replay.json', [resolve(replayPath), 'application/json']],
  ['/replay.mjs', [join(scriptDirectory, 'analytic_bank_replay.mjs'), 'text/javascript']],
]);

const server = createServer((request, response) => {
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  if (request.url === '/') {
    response.setHeader('Content-Type', 'text/html');
    response.end('<!doctype html><title>Analytic bank developer replay</title>');
    return;
  }
  const route = routes.get(request.url);
  if (!route) {
    response.writeHead(404);
    response.end();
    return;
  }
  response.setHeader('Content-Type', route[1]);
  const input = createReadStream(route[0]);
  input.on('error', error => {
    response.destroy(error);
  });
  input.pipe(response);
});

function hash(file) {
  return new Promise((resolveHash, reject) => {
    const digest = createHash('sha256');
    const input = createReadStream(file);
    input.on('error', reject);
    input.on('data', data => digest.update(data));
    input.on('end', () => resolveHash(digest.digest('hex')));
  });
}

await new Promise((ready, reject) => {
  server.once('error', reject);
  server.listen(0, '127.0.0.1', ready);
});
let browser;
try {
  const launch = { headless: true };
  if (process.env.ANALYTIC_BROWSER_EXECUTABLE) {
    launch.executablePath = process.env.ANALYTIC_BROWSER_EXECUTABLE;
  }
  browser = await chromium.launch(launch);
  const page = await browser.newPage();
  page.setDefaultTimeout(120_000);
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('Missing local server port');
  await page.goto(`http://127.0.0.1:${address.port}/`);
  const result = await page.evaluate(async timings => {
    const api = await import('/engine.js');
    const started = performance.now();
    await api.default();
    const wasmInitMs = performance.now() - started;
    const replay = await (await fetch('/replay.json')).json();
    const { analyticBankInputBytes, runAnalyticBankReplay } = await import('/replay.mjs');
    const digest = await crypto.subtle.digest('SHA-256', analyticBankInputBytes(replay.inputs.music.samples));
    const inputHash = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
    if (inputHash !== replay.input_f64_little_endian_sha256) throw new Error('Transported PCM bytes differ from native replay');
    const result = runAnalyticBankReplay(api.AnalyticBank, replay, { timings });
    return {
      ...result,
      verified_input_f64_little_endian_sha256: inputHash,
      wasm_init_ms: wasmInitMs,
      user_agent: navigator.userAgent,
      hardware_concurrency: navigator.hardwareConcurrency,
      cross_origin_isolated: crossOriginIsolated,
    };
  }, mode === '--timings');
  const sourceFiles = [
    'Cargo.lock',
    'runtime-core/src/analytic_band.rs',
    'runtime-core/src/analytic_bank.rs',
    'runtime-core/examples/analytic_bank_evaluation.rs',
    'wasm-orbit/src/analytic_bank.rs',
    'scripts/analytic_bank_replay.mjs',
    'scripts/check_analytic_bank_browser.mjs',
  ];
  const report = {
    schema: 'analytic-bank-browser-check/1',
    browser: browser.version(),
    headless: true,
    node: process.version,
    playwright: JSON.parse(await readFile(join(dirname(resolve(playwrightModule)), 'package.json'), 'utf8')).version,
    cpu: cpus()[0]?.model ?? 'unknown',
    platform: process.platform,
    architecture: process.arch,
    source_commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim(),
    source_dirty: execFileSync('git', ['status', '--porcelain'], { cwd: repo, encoding: 'utf8' }).trim() !== '',
    github_sha: process.env.GITHUB_SHA ?? null,
    wasm_sha256: await hash(wasmPath),
    native_replay_sha256: await hash(resolve(replayPath)),
    source_sha256: Object.fromEntries(await Promise.all(
      sourceFiles.map(async file => [file, await hash(join(repo, file))]),
    )),
    scope: 'Offline headless Chromium main-thread ingestion, including PCM transfer, Rust DSP, result serialization and checksum. No AudioWorklet, rendering, capture/decoding, or real-time scheduling acceptance.',
    result,
  };
  await writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`);
  console.log(`ANALYTIC_BANK_BROWSER_RESULT=${JSON.stringify(report)}`);
} finally {
  await browser?.close();
  await new Promise(done => server.close(done));
}

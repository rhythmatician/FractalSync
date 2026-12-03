// Node host for the same replay module used by the developer-browser check.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { cpus } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { analyticBankInputBytes, runAnalyticBankReplay } from './analytic_bank_replay.mjs';

const [packagePath, replayPath, outputPath, mode] = process.argv.slice(2);
if (!outputPath || (mode && mode !== '--timings')) {
  throw new Error('usage: node scripts/check_analytic_bank_node.mjs <node-wasm-package.js> <native-replay.json> <output.json> [--timings]');
}
const require = createRequire(import.meta.url);
const { AnalyticBank } = require(resolve(packagePath));
const replay = JSON.parse(await readFile(replayPath, 'utf8'));
const inputHash = createHash('sha256').update(analyticBankInputBytes(replay.inputs.music.samples)).digest('hex');
if (inputHash !== replay.input_f64_little_endian_sha256) throw new Error('Transported PCM bytes differ from native replay');
const result = runAnalyticBankReplay(AnalyticBank, replay, { timings: mode === '--timings' });
const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const sourceFiles = [
  'Cargo.lock',
  'runtime-core/src/analytic_band.rs',
  'runtime-core/src/analytic_bank.rs',
  'runtime-core/examples/analytic_bank_evaluation.rs',
  'wasm-orbit/src/analytic_bank.rs',
  'scripts/analytic_bank_replay.mjs',
  'scripts/check_analytic_bank_node.mjs',
];
async function hash(file) {
  return createHash('sha256').update(await readFile(file)).digest('hex');
}
const report = {
  schema: 'analytic-bank-node-check/1',
  node: process.version,
  cpu: cpus()[0]?.model ?? 'unknown',
  platform: process.platform,
  architecture: process.arch,
  source_commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim(),
  source_dirty: execFileSync('git', ['status', '--porcelain'], { cwd: repo, encoding: 'utf8' }).trim() !== '',
  github_sha: process.env.GITHUB_SHA ?? null,
  wasm_sha256: await hash(resolve(packagePath).replace(/\.js$/, '_bg.wasm')),
  native_replay_sha256: await hash(resolve(replayPath)),
  verified_input_f64_little_endian_sha256: inputHash,
  source_sha256: Object.fromEntries(await Promise.all(sourceFiles.map(async file => [file, await hash(join(repo, file))]))),
  scope: 'Compiled WASM in Node; not a browser or AudioWorklet deadline measurement.',
  result,
};
await writeFile(outputPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));

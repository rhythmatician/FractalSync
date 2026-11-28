import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [reportPath, wasmDirectory] = process.argv.slice(2);
if (!reportPath || !wasmDirectory) {
  throw new Error('Usage: node frontend/scripts/check_patchbay_reference.mjs <report.json> <wasm directory>');
}
const { replay, reference } = JSON.parse(await readFile(reportPath, 'utf8'));
const runtime = await import(pathToFileURL(resolve(wasmDirectory, 'tutorial_runtime.js')));
await runtime.default({ module_or_path: await readFile(resolve(wasmDirectory, 'tutorial_runtime_bg.wasm')) });

let checked = 0;
for (const { gains, samples } of replay) {
  let position = samples[0].position;
  for (const expected of samples) {
    const actual = JSON.parse(runtime.patchbayTutorialStepJson(
      ...position, Float64Array.from(expected.phases), Float64Array.from(gains),
      reference.max_speed, reference.dt,
    ));
    assert.equal(actual.command.available, expected.command.available);
    assert.equal(actual.command.limited, expected.command.limited);
    for (const key of ['end', 'measured']) {
      assert.equal(actual[key].length, 2);
      actual[key].forEach((value, i) => assert.ok(
        Math.abs(value - expected[key][i]) < 1e-10, `${key} differs at replay step ${checked}`,
      ));
    }
    position = actual.end;
    checked++;
  }
}
assert.equal(checked, 192);
console.log(`Native and Wasm agree for ${checked} moving-reference steps.`);

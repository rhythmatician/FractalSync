import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [inputPath, resultPath, wasmDirectory] = process.argv.slice(2);
if (!inputPath || !resultPath || !wasmDirectory) {
  throw new Error('Usage: check_patchbay_physics INPUT NATIVE_RESULT WASM_DIRECTORY');
}
const { replay, reference } = JSON.parse(await readFile(inputPath, 'utf8'));
const expected = JSON.parse(await readFile(resultPath, 'utf8'));
const runtime = await import(pathToFileURL(resolve(wasmDirectory, 'tutorial_runtime.js')));
await runtime.default({ module_or_path: await readFile(resolve(wasmDirectory, 'tutorial_runtime_bg.wasm')) });

let checked = 0;
for (const [index, passage] of replay.entries()) {
  let position = Float64Array.from(passage.samples[0].position);
  let velocity = new Float64Array(2);
  const nativeSamples = expected.replay[index].samples;
  assert.equal(nativeSamples.length, passage.samples.length);
  for (const [tick, sample] of passage.samples.entries()) {
    const rotating = Array.isArray(sample.phases[0]);
    const advance = rotating
      ? runtime.patchbayTutorialRotatingPhysicsStepJson : runtime.patchbayTutorialPhysicsStepJson;
    const actual = JSON.parse(advance(
      position, velocity, Float64Array.from(sample.phases.flat(), phase => phase * expected.excursion),
      Float64Array.from(sample.gains ?? passage.gains), reference.max_speed, reference.dt,
    ));
    assert.notEqual(actual, null);
    const native = nativeSamples[tick];
    assert.ok(Math.abs(actual.throttle - native.throttle) < 1e-7, 'throttle differs');
    actual.end.forEach((value, axis) => {
      assert.ok(Math.abs(value - native.end[axis]) < 1e-10, 'position differs');
      assert.ok(Math.abs(actual.command.requested[axis] - native.requested[axis]) < 1e-12, 'request differs');
    });
    position = Float64Array.from(actual.end);
    velocity = Float64Array.from(actual.velocity);
    checked++;
  }
}
assert.ok(checked > 0);
console.log(`Native and Wasm agree for ${checked} bounded Physics steps.`);

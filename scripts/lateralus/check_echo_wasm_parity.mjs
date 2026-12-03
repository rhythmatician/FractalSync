// Compare the production WASM exports with the previous rehearsal JS math.
import { readFile } from 'node:fs/promises';
import { strict as assert } from 'node:assert';
import init, { rehearsal_echo_key_rgba, rehearsal_echo_tap } from '../../frontend/src/wasm/orbit_synth_wasm.js';

const bytes = await readFile(new URL('../../frontend/src/wasm/orbit_synth_wasm_bg.wasm', import.meta.url));
await init({ module_or_path: bytes });
const ease = value => { const x = Math.max(0, Math.min(1, value)); return x*x*(3-2*x); };
for (let skipped = 1; skipped <= 10; skipped++) {
  const age = Math.min(4, skipped);
  const expected = [1.14**age, .72**age*.78*ease((11-skipped)/7)];
  const got = rehearsal_echo_tap(skipped);
  assert.ok(Math.abs(got[0]-expected[0]) < 1e-14);
  assert.ok(Math.abs(got[1]-expected[1]) < 1e-14);
}
assert.equal(rehearsal_echo_tap(0).length, 0);
assert.equal(rehearsal_echo_tap(11).length, 0);
const count = 1_000_000;
const input = new Uint8ClampedArray(count*4);
let random = 0x12345678;
for (let i = 0; i < input.length; i++) {
  random = (Math.imul(random, 1664525)+1013904223) >>> 0;
  input[i] = random >>> 24;
}
const expected = new Uint8ClampedArray(input);
for (let i = 0; i < expected.length; i += 4) {
  const luma = (.2126*expected[i]+.7152*expected[i+1]+.0722*expected[i+2])/255;
  expected[i+3] = 255*ease((luma-.41)/.30);
}
const actual = rehearsal_echo_key_rgba(input);
assert.deepEqual(actual, new Uint8Array(expected));
console.log(`Echo WASM parity: ${count} RGBA pixels and 10 tap ages.`);

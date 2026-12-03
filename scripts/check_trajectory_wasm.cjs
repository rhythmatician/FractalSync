// Public compiled-WASM seams against the Rust-owned shared golden document.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const wasm = require(path.resolve(process.argv[2]));
const golden = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../shared/golden_vectors.json'), 'utf8'));
const fixture = golden.trajectory;
function near(actual, expected) {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i++) {
    assert.ok(Number.isFinite(actual[i]));
    assert.ok(Math.abs(actual[i] - expected[i]) <= 1e-11 * Math.max(1, Math.abs(expected[i])),
      `jet component ${i}: ${actual[i]} vs ${expected[i]}`);
  }
}
const score = new wasm.C3TrajectoryScore(JSON.stringify(fixture.document));
assert.equal(score.version(), golden.trajectory_version);
for (const sample of fixture.samples) near(score.sample(sample.time), sample.values);
assert.throws(() => score.sample(NaN));
assert.throws(() => new wasm.C3TrajectoryScore(JSON.stringify({...fixture.document, version: 'unknown'})));
const executor = new wasm.C3TrajectoryExecutor(fixture.initial_time, fixture.initial_position);
assert.equal(executor.version(), golden.trajectory_version);
for (const event of fixture.events) {
  const values = event.target === null ? executor.advance(event.time)
    : executor.retarget(event.time, event.target, event.duration);
  near(values, event.values);
  near(executor.state(), event.values);
  assert.equal(executor.time(), event.time);
}
const saved = [...executor.state()], time = executor.time();
for (const [at, target, duration] of [[time, [0, 0], 0], [time - 1, [0, 0], 1], [time, [NaN, 0], 1], [time, [0], 1]]) {
  assert.throws(() => executor.retarget(at, target, duration));
  assert.deepEqual([...executor.state()], saved);
  assert.equal(executor.time(), time);
}
score.free(); executor.free();
console.log(JSON.stringify({version: golden.trajectory_version, scoreSamples: fixture.samples.length,
  causalEvents: fixture.events.length, invalidRequestAtomicity: 'passed', surface: 'compiled Node WASM'}));

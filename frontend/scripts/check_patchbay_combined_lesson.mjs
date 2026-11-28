import { spawnSync } from 'node:child_process';
import { statSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [origin, audio, artifacts = 'tmp', lesson = 'routing'] = process.argv.slice(2);
if (!origin || !audio || !['routing', 'reprise', 'reprise-bright', 'reprise-navigation'].includes(lesson)) {
  throw new Error('Usage: check_patchbay_combined_lesson ORIGIN AUDIO [ARTIFACT_DIRECTORY] [routing|reprise|reprise-bright|reprise-navigation]');
}

const angles = Array.from({ length: 16 }, (_, tick) => 2 * Math.PI * tick / 16);
const kepler = [0.55, 0].flatMap(e => angles.flatMap(angle => [Math.sin(angle), e * Math.sin(angle)]));
const shape = [[0.3, 0.8], [0.65, -1.1]].flatMap(([ratio, angle]) =>
  [Math.cos(angle), Math.sin(angle), -ratio * Math.sin(angle), ratio * Math.cos(angle)]);
const envelope = angles.flatMap((_, tick) => {
  const rms = 0.25 + (tick % 8) * 0.075;
  return [rms, 1 - 0.75 * (1 - rms)];
});
const phase = [0.5, -0.6].flatMap(offset =>
  angles.flatMap(angle => [Math.cos(angle), Math.sin(angle), Math.cos(angle + offset)]));

const url = new URL(origin);
for (const [key, value] of Object.entries({
  patchbayWaypoint: [-0.7567, 0.1439],
  patchbayViewTarget: [1.6, -0.63, 0.97],
  patchbayKeplerProbes: kepler,
  expectedKepler: [0.55, 0],
  patchbayShapeProbes: shape,
  expectedShape: [0.3, 0.8, 0.65, -1.1],
  patchbayEnvelopeProbes: envelope,
  expectedEnvelopeDepth: [0.75],
  patchbayPhaseProbes: phase,
  expectedPhaseOffsets: [0.5, -0.6],
})) {
  url.searchParams.set(key, value.join(','));
}

const inputs = new Set([resolve(audio)]);
const artifact = path => {
  const absolute = resolve(artifacts, path);
  inputs.add(absolute);
  return absolute;
};
const reprise = lesson !== 'routing';
const learnedNavigation = lesson === 'reprise-navigation';
if (learnedNavigation) {
  url.searchParams.delete('patchbayWaypoint');
  url.searchParams.set('patchbayAnchorEffect', 'live-routing');
}
const brightReturn = lesson === 'reprise-bright';
if (reprise) url.searchParams.set('patchbayCameraTurnChange', brightReturn ? '-3' : '3');
const repriseModels = reprise ? {
  PATCHBAY_OBSERVE_ONLY: '1',
  PATCHBAY_OBSERVE_UNTIL_SECONDS: '25',
  PATCHBAY_EXPECT_REPRISE: '1',
  PATCHBAY_EXPECT_CAMERA_TURN: brightReturn ? 'negative' : 'positive',
  PATCHBAY_EXPECT_REPRISE_ZOOM: brightReturn ? 'out' : 'in',
  PATCHBAY_EXPECT_REPRISE_HUE: brightReturn ? 'positive' : 'hold',
  PATCHBAY_VERIFY_COMBINED: '1',
  PATCHBAY_VERIFY_LEARNED_NAVIGATION: learnedNavigation ? '1' : '',
  PATCHBAY_REPRISE_MODEL: artifact('tutorial-reprise-spectral-tempo/reprise-recognition.onnx'),
  PATCHBAY_REPRISE_VIEW_MODEL: artifact('tutorial-reprise-palette-render-tuned/reprise-view.onnx'),
  PATCHBAY_CAMERA_TURN_MODEL: artifact('tutorial-camera-turn/camera-turn-response.onnx'),
} : {};
const verifier = fileURLToPath(new URL('./check_patchbay_live_visualizer.mjs', import.meta.url));
const continuityOverride = process.env.PATCHBAY_CONTINUITY_MODEL;
if (continuityOverride && continuityOverride !== '-') inputs.add(resolve(continuityOverride));
const args = [
  verifier, url.href, audio,
  artifact('tutorial-shared-window/cyclebank-gains.onnx'), 'auto',
  artifact('tutorial-initial-role/initial-role-selection.onnx'),
  continuityOverride ?? (reprise ? artifact('tutorial-stage-roles/role-continuity.onnx') : '-'), '-', '-',
  artifact('tutorial-envelope/envelope-depth.onnx'), artifact('tutorial-phase/phase-offset.onnx'),
  ...(learnedNavigation ? [artifact('tutorial-anchor-rotating/anchor-headroom.onnx')] : []),
];
const env = {
  ...process.env,
  PATCHBAY_TRANSITION_MODEL: artifact('tutorial-transition/routing-transition.onnx'),
  PATCHBAY_EXPECT_RETURN: reprise || process.env.PATCHBAY_OBSERVE_ONLY === '1' ? '' : '1',
  PATCHBAY_PRESENTATION_MODEL: artifact('tutorial-presentation/presentation-tracking.onnx'),
  PATCHBAY_KEPLER_MODEL: artifact('tutorial-kepler/kepler-articulation.onnx'),
  PATCHBAY_SHAPE_MODEL: artifact('tutorial-shape/source-shape.onnx'),
  ...repriseModels,
};
const missing = [...inputs].filter(path => {
  const entry = statSync(path, { throwIfNoEntry: false });
  return !entry?.isFile() || entry.size === 0;
});
if (missing.length) {
  console.error(`Missing or empty inputs for the ${lesson} lesson:\n${missing.join('\n')}`);
  process.exit(1);
}
const result = spawnSync(process.execPath, args, { env, stdio: 'inherit' });
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;

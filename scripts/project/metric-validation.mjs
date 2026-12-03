import {readFile, writeFile, mkdir, readdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {resolve, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildAudition} from './metric-audition.mjs';

// Offline batch packaging. Native exports remain the only trajectory authority.
export async function packageValidation({input, output, sourceCommit = ''}) {
  input = resolve(input); output = resolve(output);
  if (input === output) throw Error('Use different export and presentation directories.');
  const existing = await readdir(output).catch(error => {
    if (error.code === 'ENOENT') return [];
    throw error;
  });
  if (existing.length) throw Error('Use an empty presentation directory to exclude stale auditions from earlier runs.');
  const screeningText = await readFile(join(input, 'screening.json'), 'utf8');
  const screening = JSON.parse(screeningText);
  const paired = screening.results.filter(result => result.status === 'paired');
  if (!paired.length) throw Error('No jointly compiled candidates in the native screen.');
  const seen = new Set();
  const auditions = [];
  await mkdir(output, {recursive: true});
  for (const result of paired) {
    const id = result.candidate.id;
    if (!/^[a-zA-Z0-9-]+$/.test(id) || seen.has(id)) throw Error('Invalid or duplicate candidate ID.');
    seen.add(id);
    const nativeResults = screening.results.filter(row => row.candidate.id === id && row.status === 'compiled');
    if (nativeResults.length !== 2 || new Set(nativeResults.map(row => row.metric)).size !== 2)
      throw Error(`Incomplete compiled pair for ${id}.`);
    const candidate = result.candidate;
    const title = id.replaceAll('-', ' ');
    const note = `Native move from [${candidate.from.join(', ')}] to [${candidate.to.join(', ')}]. `
      + `Hold 0–1 s; travel 1–9 s; hold 9–10 s. Fixed center [${candidate.camera_center.join(', ')}], zoom ${candidate.zoom}. `
      + 'This is one condition in the retained validation suite; reversed directions and camera views are related controls.';
    const filename = `${id}.html`;
    const audit = await buildAudition({
      shorePath: join(input, id, 'shore-performance.json'),
      sensitivityPath: join(input, id, 'sensitivity-performance.json'),
      output: join(output, filename), title, note, width: 1152, height: 648, sourceCommit,
    });
    auditions.push({id, candidate, filename, audit});
  }
  const refusals = screening.results.filter(result => result.status === 'refused');
  const manifest = {
    format: 'fractalsync-metric-validation-presentations', version: 1,
    source_commit: sourceCommit,
    screening_sha256: createHash('sha256').update(screeningText).digest('hex'),
    audition_count: auditions.length, auditions, refusals,
  };
  await writeFile(join(output, 'auditions.json'), JSON.stringify(manifest, null, 2) + '\n');
  const escape = text => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;');
  const links = auditions.map(item => `<li><a href="${item.filename}">${escape(item.id.replaceAll('-', ' '))}</a></li>`).join('\n');
  const rejected = refusals.map(item => `<li>${escape(item.candidate.id)} / ${escape(item.metric)}: ${escape(item.error)}</li>`).join('\n');
  await writeFile(join(output, 'index.html'), `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>FractalSync metric validation</title>
<style>body{max-width:900px;margin:40px auto;padding:0 20px;font:16px/1.6 system-ui;background:#0a0d13;color:#e7ebf2}a{color:#a5c7ed}li{margin:8px 0}h1,h2{line-height:1.2}p{color:#b6c2d2}</style></head><body>
<h1>FractalSync metric validation</h1><p>Six endpoint pairs, each requested in both directions and two fixed camera views. All jointly compiled conditions are retained below. Each audition uses the same anchors, clock, camera and palette on its two sides.</p>
<p>Open this index after extracting the entire archive. Each audition is self-contained. These renderer diagnostics do not establish a generally preferable metric.</p>
<h2>Available comparisons</h2><ul>${links}</ul><h2>Native refusals</h2><p>These conditions were not replaced with reversed frames or another route. A failed shooting solve does not prove a geometric reverse is impossible.</p><ul>${rejected}</ul>
</body></html>\n`);
  return manifest;
}

async function main() {
  const args = process.argv.slice(2), options = {};
  const known = new Set(['input', 'output', 'source-commit']);
  for (let index = 0; index < args.length; index += 2) {
    const key = args[index]?.replace(/^--/, '');
    if (!args[index]?.startsWith('--') || !known.has(key) || args[index + 1] === undefined)
      throw Error(`Unknown or incomplete option ${args[index]}.`);
    options[key] = args[index + 1];
  }
  if (!options.input || !options.output)
    throw Error('Usage: node scripts/project/metric-validation.mjs --input EXPORT_DIR --output HTML_DIR [--source-commit SHA]');
  const result = await packageValidation({input: options.input, output: options.output, sourceCommit: options['source-commit']});
  console.log(JSON.stringify({audition_count: result.audition_count, refusal_count: result.refusals.length}));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url))
  main().catch(error => {console.error(error.message); process.exitCode = 1;});

import {spawn} from 'node:child_process';
import {createReadStream, createWriteStream} from 'node:fs';
import {copyFile, mkdir, open, realpath, rename, rm, stat} from 'node:fs/promises';
import {createHash, randomUUID} from 'node:crypto';
import {dirname, join, resolve, sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createInterface} from 'node:readline';
import {pipeline} from 'node:stream/promises';
import {Transform} from 'node:stream';

export const repositoryRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
export const maxDocumentBytes = 16 * 1024 * 1024;
export const maxAudioCacheBytes = 128 * 1024 * 1024;
export const maxAssetBytes = 1024 * 1024 * 1024;

// Host capability dispatch only. Rust owns provider validation and analysis.
export const isAudioProvider = provider => ['audio_rms', 'audio_rhythm'].includes(provider?.kind);

export function projectName(value) {
  if (typeof value !== 'string' || !value.trim()) throw Error('Enter a project filename.');
  const name = value.trim().endsWith('.fractalsync') ? value.trim() : `${value.trim()}.fractalsync`;
  if (name.length > 120 || /[\\/<>:"|?*\x00-\x1f]/.test(name) || name.startsWith('.') || /[. ]$/.test(name) || /^(con|prn|aux|nul|com[1-9]|lpt[1-9])\./i.test(name)) throw Error('Use a filename without folders or reserved characters.');
  return name;
}

export async function fingerprint(path) {
  try {
    const hash = createHash('sha256');
    for await (const chunk of createReadStream(path)) hash.update(chunk);
    return hash.digest('hex');
  } catch (error) { if (error.code === 'ENOENT') return null; throw error; }
}

// Commit a complete sibling file. A failed write/rename leaves the previous save
// intact; do not emulate replacement by deleting the destination first.
export async function atomicWrite(path, bytes, {expectedHash} = {}) {
  await mkdir(dirname(path), {recursive:true});
  if (expectedHash !== undefined && await fingerprint(path) !== expectedHash) throw Error('The saved file changed on disk. Use Save As to keep both versions.');
  const temporary = `${path}.${randomUUID()}.tmp`;
  let handle;
  try {
    handle = await open(temporary, 'wx', 0o600);
    await handle.writeFile(bytes);
    await handle.sync();
    await handle.close();
    handle = null;
    if (expectedHash !== undefined && await fingerprint(path) !== expectedHash) throw Error('The saved file changed during this save. Use Save As.');
    await rename(temporary, path);
    // POSIX directory synchronization makes the rename durable; Windows does not
    // expose directory fsync. The rename still commits the complete file.
    if (process.platform !== 'win32') {
      const directory = await open(dirname(path), 'r');
      try { await directory.sync(); } finally { await directory.close(); }
    }
    return createHash('sha256').update(bytes).digest('hex');
  } finally { if (handle) await handle.close(); await rm(temporary, {force:true}).catch(()=>{}); }
}

export async function atomicCopy(source,destination) {
  await mkdir(dirname(destination),{recursive:true});
  const temporary=`${destination}.${randomUUID()}.tmp`;
  try {
    // COPYFILE_EXCL prevents following an existing temporary-file link.
    await copyFile(source,temporary,1);
    const handle=await open(temporary,'r+');
    try { await handle.sync(); } finally { await handle.close(); }
    await rename(temporary,destination);
  } finally { await rm(temporary,{force:true}).catch(()=>{}); }
}

export async function managedDirectory(root,name) {
  const base=await realpath(root);
  const path=join(base,name);
  await mkdir(path,{recursive:true});
  const canonical=await realpath(path);
  if (!canonical.startsWith(base+sep)) throw Error(`Managed directory is outside the project: ${name}`);
  return canonical;
}

export async function receiveFile(stream, directory, limit) {
  await mkdir(directory, {recursive:true});
  const path = join(directory, randomUUID());
  const hash = createHash('sha256');
  let size = 0;
  const meter = new Transform({transform(chunk, encoding, callback) {
    size += chunk.length;
    if (size > limit) return callback(Error('File exceeds the supported size limit.'));
    hash.update(chunk); callback(null,chunk);
  }});
  try { await pipeline(stream, meter, createWriteStream(path,{flags:'wx',mode:0o600})); }
  catch (error) { await rm(path,{force:true}); throw error; }
  return {path,sha256:hash.digest('hex'),byte_length:size};
}

export class ProjectEngine {
  #child; #requests = new Map(); #sequence = 0; #closed = false;
  constructor(binary = process.env.FRACTALSYNC_PROJECT_BIN || join(repositoryRoot,'target','debug',`fractalsync_project${process.platform==='win32'?'.exe':''}`)) {
    this.#child = spawn(binary,['serve'],{cwd:repositoryRoot,stdio:['pipe','pipe','pipe']});
    createInterface({input:this.#child.stdout}).on('line',line=>{
      let response;
      try { response=JSON.parse(line); } catch { this.#fail(Error('Invalid response from the Rust project process.')); return; }
      const request=this.#requests.get(response.request_id);
      if (!request) return;
      this.#requests.delete(response.request_id);
      response.error ? request.reject(Error(response.error)) : request.resolve(response.result);
    });
    this.#child.stderr.on('data',chunk=>process.stderr.write(chunk));
    this.#child.on('error',error=>this.#fail(Error(`Cannot start the Rust project process: ${error.message}. Build with cargo build -p runtime_core --bin fractalsync_project.`)));
    this.#child.on('exit',(code,signal)=>this.#fail(Error(`Rust project process exited (${signal || code}).`)));
  }
  #fail(error) { this.#closed=true; for (const request of this.#requests.values()) request.reject(error); this.#requests.clear(); }
  request(input) {
    if (this.#closed) return Promise.reject(Error('Rust project process is unavailable.'));
    const request_id=++this.#sequence;
    return new Promise((resolve,reject)=>{
      this.#requests.set(request_id,{resolve,reject});
      this.#child.stdin.write(`${JSON.stringify({...input,request_id})}\n`,error=>{
        if (error) { this.#requests.delete(request_id); reject(error); }
      });
    });
  }
  close() { this.#child.stdin.end(); this.#child.kill(); }
}

export async function runProcess(command,args,{maxOutput=1024*1024}={}) {
  return new Promise((resolve,reject)=>{
    const child=spawn(command,args,{stdio:['ignore','pipe','pipe']});
    let stdout='',stderr='';
    child.stdout.on('data',chunk=>{stdout+=chunk; if(stdout.length>maxOutput){child.kill();reject(Error('Process output exceeded its limit.'));}});
    child.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-8192);});
    child.on('error',reject);
    child.on('exit',code=>code===0?resolve(stdout):reject(Error(`${command} failed: ${stderr.trim() || code}`)));
  });
}

export async function toolAvailable(command) { try { await runProcess(command,['-version'],{maxOutput:65536}); return true; } catch { return false; } }

export async function safeAssetPath(root,asset,{verify=true}={}) {
  if (!asset.location) throw Error(`Missing asset: ${asset.name}. Relink the original file.`);
  const {realpath}=await import('node:fs/promises');
  const base=await realpath(root);
  let path;
  try { path=await realpath(resolve(base,asset.location)); } catch { throw Error(`Missing asset: ${asset.name}. Relink the original file.`); }
  if (!path.startsWith(base+sep)) throw Error(`Asset is outside the project directory: ${asset.name}`);
  const info=await stat(path);
  if (!info.isFile() || info.size!==asset.byte_length) throw Error(`Asset size mismatch: ${asset.name}`);
  if (verify && await fingerprint(path)!==asset.sha256) throw Error(`Asset content mismatch: ${asset.name}. Relink the original file.`);
  return path;
}

export async function prepareAudio(engine,project,root) {
  const cacheRoot=await managedDirectory(root,'.cache');
  // Media decoding is a host capability, but its version and channel/downmix
  // recipe still affect the PCM consumed by the Rust provider. Do not reuse a
  // cache produced by a different decoder build.
  const hasAudio=project.source_bindings.some(b=>isAudioProvider(b.provider));
  const decoder=hasAudio?createHash('sha256').update('native-decode/1:mono:f32le:native-rate\n'+(await Promise.all(['ffmpeg','ffprobe'].map(command=>runProcess(command,['-version'])))).join('\n')).digest('hex'):'';
  const decoded=new Map();
  const verified=new Map();
  const results=[];
  try {
    for (const binding of project.source_bindings) {
      const provider=binding.provider;
      if (!isAudioProvider(provider)) continue;
      const asset=project.assets.find(a=>a.id===provider.asset_id);
      if (!asset) throw Error(`Missing audio asset for ${binding.source_id}.`);
      // Authenticate the source even on cache hits. An old analysis file is not
      // proof that an external asset still contains the promised bytes.
      let audioPath=verified.get(asset.id);
      if (!audioPath) { audioPath=await safeAssetPath(root,asset); verified.set(asset.id,audioPath); }
      const {key}=await engine.request({op:'audio_key',source_id:binding.source_id});
      const cacheKey=createHash('sha256').update(`${key}:${decoder}`).digest('hex');
      const cache_path=join(cacheRoot,`${cacheKey}.json`);
      if (await stat(cache_path).then(s=>s.size<=maxAudioCacheBytes).catch(()=>false)) {
        try {
          results.push(await engine.request({op:'audio',source_id:binding.source_id,cache_path,pcm_path:'',sample_rate:0}));
          continue;
        } catch { /* Corrupt/stale caches are replaceable; prepare from source. */ }
      }
      let pcm=decoded.get(asset.id);
      if (!pcm) {
        const probe=JSON.parse(await runProcess('ffprobe',['-v','error','-select_streams','a:0','-show_entries','stream=sample_rate,channels:format=duration','-of','json',audioPath]));
        const sample_rate=Number(probe.streams?.[0]?.sample_rate);
        if (!Number.isInteger(sample_rate) || sample_rate<8000 || sample_rate>192000) throw Error('Unsupported native audio sample rate.');
        const pcm_path=join(cacheRoot,`${randomUUID()}.f32le`);
        // Decode/downmix only. Rate conversion and analysis belong to Rust.
        await runProcess('ffmpeg',['-v','error','-nostdin','-i',audioPath,'-map','0:a:0','-ac','1','-c:a','pcm_f32le','-f','f32le','-y',pcm_path]);
        if (await fingerprint(audioPath)!==asset.sha256) { await rm(pcm_path,{force:true}); throw Error(`Audio changed during decoding: ${asset.name}`); }
        pcm={sample_rate,pcm_path}; decoded.set(asset.id,pcm);
      }
      const temporary=`${cache_path}.${randomUUID()}.tmp`;
      try {
        results.push(await engine.request({op:'audio',source_id:binding.source_id,cache_path:temporary,...pcm}));
        await rename(temporary,cache_path);
      } finally { await rm(temporary,{force:true}); }
    }
    return results;
  } finally { await Promise.all([...decoded.values()].map(p=>rm(p.pcm_path,{force:true}))); }
}

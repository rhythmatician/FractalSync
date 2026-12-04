import {createServer} from 'node:http';
import {createReadStream} from 'node:fs';
import {mkdir, open, readFile, readdir, rename, rm, stat} from 'node:fs/promises';
import {basename, extname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {randomUUID} from 'node:crypto';
import {pipeline} from 'node:stream/promises';
import {atomicWrite, fingerprint, isAudioProvider, managedDirectory, maxAssetBytes, maxDocumentBytes, prepareAudio, ProjectEngine, projectName, receiveFile, repositoryRoot, safeAssetPath, toolAvailable} from './project-files.mjs';

const staticRoot=dirnameOf(import.meta.url);
function dirnameOf(url) { return fileURLToPath(new URL('.',url)); }
const contentTypes={'.html':'text/html; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.frag':'text/plain; charset=utf-8'};
const mimeFor=name=>({'.wav':'audio/wav','.flac':'audio/flac','.mp3':'audio/mpeg','.m4a':'audio/mp4','.ogg':'audio/ogg','.aac':'audio/aac','.aiff':'audio/aiff'}[extname(name).toLowerCase()] || 'application/octet-stream');
const audioConfiguration=project=>JSON.stringify({bindings:project.source_bindings.filter(b=>isAudioProvider(b.provider)),assets:project.assets.map(a=>[a.id,a.sha256,a.byte_length]),transport:project.transport,duration_seconds:project.duration_seconds,engine_version:project.engine_version});

export class ProjectWorkspace {
  constructor(directory,{engine=new ProjectEngine()}={}) {
    this.directory=resolve(directory); this.engine=engine;
    this.revision=0; this.dirty=false; this.file_name=null; this.savedHash=null;
    this.archive=null; this.preparedRevision=null; this.warning=null; this.registry=[];
    this.tail=Promise.resolve();
  }
  transaction(work) { const pending=this.tail.then(work); this.tail=pending.catch(()=>{}); return pending; }
  async initialize() {
    try {
    await mkdir(this.directory,{recursive:true});
    await managedDirectory(this.directory,'.tmp');
    this.project=await this.engine.request({op:'new',id:randomUUID(),title:'Untitled',duration_seconds:60});
    this.registry=await this.engine.request({op:'registry'});
    this.preparedRevision=this.revision;
    this.capabilities={audio_decode:await toolAvailable('ffmpeg') && await toolAvailable('ffprobe'),video_export:false};
    try { const {chromium}=await import('../../frontend/node_modules/playwright/index.mjs'); this.capabilities.video_export=this.capabilities.audio_decode && await stat(process.env.PLAYWRIGHT_EXECUTABLE_PATH || chromium.executablePath()).then(()=>true).catch(()=>false); } catch { /* Optional export dependency. */ }
    return this;
    } catch (error) { this.engine.close(); throw error; }
  }
  assertRevision(revision) { if (revision!==this.revision) throw Error('This project changed while the operation was pending. Retry using its current revision.'); }
  async cleanup(path) {
    try { await rm(path,{force:true}); }
    catch (error) { this.warning=`The operation completed, but temporary/recovery cleanup failed: ${error.message}`; }
  }
  async session() {
    // Snapshot immutable document/capability state before filesystem awaits.
    // Session metadata stays available while Rust is preparing long media.
    const {project,registry,revision,dirty,file_name,archive,preparedRevision,warning}=this;
    const assets=await Promise.all(project.assets.map(async asset=>({id:asset.id,status:archive?'bundled':await safeAssetPath(this.directory,asset,{verify:false}).then(()=>preparedRevision===revision?'ready':'available').catch(()=>'missing')})));
    const recovery=await stat(join(this.directory,'.recovery.json')).then(()=>true).catch(()=>false);
    return {project,registry,revision,dirty,file_name,assets,capabilities:this.capabilities,prepared:preparedRevision===revision,recovery_available:recovery,warning};
  }
  async install(project,{file_name=null,savedHash=null,archive=null,dirty=false}={}) {
    // The Rust process installs only after a candidate has parsed and compiled.
    const candidate=await this.engine.request({op:'load',project});
    const registry=await this.engine.request({op:'registry'});
    const previousArchive=this.archive;
    this.project=candidate; this.registry=registry; this.revision++; this.dirty=dirty; this.file_name=file_name;
    this.savedHash=savedHash; this.archive=archive; this.preparedRevision=null; this.warning=null;
    if (previousArchive && previousArchive!==archive) await this.cleanup(previousArchive);
    return this.session();
  }
  async autosave() {
    // One atomic recovery record binds the authored revision to its still-lazy
    // portable source. Media need not be unpacked to make an edit recoverable.
    try { await atomicWrite(join(this.directory,'.recovery.json'),`${JSON.stringify({project:this.project,archive:this.archive?basename(this.archive):null})}\n`); this.warning=null; }
    catch (error) { this.warning=`Recovery copy could not be written: ${error.message}`; }
  }
  async create({title='Untitled',duration_seconds=60}={}) {
    const project=await this.engine.request({op:'new',id:randomUUID(),title,duration_seconds});
    const registry=await this.engine.request({op:'registry'});
    const previousArchive=this.archive;
    this.project=project; this.registry=registry; this.revision++; this.dirty=true; this.file_name=null; this.savedHash=null; this.archive=null; this.preparedRevision=null;
    if (previousArchive) await this.cleanup(previousArchive);
    await this.autosave(); return this.session();
  }
  async update({project,revision}) {
    this.assertRevision(revision);
    const retainPrepared=this.preparedRevision===this.revision && audioConfiguration(project)===audioConfiguration(this.project);
    const candidate=await this.engine.request({op:'load',project});
    const registry=await this.engine.request({op:'registry'});
    this.project=candidate; this.registry=registry; this.revision++; this.dirty=true; this.preparedRevision=retainPrepared?this.revision:null;
    await this.autosave(); return this.session();
  }
  async openSaved(name) {
    const file_name=projectName(name),path=join(this.directory,file_name);
    const hash=await fingerprint(path);
    if (!hash) throw Error('Project file was not found.');
    const project=await this.engine.request({op:'read',path});
    // Detect an external replacement between hashing and the actual read.
    if (await fingerprint(path)!==hash) throw Error('Project changed while opening it. Retry.');
    return this.install(project,{file_name,savedHash:hash});
  }
  async importFile(path) {
    const project=await this.engine.request({op:'read',path});
    const signature=Buffer.alloc(4),handle=await open(path,'r');
    try { await handle.read(signature,0,4,0); } finally { await handle.close(); }
    const archive=signature.equals(Buffer.from([80,75,3,4]))?path:null;
    const result=await this.install(project,{archive});
    if (!archive) await this.cleanup(path);
    return result;
  }
  async recover() {
    const path=join(this.directory,'.recovery.json');
    if ((await stat(path)).size>maxDocumentBytes) throw Error('Recovery record is too large.');
    const record=JSON.parse(await readFile(path,'utf8'));
    const project=record.project;
    let archive=null;
    if (record.archive && typeof record.archive==='string' && /^[a-f0-9-]+$/i.test(record.archive)) {
      const candidate=join(this.directory,'.tmp',record.archive);
      if (await stat(candidate).then(()=>true).catch(()=>false)) archive=candidate;
    }
    // Materialized content is addressed by its promised bytes, so a crash after
    // extraction but before autosave cannot strand a previous relative path.
    if (!archive && Array.isArray(project?.assets)) for (const asset of project.assets) {
      if (/^[a-f0-9]{64}$/.test(asset.sha256) && await stat(join(this.directory,'media',asset.sha256)).then(s=>s.size===asset.byte_length).catch(()=>false)) asset.location=`media/${asset.sha256}`;
    }
    return this.install(project,{dirty:true,archive});
  }
  async materialize() {
    if (!this.archive) return;
    const previousArchive=this.archive;
    const imported=await this.engine.request({op:'unpack',path:this.archive,root:this.directory});
    // Preserve edits made after opening the portable archive. Only byte-addressed
    // locations from the imported manifest are reconciled here.
    const candidate=structuredClone(this.project);
    for (const asset of candidate.assets) {
      const match=imported.assets.find(a=>a.id===asset.id && a.sha256===asset.sha256 && a.byte_length===asset.byte_length);
      if (match) asset.location=match.location;
    }
    this.project=await this.engine.request({op:'load',project:candidate});
    this.archive=null;
    await this.cleanup(previousArchive);
  }
  async save({name,revision,overwrite=false}) {
    this.assertRevision(revision);
    const file_name=projectName(name || this.file_name || this.project.title);
    const path=join(this.directory,file_name);
    const expectedHash=file_name===this.file_name?this.savedHash:await fingerprint(path);
    if (file_name!==this.file_name && expectedHash!==null && !overwrite) throw Error('That filename already exists. Choose another name or confirm replacement.');
    await this.materialize();
    const bytes=`${JSON.stringify(this.project,null,2)}\n`;
    const hash=await atomicWrite(path,bytes,{expectedHash});
    this.savedHash=hash; this.file_name=file_name; this.dirty=false;
    await this.cleanup(join(this.directory,'.recovery.json'));
    return this.session();
  }
  async addAsset(upload,name,existingId) {
    const existing=existingId?this.project.assets.find(a=>a.id===existingId):null;
    if (existingId && !existing) throw Error('Unknown asset to relink.');
    if (existing && (existing.sha256!==upload.sha256 || existing.byte_length!==upload.byte_length)) throw Error('The selected file does not match the saved asset hash and size.');
    const location=`media/${upload.sha256}`;
    const media=await managedDirectory(this.directory,'media');
    await rename(upload.path,join(media,upload.sha256));
    const asset=existing?{...existing,location}:{id:randomUUID(),name:basename(name || 'audio'),media_type:mimeFor(name || ''),sha256:upload.sha256,byte_length:upload.byte_length,location};
    if (existing) {
      const candidate=structuredClone(this.project); candidate.assets[candidate.assets.findIndex(a=>a.id===existing.id)]=asset;
      await this.update({project:candidate,revision:this.revision});
    }
    return {asset,session:await this.session()};
  }
  async prepare(revision) {
    this.assertRevision(revision);
    if (this.preparedRevision===revision) {
      const required=new Set(this.project.source_bindings.filter(b=>isAudioProvider(b.provider)).map(b=>b.provider.asset_id));
      for (const asset of this.project.assets.filter(a=>required.has(a.id))) await safeAssetPath(this.directory,asset);
      return {session:await this.session(),sources:[]};
    }
    await this.materialize();
    await this.engine.request({op:'begin_prepare'});
    let sources,prepared,registry;
    try {
      sources=await prepareAudio(this.engine,this.project,this.directory);
      prepared=await this.engine.request({op:'document'});
      registry=await this.engine.request({op:'registry'});
      await this.engine.request({op:'commit_prepare'});
    } catch (error) {
      try { await this.engine.request({op:'abort_prepare'}); }
      catch (rollback) { throw new AggregateError([error,rollback],`${error.message} Previous native state could not be restored: ${rollback.message}`); }
      throw error;
    }
    // Audio-driven geometry can reproject a coupled incoming Map handle.
    // The native compiled document is the authority for save/export as well
    // as playback; publish any such edit as an ordinary authored revision.
    if (JSON.stringify(prepared)!==JSON.stringify(this.project)) {
      this.project=prepared; this.registry=registry;
      this.revision++; this.dirty=true;
      await this.autosave();
    }
    this.preparedRevision=this.revision;
    return {session:await this.session(),sources};
  }
  async query(op,input) { this.assertRevision(input.revision); const {revision,...data}=input; return this.engine.request({...data,op}); }
  async frame(input) { this.assertRevision(input.revision); return this.engine.request({op:'frame',time_seconds:input.time_seconds}); }
  async trace(input) { this.assertRevision(input.revision); return {...await this.engine.request({op:'trace',start_seconds:input.start_seconds,end_seconds:input.end_seconds,points:input.points}),revision:this.revision}; }
  async export(kind,{fps=60,width=1280,height=720,origin}={}) {
    if (!['portable','performance','video'].includes(kind)) throw Error('Unknown export type.');
    if (!Number.isInteger(fps) || fps<1 || fps>120) throw Error('Export fps must be an integer from 1 to 120.');
    const temporary=await managedDirectory(this.directory,'.tmp');
    const path=join(temporary,`${randomUUID()}${kind==='portable'?'.fractalsync.zip':kind==='video'?'.mp4':'.performance.json'}`);
    if (kind==='portable') { await this.materialize(); await this.engine.request({op:'pack',root:this.directory,path}); }
    else if (kind==='performance' || kind==='video') {
      await this.prepare(this.revision);
      const performance=kind==='performance'?path:`${path}.json`;
      await this.engine.request({op:'export',path:performance,fps});
      if (kind==='video') {
        try {
          if (!this.capabilities.video_export) throw Error('Video export requires FFmpeg and Playwright Chromium. See docs/project-format.md.');
          const {exportVideo}=await import('./video-export.mjs');
          await exportVideo({performance,output:path,project:this.project,root:this.directory,origin,fps,width,height});
        } finally { await rm(performance,{force:true}); }
      }
    } else throw Error('Unknown export type.');
    return path;
  }
  close() { this.engine.close(); }
}

async function jsonBody(request) {
  const chunks=[]; let size=0;
  for await (const chunk of request) { size+=chunk.length; if (size>maxDocumentBytes) throw Error('Request is too large.'); chunks.push(chunk); }
  return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}');
}

function jsonResponse(response,value,status=200) { response.writeHead(status,{'Content-Type':'application/json','Cache-Control':'no-store'}); response.end(JSON.stringify(value)); }

export async function startServer({directory=join(repositoryRoot,'native-projects'),port=3192}={}) {
  const workspace=await new ProjectWorkspace(directory).initialize();
  let origin;
  const server=createServer(async (request,response)=>{
    try {
      const url=new URL(request.url,origin);
      if (request.headers.host!==new URL(origin).host && request.headers.host!==`localhost:${new URL(origin).port}`) throw Error('Unrecognized local host.');
      if (request.method!=='GET' && request.headers.origin && ![origin,origin.replace('127.0.0.1','localhost')].includes(request.headers.origin)) throw Error('Cross-origin project writes are not allowed.');
      if (request.headers['sec-fetch-site']==='cross-site') throw Error('Cross-site access is not allowed.');
      if (request.method==='GET' && url.pathname==='/api/session') return jsonResponse(response,await workspace.session());
      if (request.method==='GET' && url.pathname==='/api/files') return jsonResponse(response,{files:(await readdir(workspace.directory,{withFileTypes:true})).filter(f=>f.isFile() && f.name.endsWith('.fractalsync') && !f.name.startsWith('.')).map(f=>f.name).sort()});
      if (request.method==='POST' && ['/api/open','/api/assets'].includes(url.pathname)) {
        const upload=await receiveFile(request,await managedDirectory(workspace.directory,'.tmp'),url.pathname==='/api/open'?4*maxAssetBytes:maxAssetBytes);
        try {
          const result=await workspace.transaction(()=>url.pathname==='/api/open'?workspace.importFile(upload.path):workspace.addAsset(upload,decodeURIComponent(String(request.headers['x-filename'] || 'audio')),request.headers['x-asset-id']));
          return jsonResponse(response,result);
        } catch (error) { await rm(upload.path,{force:true}); throw error; }
      }
      if (request.method==='POST' && url.pathname.startsWith('/api/')) {
        const body=await jsonBody(request);
        const operations={
          '/api/new':()=>workspace.create(body),'/api/update':()=>workspace.update(body),
          '/api/open-saved':()=>workspace.openSaved(body.name),'/api/save':()=>workspace.save(body),
          '/api/recover':()=>workspace.recover(),'/api/prepare':()=>workspace.prepare(body.revision),
          '/api/frame':()=>workspace.frame(body),'/api/trace':()=>workspace.trace(body),
          '/api/transport':()=>workspace.query('transport',body),'/api/authoring':()=>workspace.query('authoring',body),
          '/api/bezier-authoring':()=>workspace.query('bezier_authoring',body),
          '/api/landmark-authoring':()=>workspace.query('landmark_authoring',body),
          '/api/map-authoring':()=>workspace.query('map_authoring',body),'/api/map-preview':()=>workspace.query('map_preview',body),
        };
        if (!operations[url.pathname]) throw Error('Unknown project operation.');
        return jsonResponse(response,await workspace.transaction(operations[url.pathname]));
      }
      if (request.method==='GET' && url.pathname==='/api/export') {
        const kind=url.searchParams.get('kind') || 'portable';
        const path=await workspace.transaction(()=>workspace.export(kind,{fps:Number(url.searchParams.get('fps') || 60),width:Number(url.searchParams.get('width') || 1280),height:Number(url.searchParams.get('height') || 720),origin}));
        response.writeHead(200,{'Content-Type':kind==='portable'?'application/zip':kind==='video'?'video/mp4':'application/json','Content-Disposition':`attachment; filename="${kind==='portable'?'project.fractalsync.zip':kind==='video'?'performance.mp4':'performance.json'}"`,'Content-Length':(await stat(path)).size});
        try { await pipeline(createReadStream(path),response); } finally { await rm(path,{force:true}); }
        return;
      }
      if (request.method==='GET' && url.pathname.startsWith('/api/media/')) {
        const id=decodeURIComponent(url.pathname.slice('/api/media/'.length));
        if (!workspace.project.assets.some(a=>a.id===id)) throw Error('Unknown media asset.');
        await workspace.transaction(()=>workspace.materialize());
        const asset=workspace.project.assets.find(a=>a.id===id);
        const path=await safeAssetPath(workspace.directory,asset);
        const size=(await stat(path)).size;
        const range=request.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
        const start=range?Number(range[1]):0,end=range&&range[2]?Math.min(Number(range[2]),size-1):size-1;
        if (start>end || end>=size) { response.writeHead(416,{'Content-Range':`bytes */${size}`}); response.end(); return; }
        const headers={'Content-Type':asset.media_type,'Accept-Ranges':'bytes','Content-Length':end-start+1};
        if (range) headers['Content-Range']=`bytes ${start}-${end}/${size}`;
        response.writeHead(range?206:200,headers);
        await pipeline(createReadStream(path,{start,end}),response); return;
      }
      const staticFiles={'/':'editor.html','/editor.mjs':'editor.mjs','/editor-playback.mjs':'editor-playback.mjs','/editor.css':'editor.css','/render.mjs':'render.mjs','/editor-spline.mjs':'editor-spline.mjs','/editor-transport.mjs':'editor-transport.mjs','/editor-map.mjs':'editor-map.mjs','/editor-landmark.mjs':'editor-landmark.mjs'};
      const path=url.pathname==='/shader'?join(repositoryRoot,'shared/shaders/julia.frag'):staticFiles[url.pathname]?join(staticRoot,staticFiles[url.pathname]):null;
      if (request.method!=='GET' || !path) { response.writeHead(404); response.end('Not found'); return; }
      response.writeHead(200,{'Content-Type':contentTypes[extname(path)],'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});
      response.end(await readFile(path));
    } catch (error) { if (!response.headersSent) jsonResponse(response,{error:error.message},400); else response.destroy(error); }
  });
  await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(port,'127.0.0.1',resolve);}).catch(error=>{workspace.close();throw error;});
  origin=`http://127.0.0.1:${server.address().port}`;
  server.on('close',()=>workspace.close());
  return {server,workspace,origin};
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const args=process.argv.slice(2);
  const option=(flag,fallback)=>{const i=args.indexOf(flag);return i<0?fallback:args[i+1];};
  startServer({directory:resolve(option('--project-dir',join(repositoryRoot,'native-projects'))),port:Number(option('--port','3192'))}).then(({server,origin})=>{
    console.log(`FractalSync project workspace: ${origin}`);
    const close=()=>server.close();process.on('SIGINT',close);process.on('SIGTERM',close);
  }).catch(error=>{console.error(error.message);process.exitCode=1;});
}

import {copyFile, mkdtemp, realpath, rm} from 'node:fs/promises';
import {basename,dirname, resolve, join} from 'node:path';
import {tmpdir} from 'node:os';
import {ProjectWorkspace,startServer} from './serve.mjs';
import {atomicCopy} from './project-files.mjs';

// Headless host for media decoding/packaging; every evaluated value comes from
// the same long-lived Rust process used by the GUI.
const [operation,input,output,...args]=process.argv.slice(2);
async function main() {
  if (!input || !output || !['performance','portable','video'].includes(operation)) throw Error('Usage: node scripts/project/cli.mjs performance|portable|video PROJECT OUTPUT [--fps 60]');
  const projectPath=resolve(input),directory=dirname(projectPath);
  const canonicalInput=await realpath(projectPath);
  const destination=resolve(output);
  const canonicalOutput=await realpath(destination).catch(async()=>join(await realpath(dirname(destination)).catch(()=>dirname(destination)),basename(destination)));
  if (canonicalInput===canonicalOutput) throw Error('Export output must be different from the authored project file.');
  const fpsIndex=args.indexOf('--fps'),fps=fpsIndex<0?60:Number(args[fpsIndex+1]);
  let workspace,server,origin;
  if (operation==='video') ({workspace,server,origin}=await startServer({directory,port:0}));
  else workspace=await new ProjectWorkspace(directory).initialize();
  try {
    // importFile may retain/delete its input; always give it a private copy.
    const temporary=await mkdtemp(join(tmpdir(),'fractalsync-project-'));
    try {
      const copy=join(temporary,'input'); await copyFile(projectPath,copy);
      await workspace.importFile(copy);
      const result=await workspace.export(operation,{fps,origin});
      try { await atomicCopy(result,resolve(output)); }
      finally { await rm(result,{force:true}); }
      console.log(resolve(output));
    } finally { await rm(temporary,{recursive:true,force:true}); }
  } finally { if (server) await new Promise(resolve=>server.close(resolve)); else workspace.close(); }
}
main().catch(error=>{console.error(error.message);process.exitCode=1;});

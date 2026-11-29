import {createReadStream} from 'node:fs';
import {readFile,stat} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
const [scorePath, audioPath, portArg = '3191'] = process.argv.slice(2);
if (!scorePath || !audioPath) throw Error('Expected a rehearsal JSON path and a studio audio path');
const port = Number(portArg);
const root = fileURLToPath(new URL('../../frontend', import.meta.url));
const {createServer} = await import('../../frontend/node_modules/vite/dist/node/index.js');
const audio = resolve(audioPath);
const size=(await stat(audio)).size;
const server=await createServer({root,configFile:false,appType:'custom',server:{host:'127.0.0.1',port,strictPort:true}});
const files={
  '/rehearsal':['text/html; charset=utf-8',fileURLToPath(new URL('./rehearsal.html', import.meta.url))],
  '/__rehearsal.json':['application/json',resolve(scorePath)],
  '/api/shader/julia.frag':['text/plain',resolve(root,'../shared/shaders/julia.frag')],
};
server.middlewares.use(async(req,res,next)=>{
  try {
    const url=req.url?.split('?')[0];
    if(Object.hasOwn(files,url)){
      const [type,path]=files[url];
      res.setHeader('Content-Type',type);
      return res.end(await readFile(path));
    }
    if(url!=='/__studio.mp3') return next();
    const range=req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
    const start=range?Number(range[1]):0;
    const end=range?.[2]?Math.min(size-1,Number(range[2])):size-1;
    if(start>end||start>=size){res.writeHead(416,{'Content-Range':'bytes */'+size});return res.end();}
    res.setHeader('Content-Type','audio/mpeg');
    res.setHeader('Accept-Ranges','bytes');
    res.setHeader('Content-Length',end-start+1);
    if(range){res.statusCode=206;res.setHeader('Content-Range',`bytes ${start}-${end}/${size}`);}
    if(req.method==='HEAD')return res.end();
    createReadStream(audio,{start,end}).pipe(res);
  } catch(error){next(error);}
});
await server.listen();
console.log(`http://127.0.0.1:${port}/rehearsal`);

import {createReadStream} from 'node:fs';
import {readFile,stat} from 'node:fs/promises';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const work=resolve('scripts/lateralus');
const root=resolve('frontend');
const {createServer}=await import(pathToFileURL(resolve('frontend/node_modules/vite/dist/node/index.js')));
const audio=resolve(process.argv[3]);
const shaderPath=resolve(root,'../shared/shaders/julia.frag');
const backgroundShader=resolve(work,'chorus-background.glsl');
if (!process.argv[2] || !process.argv[3]) throw Error('Expected a rehearsal JSON path and a studio audio path');
const size=(await stat(audio)).size;
const server=await createServer({root,configFile:false,appType:'custom',server:{host:'127.0.0.1',port:3191,strictPort:true}});
const files={
  '/performance-live':['text/html; charset=utf-8',resolve(work,'performance-live.html')],
  '/performance':['text/html; charset=utf-8',resolve(work,'performance.html')],
  '/__performance_demo.json':['application/json',resolve('docs/examples/performance-demo.json')],
  '/__performance_shader.frag':['text/plain',shaderPath],
  '/rehearsal':['text/html; charset=utf-8',resolve(work,'rehearsal.html')],
  '/__rehearsal.json':['application/json',resolve(process.argv[2])],
};
server.middlewares.use(async(req,res,next)=>{
  try {
    const url=req.url?.split('?')[0];
if(url==='/api/shader/julia.frag'){
const [shader,background]=await Promise.all([readFile(shaderPath,'utf8'),readFile(backgroundShader,'utf8')]);
const main='vec3 shadePixel(vec2 fragCoord) {';
const shading='return clamp(base, 0.0, 1.0);';
if(![main,shading].every(marker=>shader.includes(marker)))throw Error('Julia shader no longer matches the rehearsal extension');
const source=shader.replace(main,`${background}\n${main}`)
  .replace(shading,`if (u_rehearsalBackground > 0.0) {
    float exterior = smoothstep(0.0025, 0.035, dem / diag);
    if (exterior > 0.0) {
      vec3 texture = rehearsalBackground(z0, u_juliaSeed);
      base = mix(base, texture, exterior * u_rehearsalBackground * 0.76);
    }
  }
  ${shading}`);
res.setHeader('Content-Type','text/plain');
return res.end(source);
}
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
console.log('http://127.0.0.1:3191/rehearsal');

// New estates around Dublin, filmed frame by frame from the budget map.
// PLAYWRIGHT=/path/to/node_modules/playwright/index.mjs node viz/estates_video.mjs OUT.mp4 [seconds,to,preview  DIR]
import {spawn} from 'node:child_process';import {writeFileSync} from 'node:fs';import {fileURLToPath} from 'node:url';import {dirname,resolve} from 'node:path';
const {chromium}=await import(process.env.PLAYWRIGHT||'playwright');
const ROOT=resolve(dirname(fileURLToPath(import.meta.url)),'..'),[out,stills,dir]=process.argv.slice(2),W=1080,H=1350,FPS=30;
const b=await chromium.launch({channel:'chrome',args:['--use-angle=gl','--ignore-gpu-blocklist']});
const p=await b.newPage({viewport:{width:W/2,height:H/2},deviceScaleFactor:2});p.on('pageerror',e=>console.log('ERR',e.message));
await p.goto(`file://${ROOT}/plots/budget_map/index.html#budget=300&year=2025`);await p.waitForFunction(()=>window.ready,null,{timeout:60000});
const total=await p.evaluate(()=>{
  map.setPixelRatio(2);let dots=2;Object.defineProperty(window,'devicePixelRatio',{get:()=>dots}); // lets the dots shrink a little in the wide view
  playing=true; // stops the page rewriting its own panel on every move
  document.head.insertAdjacentHTML('beforeend',`<style>#ask,#find,#time,#key,#card,#lens,#lensinfo,.maplibregl-control-container{display:none!important}
   #film{position:absolute;inset:0;z-index:9;font-family:"Instrument Sans"}#film .top{position:absolute;left:0;right:0;top:0;height:148px;background:#FAF7F1;border-radius:0 0 26px 26px;box-shadow:0 6px 24px #3a2f1c26}
   #film h1{position:absolute;left:28px;top:24px;font-size:46px;letter-spacing:-.025em}#film p{position:absolute;left:29px;top:85px;margin:0;font-size:24px;font-variant-numeric:tabular-nums}#film p b{font-weight:700}
   #film .yr{position:absolute;right:26px;top:30px;background:#F2BE22;border-radius:9px;padding:0 13px;font:800 50px/68px "Bricolage Grotesque";letter-spacing:-.02em;font-variant-numeric:tabular-nums}
   #film .end{position:absolute;left:0;right:0;bottom:0;height:44px;background:#FAF7F1;padding:8px 28px;font-size:11px;line-height:1.35;color:#625E55}</style>`);
  document.body.insertAdjacentHTML('beforeend','<div id="film"><div class="top"><h1></h1><p></p><span class="yr"></span></div><div class="end">Mustard: new builds. Grey: other homes sold since 2010. Streets are as they are today.<br>Property Price Register, planning register, NBCO. Map © OpenMapTiles © OpenStreetMap</div></div>');
  for(const l of map.getStyle().layers)if(l.type==='symbol'&&/highway|road|poi|housenumber|water|airport|aeroway/.test(l.id))map.setLayoutProperty(l.id,'visibility','none');
  const pad={top:165,bottom:60,left:18,right:18},mc=(x,y)=>{const q=maplibregl.MercatorCoordinate.fromLngLat([x,y]);return[q.x-M.cx,q.y-M.cy]};
  const est=n=>{const e=M.estates.find(x=>x.n===n),c=map.cameraForBounds([e.box.slice(0,2),e.box.slice(2)],{padding:pad});return{e,c:[c.center.lng,c.center.lat],z:Math.min(c.zoom,15.3),xy:[...mc(e.box[0],e.box[3]),...mc(e.box[2],e.box[1])]}};
  const A=est('Hollystown'),B=est('Adamstown'),C=est('Seven Mills'),w=map.cameraForBounds([[-6.56,53.19],[-6.03,53.51]],{padding:{top:155,bottom:48,left:0,right:0}}),Z={c:[w.center.lng,w.center.lat],z:w.zoom,xy:[-1,-1,1,1]};
  // new homes inside the closing view, month by month
  map.jumpTo({center:Z.c,zoom:Z.z});const nw=map.unproject([0,148]),se=map.unproject([innerWidth,innerHeight-44]),a=mc(nw.lng,nw.lat),q=mc(se.lng,se.lat),cum=new Float64Array(193);
  for(let h=0;h<M.H;h++){const x=D.hx[h]*M.unit,y=D.hy[h]*M.unit;if(D.born[h]&&x>a[0]&&x<q[0]&&y>a[1]&&y<q[1])cum[D.month[D.first[h]]+1]++}for(let i=1;i<193;i++)cum[i]+=cum[i-1];
  const by=(e,T)=>{const v=y=>y<2010?0:e.by[Math.min(2025,y)-2010],f=T/12,y=2009+Math.floor(f);return Math.round(v(y)+(v(y+1)-v(y))*(f%1))};
  const tw=(y)=>(y-2009)*12;
  // [length, from place, to place, from month, to month]
  const cut=[[1.5,A,A,tw(2015),tw(2015)],[3.8,A,A,tw(2015),192],[.8,A,A,192,192],[1.5,A,B,192,tw(2016)],[.3,B,B,tw(2016),tw(2016)],[2.9,B,B,tw(2016),192],[.7,B,B,192,192],[1.4,B,C,192,tw(2022)],[.3,C,C,tw(2022),tw(2022)],[2,C,C,tw(2022),192],[.7,C,C,192,192],[2,C,Z,192,1],[4.6,Z,Z,1,192],[3.2,Z,Z,192,192]];
  const ez=k=>k<.5?4*k**3:1-(2-2*k)**3/2,F=document.querySelector('#film'),[h1,sub,yr]=[F.querySelector('h1'),F.querySelector('p'),F.querySelector('.yr')];
  window.seek=t=>{let i=0;while(i<cut.length-1&&t>=cut[i][0])t-=cut[i++][0];const[len,P,Q,m0,m1]=cut[i],k=Math.min(1,t/len),fly=P!==Q,s=fly?ez(k):k;
    T=m0+(m1-m0)*s;soft=m0!==m1?4:m0===192?4*Math.max(0,1-t/.6):0;grow=1;const at=fly&&k>=.5?Q:P;story={xy:fly?[-1,-1,1,1]:at.xy};
    const dip=fly&&Q!==Z?2.6*Math.sin(Math.PI*s):0;
    dots=Q===Z?2-.75*(P===Z?1:s):2;
    // when zooming out, move the centre as the view widens so the place stays in shot
    const g=fly&&Q===Z?(2**-(P.z+(Q.z-P.z)*s)-2**-P.z)/(2**-Q.z-2**-P.z):s;
    map.jumpTo({center:[0,1].map(j=>P.c[j]+(Q.c[j]-P.c[j])*g),zoom:P.z+(Q.z-P.z)*s-dip});
    const y=Math.max(2010,Math.min(2025,Math.ceil(T/12-1e-6)+2009)),e=at.e;yr.textContent=y;
    h1.textContent=e?e.n:i===cut.length-1?'Dublin, growing':'Around Dublin';const n=e?by(e,T):Math.round(cum[Math.floor(T)]);
    sub.innerHTML=i===0?`<b>1 home</b> sold here in six years`:`<b>${n.toLocaleString('en-IE')}</b> new home${n===1?'':'s'}${e?' sold here':' since 2010'}`;map.triggerRepaint()};
  window.settled=()=>new Promise(ok=>{const go=()=>requestAnimationFrame(()=>ok());map.once('idle',go);setTimeout(go,9000);map.triggerRepaint()});
  return cut.reduce((s,c)=>s+c[0],0)});
const shot=async t=>{await p.evaluate(t=>{seek(t);return settled()},t);return p.screenshot({type:'jpeg',quality:96,scale:'device'})};
await p.waitForTimeout(1500);
if(stills){for(const t of stills.split(','))writeFileSync(`${dir}/still_${t}.jpg`,await shot(+t));console.log('length',total)}
else{const ff=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-c:v','mjpeg','-r',FPS,'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-crf','19','-preset','slow','-movflags','+faststart',out],{stdio:['pipe','inherit','inherit']});
  ff.on('exit',c=>{if(c){console.error('ffmpeg failed');process.exit(1)}});
  const N=Math.round(total*FPS);for(let i=0;i<N;i++){const f=await shot(i/FPS);if(!ff.stdin.write(f))await new Promise(r=>ff.stdin.once('drain',r));if(i%100===0)console.log(i,'/',N)}
  ff.stdin.end();await new Promise(r=>ff.on('close',r));console.log('saved',out)}
await b.close();

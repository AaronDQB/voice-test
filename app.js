const $=id=>document.getElementById(id);
const HF='https://huggingface.co/diffusionstudio/piper-voices/resolve/main/';
const log=t=>$('log').textContent+=t+'\n';
const player=$('player');
ort.env.wasm.numThreads=1;            // GitHub Pages cannot enable multi-threading by itself
ort.env.wasm.wasmPaths=new URL('./',location.href).href;
let phonemizerFiles=null,session=null,config=null,loaded='',run=0,queue=[],waiting=false,finished=false;

async function cached(url,label){
  const cache=await caches.open('voices');
  let res=await cache.match(url);
  if(!res){
    log('Downloading '+label+' (needs internet, once)…');
    const net=await fetch(url);
    if(!net.ok)throw Error('Download failed: '+net.status);
    const blob=await net.blob();
    await cache.put(url,new Response(blob));
    return blob;
  }
  return res.blob();
}
async function load(voice){
  if(loaded===voice)return;
  const t=performance.now();
  config=JSON.parse(await(await cached(HF+voice+'.onnx.json','voice settings')).text());
  const model=await(await cached(HF+voice+'.onnx','voice model')).arrayBuffer();
  await session?.release();
  session=await ort.InferenceSession.create(model,{executionProviders:['wasm']});
  loaded=voice;
  log(`Voice ready in ${((performance.now()-t)/1000).toFixed(1)} s`);
}
async function phonemes(text){
  let ids,err='';
  phonemizerFiles||=Promise.all(['piper_phonemize.wasm','piper_phonemize.data'].map(f=>fetch(f).then(r=>r.arrayBuffer())));
  const[wasmBinary,data]=await phonemizerFiles;   // loaded once, reused for every sentence
  const m=await createPiperPhonemize({wasmBinary,getPreloadedPackage:()=>data,print:d=>ids=JSON.parse(d).phoneme_ids,printErr:d=>err+=d});
  m.callMain(['-l',config.espeak.voice,'--input',JSON.stringify([{text}]),'--espeak_data','/espeak-ng-data']);
  if(!ids)throw Error('Could not process text. '+err);
  return ids;
}
function wav(pcm,rate,silence){
  const n=pcm.length+Math.round(rate*silence),v=new DataView(new ArrayBuffer(44+n*2));
  const str=(o,s)=>[...s].forEach((c,i)=>v.setUint8(o+i,c.charCodeAt(0)));
  str(0,'RIFF');v.setUint32(4,36+n*2,true);str(8,'WAVEfmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
  v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,n*2,true);
  pcm.forEach((s,i)=>v.setInt16(44+i*2,Math.max(-1,Math.min(1,s))*32767,true));
  return{blob:new Blob([v],{type:'audio/wav'}),seconds:n/rate};
}
async function speak(text){
  const ids=await phonemes(text),i=config.inference;
  const feeds={
    input:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]),
    input_lengths:new ort.Tensor('int64',BigInt64Array.from([BigInt(ids.length)]),[1]),
    scales:new ort.Tensor('float32',Float32Array.from([i.noise_scale,i.length_scale,i.noise_w]),[3])
  };
  if(config.num_speakers>1)feeds.sid=new ort.Tensor('int64',BigInt64Array.from([0n]),[1]);
  return(await session.run(feeds)).output.data;
}
function playNext(){
  const clip=queue.shift();
  if(!clip){waiting=true;if(finished)log('Playback finished.');return}
  waiting=false;
  URL.revokeObjectURL(player.src);
  player.src=URL.createObjectURL(clip);
  player.play().catch(()=>log('Tap the play button above to start.'));
}
player.onended=playNext;
function stop(){run++;queue=[];waiting=false;player.pause()}
$('stop').onclick=stop;
$('go').onclick=async()=>{
  stop();const my=run;$('log').textContent='';finished=false;
  // Unlock audio during the tap, as iOS requires.
  player.src=URL.createObjectURL(wav(new Float32Array(0),22050,.1).blob);player.play().catch(()=>{});
  waiting=false;
  try{
    await load($('voice').value);
    const paras=$('text').value.split(/\n\s*\n/).filter(p=>p.trim());
    let made=0,took=0,stalls=0,count=0;
    for(const p of paras){
      const sents=p.match(/[^.!?]+[.!?]*["”’)]*\s*/g)||[p];
      for(const [k,s] of sents.entries()){
        if(!/[\p{L}\p{N}]/u.test(s))continue;
        const t=performance.now(),pcm=await speak(s.trim());
        if(my!==run)return;
        const clip=wav(pcm,config.audio.sample_rate,k===sents.length-1?1:.4);
        took+=(performance.now()-t)/1000;made+=clip.seconds;count++;
        queue.push(clip.blob);
        if(waiting||player.paused){if(waiting&&count>1)stalls++;playNext()}
      }
    }
    finished=true;
    log(`RESULT: ${made.toFixed(0)} s of audio made in ${took.toFixed(0)} s (${(made/took).toFixed(1)}x real time). Stalls: ${stalls}.`);
  }catch(e){log('ERROR: '+e.message)}
};
if('serviceWorker'in navigator){
  navigator.serviceWorker.register('sw.js').then(()=>navigator.serviceWorker.ready).then(()=>$('offline').textContent='App files are saved for offline use.').catch(e=>$('offline').textContent='Offline setup failed: '+e.message);
}
navigator.storage?.persist?.();

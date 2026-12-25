// Makes the audio away from the page, so playback and buttons are never held up.
importScripts('ort.wasm.min.js','piper_phonemize.js');
const HF='https://huggingface.co/diffusionstudio/piper-voices/resolve/main/';
let phonemizerFiles=null,session=null,config=null,loaded='',speaker=0;
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./',location.href).href;
async function cached(url,label){
  const cache=await caches.open('voices');
  let res=await cache.match(url);
  if(!res){
    postMessage({say:'Downloading '+label+' (needs internet, once)…'});
    const net=await fetch(url);
    if(!net.ok)throw Error('Download failed: '+net.status);
    const blob=await net.blob();
    await cache.put(url,new Response(blob));
    return blob;
  }
  return res.blob();
}
async function load(voice){
  const[path,sid]=voice.split('#'),base=path.startsWith('https:')?path:HF+path;
  speaker=+sid||0;
  if(loaded===path)return;
  config=JSON.parse(await(await cached(base+'.onnx.json','voice settings')).text());
  const model=await(await cached(base+'.onnx','voice model')).arrayBuffer();
  await session?.release();
  session=await ort.InferenceSession.create(model,{executionProviders:['wasm'],enableCpuMemArena:false,enableMemPattern:false});
  loaded=path;
  postMessage({say:''});
}
// Preparing text is memory-hungry on a phone, so do many sentences in one go and remember the result.
const known=new Map();
async function phonemize(texts){
  const lang=config.espeak.voice,todo=[...new Set(texts)].filter(t=>!known.has(lang+'|'+t));
  if(!todo.length)return;
  phonemizerFiles||=Promise.all(['piper_phonemize.wasm','piper_phonemize.data'].map(f=>fetch(f).then(r=>r.arrayBuffer())));
  const[wasmBinary,data]=await phonemizerFiles;
  const out=[];let err='';
  const m=await createPiperPhonemize({wasmBinary,getPreloadedPackage:()=>data,print:d=>out.push(JSON.parse(d).phoneme_ids),printErr:d=>err+=d});
  m.callMain(['-l',lang,'--input',JSON.stringify(todo.map(text=>({text}))),'--espeak_data','/espeak-ng-data']);
  if(out.length!==todo.length)throw Error('Could not process text. '+err);
  if(known.size>600)known.clear();
  todo.forEach((t,i)=>known.set(lang+'|'+t,out[i]));
}
async function phonemes(text){
  await phonemize([text]);
  return known.get(config.espeak.voice+'|'+text);
}
function trim(p,rate){
  let a=0,b=p.length;
  while(a<b&&Math.abs(p[a])<.01)a++;
  while(b>a&&Math.abs(p[b-1])<.01)b--;
  if(a>=b)return p;
  const edge=Math.round(rate*.02);
  return p.subarray(Math.max(0,a-edge),Math.min(p.length,b+edge));
}
// Joins sentences and their pauses into one audio file.
function wav(parts,rate){
  const n=parts.reduce((s,p)=>s+p.pcm.length+Math.round(rate*p.silence),0),v=new DataView(new ArrayBuffer(44+n*2));
  const str=(o,s)=>[...s].forEach((c,i)=>v.setUint8(o+i,c.charCodeAt(0)));
  str(0,'RIFF');v.setUint32(4,36+n*2,true);str(8,'WAVEfmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
  v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,n*2,true);
  let at=0;const offsets=[];
  for(const p of parts){
    offsets.push(at/rate);
    p.pcm.forEach((s,i)=>v.setInt16(44+(at+i)*2,Math.max(-1,Math.min(1,s))*32767,true));
    at+=p.pcm.length+Math.round(rate*p.silence);
  }
  return{blob:new Blob([v],{type:'audio/wav'}),seconds:n/rate,offsets};
}
async function synthesize(text){
  let ids=await phonemes(text);const i=config.inference;
  // Skip any sound this voice was not built with (and the padding after it) instead of crashing.
  const size=config.num_symbols||256;
  ids=ids.filter((id,k)=>id<size&&!(id===0&&ids[k-1]>=size));
  const feeds={
    input:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]),
    input_lengths:new ort.Tensor('int64',BigInt64Array.from([BigInt(ids.length)]),[1]),
    scales:new ort.Tensor('float32',Float32Array.from([i.noise_scale,i.length_scale,i.noise_w]),[3])
  };
  if(config.num_speakers>1)feeds.sid=new ort.Tensor('int64',BigInt64Array.from([BigInt(speaker)]),[1]);
  return(await session.run(feeds)).output.data;
}


const cancelled=new Set();
let chain=Promise.resolve();
// Lets a "cancel" message arrive between sentences.
const breathe=()=>new Promise(r=>setTimeout(r,0));
async function build({id,voice,sentences,target}){
  if(cancelled.has(id))return null;
  await load(voice);
  const started=performance.now(),rate=config.audio.sample_rate,parts=[];
  let k=0,seconds=0;
  do{
    if(target&&k%12===0)await phonemize(sentences.slice(k,k+12).map(s=>s.text));
    const pcm=trim(await synthesize(sentences[k].text),rate),silence=sentences[k].silence;
    parts.push({pcm,silence});seconds+=pcm.length/rate+silence;k++;
    await breathe();
    if(cancelled.has(id))return null;
  }while(k<sentences.length&&seconds<target);
  return{...wav(parts,rate),took:(performance.now()-started)/1000};
}
onmessage=({data:m})=>{
  if(m.cancel)return cancelled.add(m.cancel);
  chain=chain.then(async()=>{
    try{postMessage({id:m.id,result:await build(m)})}
    catch(e){postMessage({id:m.id,error:e.message||String(e)})}
  });
};

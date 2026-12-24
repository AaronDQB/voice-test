const $=id=>document.getElementById(id);
const say=t=>$('msg').textContent=t;
const HF='https://huggingface.co/diffusionstudio/piper-voices/resolve/main/';
const player=$('player');
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./',location.href).href;
let phonemizerFiles=null,session=null,config=null,loaded='';
async function cached(url,label){
  const cache=await caches.open('voices');
  let res=await cache.match(url);
  if(!res){
    say('Downloading '+label+' (needs internet, once)…');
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
  config=JSON.parse(await(await cached(HF+voice+'.onnx.json','voice settings')).text());
  const model=await(await cached(HF+voice+'.onnx','voice model')).arrayBuffer();
  await session?.release();
  session=await ort.InferenceSession.create(model,{executionProviders:['wasm']});
  loaded=voice;
  say('');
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
  if(config.num_speakers>1)feeds.sid=new ort.Tensor('int64',BigInt64Array.from([0n]),[1]);
  return(await session.run(feeds)).output.data;
}

/* ---------- saved books ---------- */
const store={get(k){try{return JSON.parse(localStorage.getItem(k))}catch{return null}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v))}catch{}}};
const database=new Promise((ok,no)=>{const r=indexedDB.open('reader',1);r.onupgradeneeded=()=>r.result.createObjectStore('books',{keyPath:'id'});r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)});
async function tx(mode,fn){const d=await database;return new Promise((ok,no)=>{const t=d.transaction('books',mode),r=fn(t.objectStore('books'));t.oncomplete=()=>ok(r.result);t.onerror=t.onabort=()=>no(t.error)})}

/* ---------- reading state ---------- */
let book=null,ch=0,pos=0,playing=false,live=false,turn=0,epoch=0,sleepAt=0;
let lists=new Map(),clips=new Map(),chain=Promise.resolve();

// All sentences of one chapter, each tagged with its paragraph number.
function list(c){
  if(!lists.has(c))lists.set(c,book.chapters[c].paras.flatMap((p,n)=>split(p).filter(s=>/[\p{L}\p{N}]/u.test(s)).map(s=>({s,n}))));
  return lists.get(c);
}
function after(c,i){
  if(i+1<list(c).length)return[c,i+1];
  for(let d=c+1;d<book.chapters.length;d++)if(list(d).length)return[d,0];
  return null;
}
function clearClips(){epoch++;for(const c of clips.values())c.then(u=>u&&URL.revokeObjectURL(u),()=>{});clips=new Map()}

// Sentences are generated one at a time, in order. The pause is silence inside the clip,
// so it still works while the screen is locked.
function clip(c,i){
  const key=c+':'+i;
  if(!clips.has(key)){
    const mine=epoch,voice=$('voice').value,gap=+$('gap').value;
    const job=chain.catch(()=>{}).then(async()=>{
      if(mine!==epoch)return null;
      await load(voice);
      const l=list(c),x=l[i],endsPara=l[i+1]?.n!==x.n;
      const pcm=await synthesize(x.s.trim());
      const stopMark=/[.!?。！？]["'”’)]*\s*$/.test(x.s);
      const url=URL.createObjectURL(wav(pcm,config.audio.sample_rate,(endsPara?.9:stopMark?.35:.15)*gap).blob);
      if(mine!==epoch){URL.revokeObjectURL(url);return null}
      return url;
    });
    chain=job;clips.set(key,job);
    job.catch(()=>clips.delete(key));
  }
  return clips.get(key);
}
function prefetch(){
  let at=[ch,pos];const keep=new Set([ch+':'+pos]);
  for(let k=0;k<4&&(at=after(...at));k++){keep.add(at.join(':'));clip(...at).catch(()=>{})}
  for(const[key,c]of clips)if(!keep.has(key)){clips.delete(key);c.then(u=>u&&URL.revokeObjectURL(u),()=>{})}
}

/* ---------- display ---------- */
function render(){
  const frag=document.createDocumentFragment();let p=null,n=-1;
  list(ch).forEach((x,i)=>{
    if(x.n!==n){n=x.n;p=document.createElement('p');frag.append(p)}
    const s=document.createElement('span');s.textContent=x.s;s.onclick=()=>jump(ch,i);p.append(s,' ');
  });
  $('text').replaceChildren(frag);$('chap').value=ch;
}
function mark(scroll=true){
  $('text').querySelector('.cur')?.classList.remove('cur');
  const s=$('text').querySelectorAll('span')[pos];if(!s)return;
  s.classList.add('cur');if(scroll)s.scrollIntoView({block:'center',behavior:'smooth'});
  store.set('pos-'+book.id,{ch,pos});
}
const isVi=v=>v.startsWith('vi/');
function isVietnamese(b){
  const t=b.chapters.slice(0,5).flatMap(c=>c.paras).join(' ').slice(0,5000).normalize('NFC');
  const letters=t.match(/\p{L}/gu)?.length||1;
  return(t.match(/[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]/giu)?.length||0)/letters>.05;
}
// Use the voice last chosen for this book, otherwise one that matches its language.
function chooseVoice(b){
  const vi=isVietnamese(b),options=[...$('voice').options].map(o=>o.value);
  const saved=store.get('voice-'+b.id),last=store.get(vi?'voice-vi':'voice-en');
  $('voice').value=[saved,last].find(v=>options.includes(v))||options.find(v=>isVi(v)===vi);
}
function show(b){
  halt();clearClips();lists=new Map();book=b;
  const at=store.get('pos-'+b.id)||{ch:0,pos:0};
  ch=Math.min(at.ch,b.chapters.length-1);pos=Math.max(0,Math.min(at.pos,list(ch).length-1));
  $('chap').replaceChildren(...b.chapters.map((x,i)=>new Option(x.name,i)));
  chooseVoice(b);
  $('book').hidden=false;render();mark(pos>0);store.set('last',b.id);
}

/* ---------- playback ---------- */
function button(){$('play').textContent=playing?'⏸ Pause':'▶ Play'}
function halt(){playing=false;live=false;turn++;player.pause();button()}
async function start(){
  if(!book)return say('Add a book or paste some text first.');
  halt();playing=true;button();const my=turn;
  try{
    if(!list(ch).length)throw Error('This chapter has no readable text.');
    const url=await clip(ch,pos);
    if(my!==turn||!url)return;
    player.src=url;player.playbackRate=+$('rate').value;live=true;mark();say('');
    prefetch();
    await player.play();
    if('mediaSession'in navigator)navigator.mediaSession.metadata=new MediaMetadata({title:book.title,artist:book.chapters[ch].name});
  }catch(e){if(my===turn){halt();say(e.name==='NotAllowedError'?'Tap Play again to start.':'Could not play: '+e.message)}}
}
// iPhone only allows sound that starts from a tap, so play a moment of silence right away.
function tapStart(){
  live=false;player.src=URL.createObjectURL(wav(new Float32Array(0),22050,.1).blob);player.play().catch(()=>{});
  say(loaded?'':'Loading voice…');start();
}
function jump(c,i){ch=c;pos=i;mark();if(playing)start();else tapStart()}
player.onended=()=>{
  if(!live||!playing)return;
  if(sleepAt&&Date.now()>=sleepAt){sleepAt=0;$('sleep').value=0;halt();say('Sleep timer ended.');return}
  const at=after(ch,pos);
  if(!at){halt();say('Finished the book.');return}
  const changed=at[0]!==ch;[ch,pos]=at;if(changed)render();start();
};
// A phone call or unplugged headphones pauses the audio.
player.onpause=()=>{if(live&&playing&&player.paused&&!player.ended){playing=false;button()}};
function toggle(){
  if(playing){playing=false;player.pause();if(!live)turn++;button()}
  else if(live&&!player.ended){playing=true;button();player.play().catch(()=>tapStart())}
  else tapStart();
}
function step(d){
  if(!book)return;
  let c=ch,i=pos+d;
  if(d>0){const at=after(ch,pos);if(!at)return;[c,i]=at}
  else if(i<0){do c--;while(c>=0&&!list(c).length);if(c<0)return;i=list(c).length-1}
  const changed=c!==ch;ch=c;pos=i;if(changed)render();mark();
  if(playing)start();else live=false;
}

/* ---------- controls ---------- */
$('play').onclick=toggle;$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
function speed(){const r=+$('rate').value;$('rateLbl').textContent=r.toFixed(2)+'×';player.defaultPlaybackRate=player.playbackRate=r}
const settings=()=>store.set('settings',{voice:$('voice').value,gap:$('gap').value,rate:$('rate').value});
$('rate').oninput=()=>{speed();settings()};
$('voice').onchange=$('gap').onchange=()=>{
  const v=$('voice').value;store.set(isVi(v)?'voice-vi':'voice-en',v);if(book)store.set('voice-'+book.id,v);
  settings();clearClips();if(playing)start();else live=false};
$('sleep').onchange=e=>sleepAt=+e.target.value?Date.now()+e.target.value*60000:0;
$('chap').onchange=e=>{const c=+e.target.value,was=playing;halt();ch=c;pos=0;render();mark(false);if(was)tapStart()};
if('mediaSession'in navigator){
  const set=(n,f)=>{try{navigator.mediaSession.setActionHandler(n,f)}catch{}};
  set('play',()=>{if(!playing)toggle()});set('pause',()=>{if(playing)toggle()});
  set('previoustrack',()=>step(-1));set('nexttrack',()=>step(1));
}

/* ---------- library ---------- */
async function shelf(selected){
  const all=await tx('readonly',s=>s.getAll());
  $('shelfRow').hidden=!all.length;
  $('shelf').replaceChildren(...all.map(b=>new Option(b.title,b.id)));
  const b=all.find(b=>b.id===selected)||all[0];
  if(b){$('shelf').value=b.id;if(book?.id!==b.id)show(b)}else{halt();book=null;$('book').hidden=true}
}
async function add(b){
  if(!b.chapters.length)throw Error('No readable text found. Scanned pages are not supported yet.');
  b.id=String(Date.now());
  await tx('readwrite',s=>s.put(b));await shelf(b.id);
  say('Saved on your phone. Press Play, or tap any sentence.');
}
$('shelf').onchange=e=>shelf(e.target.value);
$('remove').onclick=async()=>{
  const b=$('remove');
  if(!b.dataset.sure){b.dataset.sure=1;b.textContent='Sure?';setTimeout(()=>{delete b.dataset.sure;b.textContent='Remove'},3000);return}
  delete b.dataset.sure;b.textContent='Remove';
  halt();await tx('readwrite',s=>s.delete($('shelf').value));try{localStorage.removeItem('pos-'+$('shelf').value)}catch{}
  book=null;await shelf();
};
$('open').onclick=()=>$('file').click();
$('file').onchange=async e=>{
  const f=e.target.files[0];e.target.value='';if(!f)return;
  halt();say('Opening '+f.name+'…');
  try{await add(/\.epub$/i.test(f.name)?await readEpub(f):/\.pdf$/i.test(f.name)?await readPdf(f):fromText(f.name,await f.text()))}
  catch(err){say('Could not open that file. '+err.message)}
};
$('pasteBtn').onclick=()=>$('pasteBox').hidden=!$('pasteBox').hidden;
$('usePaste').onclick=async()=>{
  const t=$('paste').value.trim();
  try{await add(fromText(t.slice(0,40)||'Pasted text',t));$('paste').value='';$('pasteBox').hidden=true}catch(err){say(err.message)}
};

(async()=>{
  const s=store.get('settings');if(s){$('voice').value=s.voice;$('gap').value=s.gap;$('rate').value=s.rate}
  if(!$('voice').value)$('voice').selectedIndex=0;
  // Free the space used by the two removed Vietnamese voices.
  caches.open('voices').then(async c=>{for(const r of await c.keys())if(/25hours_single|vivos/.test(r.url))await c.delete(r)}).catch(()=>{});
  speed();await shelf(store.get('last'));
})().catch(e=>say('Could not load your books: '+e.message));
if('serviceWorker'in navigator)navigator.serviceWorker.register('sw.js').catch(e=>say('Offline setup failed: '+e.message));
navigator.storage?.persist?.();

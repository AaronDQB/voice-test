const $=id=>document.getElementById(id);
const say=t=>$('msg').textContent=t;
const HF='https://huggingface.co/diffusionstudio/piper-voices/resolve/main/';
const player=$('player');
const silentBlob=(()=>{const v=new DataView(new ArrayBuffer(4454));const s=(o,t)=>[...t].forEach((c,i)=>v.setUint8(o+i,c.charCodeAt(0)));
  s(0,'RIFF');v.setUint32(4,4446,true);s(8,'WAVEfmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,22050,true);v.setUint32(28,44100,true);v.setUint16(32,2,true);v.setUint16(34,16,true);s(36,'data');v.setUint32(40,4410,true);
  return new Blob([v],{type:'audio/wav'})})();

/* ---------- voice engine (runs in worker.js so the page never freezes) ---------- */
const engine=new Worker('worker.js'),waiting=new Map();
let jobs=0,voiceReady=false;
engine.onmessage=({data:m})=>{
  if(m.say!==undefined)return say(m.say);
  const w=waiting.get(m.id);if(!w)return;waiting.delete(m.id);
  if(m.error)w.no(Error(m.error));else w.ok(m.result);
};
engine.onerror=()=>{waiting.forEach(w=>w.no(Error('The voice engine stopped. Close and reopen the app.')));waiting.clear()};
function make(request){
  const id=++jobs,done=new Promise((ok,no)=>waiting.set(id,{ok,no}));
  engine.postMessage({...request,id});
  return{id,done};
}

/* ---------- saved books ---------- */
const store={get(k){try{return JSON.parse(localStorage.getItem(k))}catch{return null}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v))}catch{}}};
const database=new Promise((ok,no)=>{const r=indexedDB.open('reader',1);r.onupgradeneeded=()=>r.result.createObjectStore('books',{keyPath:'id'});r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error)});
async function tx(mode,fn){const d=await database;return new Promise((ok,no)=>{const t=d.transaction('books',mode),r=fn(t.objectStore('books'));t.oncomplete=()=>ok(r.result);t.onerror=t.onabort=()=>no(t.error)})}

/* ---------- reading state ---------- */
let book=null,ch=0,pos=0,playing=false,live=false,turn=0,epoch=0,sleepAt=0;
let lists=new Map(),clips=new Map(),current=null;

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
function free(e){
  if(e.id)engine.postMessage({cancel:e.id});
  e.job.then(v=>v&&URL.revokeObjectURL(v.url),()=>{});
}
function clearClips(){epoch++;clips.forEach(free);clips=new Map();current=null}

// A clip is a run of sentences, at least "target" seconds long, from sentence i. Longer clips
// mean fewer file changes while the screen is locked. Pauses are silence inside the file.
function clip(c,i,target){
  const key=c+':'+i;
  let e=clips.get(key);
  if(e)return e;
  e={};clips.set(key,e);
  const mine=epoch,voice=$('voice').value,gap=+$('gap').value,l=list(c);
  const sentences=l.slice(i,target?i+60:i+1).map((x,j)=>{
    const endsPara=l[i+j+1]?.n!==x.n,stopMark=/[.!?。！？]["'”’)]*\s*$/.test(x.s);
    return{text:applyFixes(x.s.trim(),voice),silence:(endsPara?.4:stopMark?.18:.06)*gap};
  });
  const request=make({voice,sentences,target});
  e.id=request.id;
  e.job=request.done.then(r=>{
    if(!r||mine!==epoch||clips.get(key)!==e)return null;
    voiceReady=true;
    if(r.seconds>5)$('genSpeed').textContent=`This voice on this phone: makes audio ${(r.seconds/r.took).toFixed(1)}× faster than normal speed.`;
    return e.value={url:URL.createObjectURL(r.blob),c,start:i,end:i+r.offsets.length,offsets:r.offsets,seconds:r.seconds};
  });
  e.job.catch(()=>{if(clips.get(key)===e)clips.delete(key)});
  return e;
}
// Keep the next two clips ready while this one plays.
async function prefetch(v){
  const keep=new Set([v.c+':'+v.start]);
  let at=after(v.c,v.end-1),target=Math.min(30,Math.max(8,v.seconds*1.6));
  for(let n=0;n<2&&at;n++){
    keep.add(at.join(':'));
    const next=await clip(...at,target).job.catch(()=>null);
    if(!next||current!==v)return;
    at=after(next.c,next.end-1);target=Math.min(30,target*1.6);
  }
  for(const[key,e]of clips)if(!keep.has(key)){clips.delete(key);free(e)}
}

/* ---------- display ---------- */
function render(){
  const frag=document.createDocumentFragment();let p=null,n=-1;
  list(ch).forEach((x,i)=>{
    if(x.n!==n){n=x.n;p=document.createElement('p');frag.append(p)}
    const s=document.createElement('span');s.textContent=x.s;s.onclick=()=>jump(ch,i);p.append(s,' ');
  });
  $('text').replaceChildren(frag);$('chapName').textContent=book.chapters[ch].name;
}
function mark(scroll=true){
  $('text').querySelector('.cur')?.classList.remove('cur');
  const s=$('text').querySelectorAll('span')[pos];if(!s)return;
  s.classList.add('cur');$('progress').max=list(ch).length-1;$('progress').value=pos;$('count').textContent=`${pos+1}/${list(ch).length}`;if(scroll)s.scrollIntoView({block:'center',behavior:'smooth'});
  store.set('pos-'+book.id,{ch,pos});
}
const isVi=v=>v.includes('vi_VN');
// "word = how to say it", applied to the speech only; the page keeps the original text.
function applyFixes(text,voice){
  for(const line of (store.get(isVi(voice)?'fix-vi':'fix-en')||'').split('\n')){
    const[from,to]=line.split('=').map(p=>p?.trim().normalize('NFC'));
    if(!from||!to)continue;
    const safe=from.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
    text=text.replace(new RegExp('(?<![\\p{L}\\p{N}])'+safe+'(?![\\p{L}\\p{N}])','giu'),()=>to);
  }
  return text;
}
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
  $('title').textContent=b.title;
  chooseVoice(b);
  view(false);render();labels();mark(pos>0);store.set('last',b.id);
}

/* ---------- playback ---------- */
function button(){$('play').textContent=playing?'⏸':'▶';$('play').ariaLabel=playing?'Pause':'Play'}
function halt(){playing=false;live=false;turn++;player.pause();button()}
async function start(){
  if(!book)return say('Add a book or paste some text first.');
  halt();playing=true;button();const my=turn;
  try{
    if(!list(ch).length)throw Error('This chapter has no readable text.');
    const e=clip(ch,pos,0);
    const v=e.value||await e.job;   // a ready clip is played at once, even with the screen locked
    if(my!==turn||!v)return;
    current=v;player.src=v.url;player.playbackRate=+$('rate').value;live=true;mark();say('');
    const playingNow=player.play();
    prefetch(v);
    await playingNow;
    if('mediaSession'in navigator)navigator.mediaSession.metadata=new MediaMetadata({title:book.title,artist:book.chapters[ch].name});
  }catch(e){if(my===turn){halt();say(e.name==='NotAllowedError'?'Tap Play again to start.':'Could not play: '+e.message)}}
}
// iPhone only allows sound that starts from a tap, so play a moment of silence right away.
function tapStart(){
  live=false;player.src=URL.createObjectURL(silentBlob);player.play().catch(()=>{});
  say(voiceReady?'':'Loading voice…');start();
}
function jump(c,i){ch=c;pos=i;mark();if(playing)start();else tapStart()}
function timeUp(){
  if(!sleepAt||Date.now()<sleepAt)return false;
  sleepAt=0;$('sleep').value=0;halt();say('Sleep timer ended.');return true;
}
// Move the highlight along as the clip plays.
player.ontimeupdate=()=>{
  if(!live||!playing||!current||timeUp())return;
  let k=0;while(k+1<current.offsets.length&&current.offsets[k+1]<=player.currentTime)k++;
  if(ch===current.c&&pos!==current.start+k){pos=current.start+k;mark()}
};
player.onended=()=>{
  if(!live||!playing||!current||timeUp())return;
  const at=after(current.c,current.end-1);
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
  // Already inside the clip that is loaded: just move within it.
  if(live&&current&&c===current.c&&i>=current.start&&i<current.end)player.currentTime=current.offsets[i-current.start];
  else if(playing)start();else live=false;
}

/* ---------- controls ---------- */
if(navigator.audioSession)navigator.audioSession.type='playback';
$('play').onclick=toggle;$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
function speed(){const r=+$('rate').value;$('rateLbl').textContent=r.toFixed(2)+'×';$('speedBtn').textContent=+r.toFixed(2)+'×';player.defaultPlaybackRate=player.playbackRate=r}
const settings=()=>store.set('settings',{voice:$('voice').value,gap:$('gap').value,rate:$('rate').value});
$('rate').oninput=()=>{speed();settings()};
$('voice').onchange=$('gap').onchange=()=>{
  voiceReady=false;$('genSpeed').textContent='';
  const v=$('voice').value;store.set(isVi(v)?'voice-vi':'voice-en',v);if(book)store.set('voice-'+book.id,v);
  settings();labels();clearClips();if(playing)start();else live=false};
$('sleep').onchange=e=>sleepAt=+e.target.value?Date.now()+e.target.value*60000:0;
function labels(){
  const v=$('voice').value;
  $('voiceBtn').textContent=$('voice').selectedOptions[0]?.dataset.short||'Voice';
  $('fixes').value=store.get(isVi(v)?'fix-vi':'fix-en')||'';
}
$('fixes').onchange=e=>{store.set(isVi($('voice').value)?'fix-vi':'fix-en',e.target.value);clearClips();if(playing)start();else live=false};
for(const b of document.querySelectorAll('[data-open]'))b.onclick=()=>$(b.dataset.open).showModal();
for(const b of document.querySelectorAll('[data-close]'))b.onclick=()=>b.closest('dialog').close();
for(const d of document.querySelectorAll('dialog'))d.onclick=e=>{if(e.target===d&&e.clientY<d.getBoundingClientRect().top)d.close()};
for(const r of [0.8,1,1.2,1.5,2]){const b=document.createElement('button');b.textContent=r+'×';b.onclick=()=>{$('rate').value=r;speed();settings()};$('presets').append(b)}
function view(home){
  home=home||!book;
  $('home').hidden=!home;$('book').hidden=home;$('homeBtn').toggleAttribute('aria-current',home);
  scrollTo(0,0);
}
$('homeBtn').onclick=()=>view(true);
$('topBtn').onclick=()=>scrollTo({top:0,behavior:'smooth'});
$('progress').onchange=e=>{if(book)jump(ch,+e.target.value)};
$('chapBtn').onclick=()=>{
  if(!book)return say('Open a book first.');
  $('chapList').replaceChildren(...book.chapters.map((x,i)=>{
    const b=document.createElement('button');b.textContent=x.name;if(i===ch)b.setAttribute('aria-current','true');
    b.onclick=()=>{const was=playing;halt();ch=i;pos=0;view(false);render();mark(false);scrollTo(0,0);$('chapSheet').close();if(was)tapStart()};
    return b;
  }));
  $('chapSheet').showModal();$('chapList').querySelector('[aria-current]')?.scrollIntoView({block:'center'});
};
if('mediaSession'in navigator){
  const set=(n,f)=>{try{navigator.mediaSession.setActionHandler(n,f)}catch{}};
  set('play',()=>{if(!playing)toggle()});set('pause',()=>{if(playing)toggle()});
  set('previoustrack',()=>step(-1));set('nexttrack',()=>step(1));
}

/* ---------- library ---------- */
function open(b){
  if(book?.id===b.id){view(false);mark()}else show(b);
}
async function shelf(){
  const all=(await tx('readonly',s=>s.getAll())).reverse();
  $('shelf').replaceChildren(...all.map(b=>{
    const row=document.createElement('div'),pick=document.createElement('button'),del=document.createElement('button');
    row.className='books';pick.textContent=b.title;del.textContent='Remove';
    pick.onclick=()=>open(b);
    del.onclick=async()=>{
      if(del.textContent!=='Sure?'){del.textContent='Sure?';setTimeout(()=>del.textContent='Remove',3000);return}
      await tx('readwrite',s=>s.delete(b.id));try{localStorage.removeItem('pos-'+b.id)}catch{}
      if(book?.id===b.id){halt();clearClips();book=null;$('text').replaceChildren();$('count').textContent=''}
      await shelf();
    };
    row.append(pick,del);return row;
  }));
  return all;
}
async function add(b){
  if(!b.chapters.length)throw Error('No readable text found. Scanned pages are not supported yet.');
  b.id=String(Date.now());
  await tx('readwrite',s=>s.put(b));await shelf();show(b);
  say('Saved on your phone. Press Play, or tap any sentence.');
}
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
  if(!$('gap').value)$('gap').value='0.6';   // older pause settings no longer exist
  // Free the space used by the two removed Vietnamese voices.
  caches.open('voices').then(async c=>{for(const r of await c.keys())if(/25hours_single|vivos/.test(r.url))await c.delete(r)}).catch(()=>{});
  speed();labels();
  const all=await shelf(),last=all.find(b=>b.id===store.get('last'));
  if(last)show(last);else view(true);
})().catch(e=>say('Could not load your books: '+e.message));
if('serviceWorker'in navigator)navigator.serviceWorker.register('sw.js').catch(e=>say('Offline setup failed: '+e.message));
navigator.storage?.persist?.();

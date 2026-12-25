const NAME='app-v7';
const FILES=['./','index.html','app.js','worker.js','books.js','manifest.json','icon.png','ort.wasm.min.js','ort-wasm-simd.wasm','ort-wasm.wasm','piper_phonemize.js','piper_phonemize.wasm','piper_phonemize.data','jszip.min.js','pdf.min.js','pdf.worker.min.js'];
self.addEventListener('install',e=>e.waitUntil(caches.open(NAME).then(c=>c.addAll(FILES.map(f=>new Request(f,{cache:'reload'})))).then(()=>self.skipWaiting())));
// Remove old app files, but keep downloaded voices.
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n.startsWith('app-')&&n!==NAME).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
  if(new URL(e.request.url).origin!==location.origin)return;
  e.respondWith(caches.open(NAME).then(c=>c.match(e.request,{ignoreSearch:true})).then(r=>r||fetch(e.request)));
});

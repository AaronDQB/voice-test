const NAME='app-v1';
const FILES=['./','index.html','app.js','manifest.json','icon.png','ort.wasm.min.js','ort-wasm-simd.wasm','ort-wasm.wasm','piper_phonemize.js','piper_phonemize.wasm','piper_phonemize.data'];
self.addEventListener('install',e=>e.waitUntil(caches.open(NAME).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
  if(new URL(e.request.url).origin!==location.origin)return;
  e.respondWith(caches.match(e.request,{ignoreSearch:true}).then(r=>r||fetch(e.request)));
});

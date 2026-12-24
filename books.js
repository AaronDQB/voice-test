/* ---------- text handling ---------- */
// Split a paragraph into sentences; long ones are cut so engines do not stall mid-utterance.
function split(p){
  const parts=window.Intl&&Intl.Segmenter?[...new Intl.Segmenter(undefined,{granularity:'sentence'}).segment(p)].map(s=>s.segment):p.match(/[^.!?。！？]+[.!?。！？]*["'”’)]*\s*|.+/g)||[p];
  const out=[];let carry='';
  for(let s of parts){
    s=carry+s;carry='';
    if(/\b(Mr|Mrs|Ms|Dr|St|Prof|Sr|Jr)\.\s*$/.test(s)){carry=s;continue}
    while(s.length>220){let i=Math.max(s.lastIndexOf(', ',220),s.lastIndexOf('; ',220));if(i<60)i=s.lastIndexOf(' ',220);if(i<1)i=219;out.push(s.slice(0,i+1));s=s.slice(i+1)}
    if(s.trim())out.push(s);
  }
  if(carry.trim())out.push(carry);
  return out;
}
const paras=t=>t.normalize('NFC').replace(/\r/g,'').split(/\n\s*\n/).map(p=>p.replace(/\s+/g,' ').trim()).filter(Boolean);

async function readEpub(file){
  const zip=await JSZip.loadAsync(await file.arrayBuffer());
  const xml=async(p,type='application/xml')=>{const f=zip.file(p);if(!f)throw Error('This EPUB is missing '+p);return new DOMParser().parseFromString(await f.async('string'),type)};
  if(zip.file('META-INF/encryption.xml')){const e=await zip.file('META-INF/encryption.xml').async('string');if(/xmlenc#aes|adobe\.com\/adept/i.test(e))throw Error('This book is copy-protected (DRM), so it cannot be opened.')}
  const opfPath=(await xml('META-INF/container.xml')).querySelector('rootfile').getAttribute('full-path');
  const opf=await xml(opfPath),base=new URL(opfPath,'http://z/');
  const items={};opf.querySelectorAll('manifest > item').forEach(i=>items[i.getAttribute('id')]=i.getAttribute('href'));
  const title=opf.getElementsByTagNameNS('*','title')[0]?.textContent||file.name;
  const chapters=[];
  for(const ref of opf.querySelectorAll('spine > itemref')){
    const href=items[ref.getAttribute('idref')];if(!href)continue;
    const path=decodeURIComponent(new URL(href,base).pathname.slice(1));
    if(!zip.file(path))continue;
    const doc=await xml(path,'text/html');
    doc.querySelectorAll('script,style,nav,sup').forEach(n=>n.remove());
    const blocks='p,h1,h2,h3,h4,h5,h6,li,blockquote,pre,div';
    let ps=[...doc.body.querySelectorAll(blocks)].filter(n=>!n.querySelector(blocks)).map(n=>n.textContent.replace(/\s+/g,' ').trim()).filter(Boolean);
    if(!ps.length)ps=paras(doc.body.textContent);
    if(ps.length){const h=doc.querySelector('h1,h2,h3')?.textContent.trim();chapters.push({name:(h||'Section '+(chapters.length+1)).slice(0,70),paras:ps})}
  }
  return{title,chapters};
}

async function readPdf(file){
  const task=pdfjsLib.getDocument({data:await file.arrayBuffer(),isEvalSupported:false});
  const pdf=await task.promise,chapters=[];let group=[];
  for(let n=1;n<=pdf.numPages;n++){
    say(`Reading page ${n} of ${pdf.numPages}…`);
    const items=(await(await pdf.getPage(n)).getTextContent()).items;
    let text='',lastY=null,h=12;
    for(const it of items){
      if(!it.str)continue;
      const y=it.transform[5];
      if(lastY!==null&&Math.abs(y-lastY)>2){
        if(Math.abs(y-lastY)>(it.height||h)*1.8)text+='\n\n';
        else if(/[a-z]-$/.test(text))text=text.slice(0,-1);
        else text+=' ';
      }
      text+=it.str;lastY=y;h=it.height||h;
    }
    group.push(...paras(text).filter(p=>!/^\d+$/.test(p)));
    if(n%10===0||n===pdf.numPages){if(group.length)chapters.push({name:`Pages ${Math.floor((n-1)/10)*10+1}–${n}`,paras:group});group=[]}
  }
  return{title:file.name.replace(/\.pdf$/i,''),chapters};
}

const fromText=(title,t)=>({title,chapters:paras(t).length?[{name:'Full text',paras:paras(t.includes('\n\n')?t:t.replace(/\n/g,'\n\n'))}]:[]});

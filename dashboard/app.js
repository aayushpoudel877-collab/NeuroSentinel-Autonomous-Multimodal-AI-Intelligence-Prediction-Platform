const API=(localStorage.getItem('neurosentinel_api')||'').replace(/\/$/,'');
async function get(path){const r=await fetch(API+path);if(!r.ok)throw new Error(r.status);return r.json()}
function esc(s){return String(s).replace(/[&<>\"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}[c]))}
async function refresh(){try{const data=await Promise.all([get('/health'),get('/metrics'),get('/models')]);const h=data[0],m=data[1],r=data[2];document.querySelector('#status').textContent='● Operational';document.querySelector('#health').textContent=JSON.stringify(h,null,2);document.querySelector('#metrics').textContent=JSON.stringify(m,null,2);document.querySelector('#models').innerHTML=r.models.map(function(x){return '<article class="model"><b>'+esc(x.name)+'</b><p>'+esc(x.task)+'</p><span class="'+esc(x.status)+'">'+esc(x.status)+'</span><span class="muted"> · v'+esc(x.version)+'</span></article>'}).join('');document.querySelector('#summary').innerHTML=[['Models',r.models.length,'registered'],['Requests',m.calls||0,'tracked in process'],['Errors',m.errors||0,'inference errors']].map(function(x){return '<div class="card"><span class="muted">'+x[2]+'</span><strong>'+x[1]+'</strong><span>'+x[0]+'</span></div>'}).join('')}catch(e){document.querySelector('#status').textContent='● API unavailable';console.error(e)}}
refresh();setInterval(refresh,15000);
const key=document.querySelector('#apikey');key.value=sessionStorage.getItem('neurosentinel_key')||'';key.onchange=()=>sessionStorage.setItem('neurosentinel_key',key.value);
const nums=v=>v.split(',').map(x=>x.trim()).filter(Boolean).map(Number);
async function call(path,body){const headers=key.value?{'X-API-Key':key.value}:{};let init={method:'POST',headers};
  if(body instanceof FormData)init.body=body;else{headers['Content-Type']='application/json';init.body=JSON.stringify(body)}
  const r=await fetch(API+path,init),data=await r.json().catch(()=>({detail:r.statusText}));
  if(!r.ok){const d=data.detail;throw new Error(Array.isArray(d)?d.map(x=>x.loc.slice(-1)+': '+x.msg).join('\n'):d||('HTTP '+r.status))}return data}
function tryForm(id,run,show){const f=document.querySelector(id),out=f.querySelector('output'),btn=f.querySelector('button');
  f.onsubmit=async e=>{e.preventDefault();btn.disabled=true;out.className='';out.textContent='Running…';
    try{out.textContent=show(await run())}catch(err){out.className='err';out.textContent=err.message}finally{btn.disabled=false;refresh()}}}
const r2=x=>Math.round(x*100)/100;
tryForm('#t-text',()=>call('/v1/text/analyze',{text:document.querySelector('#text-in').value}),b=>`${b.label} (score ${b.score})\n${b.positive_terms} positive, ${b.negative_terms} negative of ${b.tokens} words`);
tryForm('#t-forecast',()=>call('/v1/forecast',{values:nums(document.querySelector('#fc-in').value),horizon:+document.querySelector('#fc-h').value}),b=>'Next values: '+b.predictions.map(r2).join(', '));
tryForm('#t-anomaly',()=>call('/v1/anomaly',{values:nums(document.querySelector('#an-in').value)}),b=>{const v=nums(document.querySelector('#an-in').value);return b.anomalies.length?'Anomalies at position(s): '+b.anomalies.map(i=>`${i+1} (value ${v[i]})`).join(', '):'No anomalies found.'});
tryForm('#t-drift',()=>call('/v1/drift',{reference:nums(document.querySelector('#dr-ref').value),current:nums(document.querySelector('#dr-cur').value)}),b=>`${b.drift_detected?'Drift detected':'No drift'} (score ${r2(b.drift_score)}, threshold ${b.threshold})`);
tryForm('#t-fusion',()=>call('/v1/fusion',{signals:document.querySelector('#fu-in').value.split('\n').filter(l=>l.trim()).map(l=>{const[s,c]=l.split(',').map(Number);return c===undefined||isNaN(c)?{score:s}:{score:s,confidence:c}})}),b=>`Fused score ${b.score} · confidence ${b.confidence} · ${b.sources} signal(s)`);
tryForm('#t-vision',()=>{const fd=new FormData();fd.append('file',document.querySelector('#vi-in').files[0]);return call('/v1/vision/classify',fd)},b=>`${b.label.replace('_',' ')} (confidence ${b.confidence})
${b.image_size.width}×${b.image_size.height} px`);

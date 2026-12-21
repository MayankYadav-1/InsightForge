let currentId = null;
let demoMode = false;
let currentProfile = null;
const $ = (id) => document.getElementById(id);
const fmt = (n) => Number(n || 0).toLocaleString();
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
async function api(path, options={}) {
  const response = await fetch(path, options);
  if (!response.ok) { let message=`Request failed (${response.status})`; try { message=(await response.json()).detail || message; } catch {} throw new Error(message); }
  if (response.status === 204) return null;
  return response.json();
}
function toast(text) { const el=$('toast'); el.textContent=text; el.classList.remove('hidden'); setTimeout(()=>el.classList.add('hidden'),2800); }
// Data explorer, Analysis and AI assistant need an open dataset. Overview is always available.
function updateNav() {
  const hasData=Boolean(currentId);
  document.querySelectorAll('.nav-item').forEach(b=>{
    const locked=b.dataset.view!=='overview' && !hasData;
    b.classList.toggle('locked',locked);
    b.setAttribute('aria-disabled',locked?'true':'false');
    b.title=locked?'Upload a CSV or open one from Your data first':'';
  });
  if(!hasData){
    document.querySelectorAll('.nav-item').forEach(x=>x.classList.toggle('active',x.dataset.view==='overview'));
    $('crumb').textContent='Overview';
  }
}
function showWorkspace() { $('empty').classList.add('hidden'); $('dashboard').classList.remove('hidden'); updateNav(); }
function showEmpty() { $('dashboard').classList.add('hidden'); $('empty').classList.remove('hidden'); currentId=null; updateNav(); }
function setBusy(button,busy,label) { button.disabled=busy; button.dataset.label ||= button.textContent; button.textContent=busy?label:button.dataset.label; }
const displayNumber = (n) => Number(n || 0).toLocaleString(undefined,{maximumFractionDigits:2});
async function refreshList() {
  const {datasets}=await api('/api/datasets');
  $('dataset-list').innerHTML=datasets.length?datasets.map(d=>`<button class="dataset-link" data-id="${esc(d.id)}" title="${esc(d.name)}">▧ &nbsp;${esc(d.name)}</button>`).join(''):'<p class="muted small">No datasets yet</p>';
  document.querySelectorAll('.dataset-link').forEach(b=>b.onclick=()=>loadDataset(b.dataset.id));
}
async function loadDataset(id) {
  currentId=id;
  const [metaList, profile, overview]=await Promise.all([api('/api/datasets'),api(`/api/datasets/${id}/profile`),api(`/api/datasets/${id}/analysis`)]);
  const meta=metaList.datasets.find(d=>d.id===id);
  currentProfile=profile; showWorkspace(); $('dataset-name').textContent=meta?.name||'Dataset overview'; $('dataset-subtitle').textContent=`${fmt(profile.rows)} rows · ${profile.columns} columns · ${demoMode?'Sample dataset':'Uploaded locally'}`;
  $('metrics').innerHTML=[['ROWS',fmt(profile.rows),'Records in this dataset'],['COLUMNS',fmt(profile.columns),'Fields available to explore'],['MISSING VALUES',fmt(profile.column_details.reduce((a,c)=>a+c.missing,0)),'Across all columns'],['DUPLICATES',fmt(profile.duplicate_rows),'Duplicate rows found']].map(([l,v,f])=>`<div class="metric"><div class="metric-label">${l}</div><div class="metric-value">${v}</div><div class="metric-foot">${f}</div></div>`).join('');
  $('profile-body').innerHTML=profile.column_details.map(c=>`<tr><td>${esc(c.name)}</td><td><span class="type-pill">${esc(c.dtype)}</span></td><td><span class="missing-bar"><i style="width:${Math.min(100,c.missing_pct)}%"></i></span>${c.missing_pct}%</td><td>${fmt(c.unique)}</td><td>${c.kind==='numeric'?`${esc(c.min)} – ${esc(c.max)}`:esc(c.samples.join(', ')||'—')}</td></tr>`).join('');
  const cols=profile.column_details.map(c=>c.name); ['chart-x','chart-y'].forEach(id=>$(id).innerHTML=cols.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join(''));
  const numeric=profile.column_details.filter(c=>c.kind==='numeric').map(c=>c.name);
  const byName=profile.column_details.filter(c=>/date|time|day|timestamp/i.test(c.name)).map(c=>c.name);
  const dates=byName.length?byName:profile.column_details.filter(c=>c.kind!=='numeric'&&c.samples.some(v=>!Number.isNaN(Date.parse(v)))).map(c=>c.name);
  const categorical=profile.column_details.filter(c=>c.kind!=='numeric'&&!dates.includes(c.name)).map(c=>c.name);
  $('decision-date').innerHTML=dates.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join('');
  $('decision-metric').innerHTML=numeric.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join('');
  $('decision-segment').innerHTML='<option value="">No breakdown</option>'+categorical.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join('');
  const revenue=numeric.find(c=>/revenue|sales|amount|profit|total/i.test(c)); if(revenue)$('decision-metric').value=revenue;
  const segment=categorical.find(c=>/region|product|category|segment|channel/i.test(c)); if(segment)$('decision-segment').value=segment;
  if(demoMode)$('decision-period').value='month';
  $('decision-btn').disabled=!dates.length||!numeric.length;
  const correlations=overview.correlations;
  $('correlation-list').innerHTML=correlations.length?correlations.slice(0,8).map(c=>`<div class="corr-item"><span>${esc(c.left)} ↔ ${esc(c.right)}</span><span class="corr-track"><i style="width:${Math.abs(c.value)*100}%"></i></span><span class="corr-value">${c.value>0?'+':''}${c.value.toFixed(2)}</span></div>`).join(''):'<div class="no-results">Add at least two numeric columns with overlapping values to see correlations.</div>';
  await Promise.all([refreshList(), loadNotes()]);
}
async function upload(file) {
  if(!file)return;
  $('upload-error').classList.add('hidden');
  const form=new FormData(); form.append('file',file);
  const label=$('dropzone').querySelector('b'); label.textContent='Uploading and profiling…';
  try { const data=await api('/api/datasets',{method:'POST',body:form}); await loadDataset(data.dataset.id); toast('Dataset is ready to explore.'); }
  catch(e){$('upload-error').textContent=e.message;$('upload-error').classList.remove('hidden');}
  finally {label.innerHTML='Drop your CSV here or <u>browse files</u>'; $('file-input').value='';}
}
$('file-input').onchange=e=>upload(e.target.files[0]);
$('demo-btn').onclick=async()=>{try{if(demoMode){const {datasets}=await api('/api/datasets');if(datasets.length)await loadDataset(datasets[0].id);return;}const response=await fetch('/static/sample_revenue.csv');if(!response.ok)throw new Error('Could not load the sample dataset');const file=new File([await response.blob()],'sample_revenue_risk.csv',{type:'text/csv'});await upload(file);}catch(e){$('upload-error').textContent=e.message;$('upload-error').classList.remove('hidden')}};
$('upload-top').onclick=()=>$('file-input').click();
$('upload-again').onclick=()=>{$('file-input').click();};
const dz=$('dropzone'); dz.ondragover=e=>{e.preventDefault();dz.classList.add('dragover')}; dz.ondragleave=()=>dz.classList.remove('dragover'); dz.ondrop=e=>{e.preventDefault();dz.classList.remove('dragover');upload(e.dataTransfer.files[0])};
$('clean-btn').onclick=async()=>{const b=$('clean-btn');setBusy(b,true,'Cleaning…');try{const out=await api(`/api/datasets/${currentId}/clean`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({drop_duplicates:true,impute:$('impute').value})});$('clean-result').textContent=`Removed ${out.report.duplicates_removed} duplicate rows; filled ${Object.values(out.report.missing_filled).reduce((a,x)=>a+x.count,0)} missing values.`;$('clean-result').classList.remove('hidden');await loadDataset(currentId);toast('Cleaned working copy saved.');}catch(e){toast(e.message)}finally{setBusy(b,false)}};
$('chart-btn').onclick=async()=>{const b=$('chart-btn');setBusy(b,true,'Building…');try{const fig=await api(`/api/datasets/${currentId}/chart`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({kind:$('chart-kind').value,x:$('chart-x').value,y:$('chart-y').value})});$('chart-area').innerHTML='';Plotly.newPlot($('chart-area'),fig.data,fig.layout,{responsive:true,displayModeBar:false});}catch(e){toast(e.message)}finally{setBusy(b,false)}};
$('decision-btn').onclick=async()=>{const b=$('decision-btn'),area=$('decision-result');setBusy(b,true,'Comparing periods…');area.innerHTML='<div class="decision-empty">Comparing the latest periods and tracing segment movement…</div>';try{const result=await api(`/api/datasets/${currentId}/analysis/decision-brief`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({date_column:$('decision-date').value,metric_column:$('decision-metric').value,segment_column:$('decision-segment').value||null,aggregation:$('decision-aggregation').value,period:$('decision-period').value})});const sign=result.change>0?'+':'';const pct=result.percent_change===null?'new activity':`${result.percent_change>0?'+':''}${result.percent_change}%`;const headline=result.status==='decline'?`${esc(result.metric)} is down ${Math.abs(result.percent_change||0)}%`:result.status==='growth'?`${esc(result.metric)} is up ${result.percent_change}%`:result.status==='new_activity'?`${esc(result.metric)} increased from zero`:`${esc(result.metric)} is relatively stable`;const tone=result.status==='decline'?'risk':result.status==='growth'?'growth':'stable';const drivers=result.segment_drivers.length?`<div class="driver-table"><div class="driver-head"><span>${esc(result.segment_column||'Segment')}</span><span>Previous</span><span>Latest</span><span>Change</span><span>Net share</span></div>${result.segment_drivers.map(d=>`<div class="driver-row"><b>${esc(d.segment)}</b><span>${displayNumber(d.previous)}</span><span>${displayNumber(d.current)}</span><span class="${d.change<0?'negative':'positive'}">${d.change>0?'+':''}${displayNumber(d.change)}</span><span>${d.contribution_pct===null?'—':`${d.contribution_pct>0?'+':''}${d.contribution_pct}%`}</span></div>`).join('')}</div>`:'<div class="decision-empty">No segment breakdown selected.</div>';area.innerHTML=`<div class="brief-top"><div><span class="status-pill ${tone}">${result.status.replace('_',' ')}</span><h3>${headline}</h3><p>${esc(result.previous.label)} → ${esc(result.current.label)} · ${esc(result.aggregation)} per ${esc(result.period)}</p></div><div class="brief-kpi"><small>PERIOD CHANGE</small><strong class="${result.change<0?'negative':'positive'}">${sign}${displayNumber(result.change)}</strong><span>${pct}</span></div></div><div class="driver-title">Where the movement came from</div>${drivers}<div class="next-check"><b>Recommended next check</b><p>${esc(result.recommendation)}</p></div><div class="coverage-note">${displayNumber(result.coverage.valid_rows)} valid rows · ${displayNumber(result.coverage.excluded_rows)} excluded · Segment shares describe movement, not cause.</div>`;}catch(e){area.innerHTML=`<div class="decision-error">${esc(e.message)}</div>`;}finally{setBusy(b,false)}};
$('anomaly-btn').onclick=async()=>{const b=$('anomaly-btn'),out=$('anomaly-result');setBusy(b,true,'Scanning…');try{const columns=currentProfile.column_details.filter(c=>c.kind==='numeric').map(c=>c.name);const data=await api(`/api/datasets/${currentId}/analysis/anomalies`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({columns})});out.textContent=`Isolation Forest flagged ${data.anomaly_count} unusual rows across ${fmt(data.sampled_rows)} analyzed records${data.sampled_rows<currentProfile.rows?' (sampled for speed)':''}. First row numbers: ${data.anomalies.slice(0,12).map(x=>x.row).join(', ')||'none found'}.`;out.classList.remove('hidden');}catch(e){toast(e.message)}finally{setBusy(b,false)}};
function renderAnswer(out) {
  // [S1] in the answer and its source below share the same lime tag.
  const refs=new Set((out.sources||[]).map(x=>x.ref));
  const text=esc(out.answer).replace(/\[(S\d+)\]/g,(m,ref)=>refs.has(ref)?`<mark class="cite">${ref}</mark>`:m);
  const kinds={note:'your note',column:'column description',dataset:'dataset overview'};
  const sources=(out.sources||[]).length?`<div class="sources">${out.sources.map(x=>`<details><summary><mark class="cite">${esc(x.ref)}</mark> ${esc(x.title)}<span class="kind">${kinds[x.source_type]||esc(x.source_type)}</span></summary><p>${esc(x.excerpt)}</p></details>`).join('')}</div>`:'';
  $('answer').innerHTML=`${text}${sources}<small>Answered by: ${esc(out.source)}</small>`;
}
async function ask(question) { if(!question.trim())return; $('answer').textContent='Analyzing your question…';$('answer').classList.remove('hidden');const b=$('ask-btn');setBusy(b,true,'Thinking…');try{renderAnswer(await api(`/api/datasets/${currentId}/ask`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question})}));}catch(e){$('answer').textContent=e.message;}finally{setBusy(b,false)} }
$('ask-btn').onclick=()=>ask($('question').value); $('question').onkeydown=e=>{if(e.key==='Enter')ask($('question').value)}; document.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>{$('question').value=b.textContent;ask(b.textContent)});
$('download-btn').onclick=()=>{window.location=`/api/datasets/${currentId}/download`};
document.querySelectorAll('.nav-item').forEach(b=>b.onclick=()=>{if(b.classList.contains('locked')){toast('Upload a CSV or open one from Your data first.');return;}document.querySelectorAll('.nav-item').forEach(x=>x.classList.remove('active'));b.classList.add('active');$('crumb').textContent=b.textContent.trim();if(currentId){const target={overview:'dataset-name',data:'profile-body',analysis:'correlation-list',assistant:'question'}[b.dataset.view];$(target)?.scrollIntoView({behavior:'smooth',block:'center'});}});
document.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>{$('question').value=b.textContent;ask(b.textContent)});
updateNav();
fetch('/api/health').then(r=>r.json()).then(h=>{if(!h.demo)return;demoMode=true;document.body.classList.add('demo');$('demo-banner').classList.remove('hidden');$('workspace-label').textContent='Public demo';const dot=document.querySelector('.ai-dot');if(dot&&!h.ai_enabled)dot.classList.add('hidden');$('clean-btn').closest('article').classList.add('hidden');return api('/api/datasets');}).then(r=>{if(r&&r.datasets.length)return loadDataset(r.datasets[0].id);}).catch(()=>{});
refreshList().catch(()=>{});

const noteDate=(iso)=>new Date(iso).toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'});
async function loadNotes() {
  const {notes}=await api(`/api/datasets/${currentId}/notes`);
  $('notes-count').textContent=notes.length?`${notes.length} note${notes.length===1?'':'s'} on this dataset`:'No notes yet. Your first note shows up here, and the assistant can use it straight away.';
  $('note-list').innerHTML=notes.map(n=>`<li><div class="note-top"><div><b>${esc(n.title)}</b><time datetime="${esc(n.created_at)}">${noteDate(n.created_at)}</time></div><button class="text-btn" data-note="${esc(n.id)}">Delete</button></div><p>${esc(n.text)}</p></li>`).join('');
  document.querySelectorAll('[data-note]').forEach(b=>b.onclick=async()=>{
    // First click arms the button, second deletes: no browser confirm() dialog.
    if(b.dataset.armed!=='1'){b.dataset.armed='1';b.textContent='Delete for good?';setTimeout(()=>{if(b.isConnected){b.dataset.armed='';b.textContent='Delete'}},4000);return;}
    try{await api(`/api/datasets/${currentId}/notes/${b.dataset.note}`,{method:'DELETE'});await loadNotes();toast('Note deleted.');}catch(e){toast(e.message)}
  });
}
$('note-form').onsubmit=async(e)=>{
  e.preventDefault();
  const b=e.submitter, err=$('note-error'); err.classList.add('hidden'); setBusy(b,true,'Saving…');
  try{await api(`/api/datasets/${currentId}/notes`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:$('note-title').value,text:$('note-text').value})});$('note-form').reset();await loadNotes();toast('Note saved.');}
  catch(e2){err.textContent=e2.message;err.classList.remove('hidden');}
  finally{setBusy(b,false)}
};
let searchTimer=null;
const searchBox=$('search-q'), searchResults=$('search-results');
const closeSearch=()=>searchResults.classList.add('hidden');
searchBox.oninput=()=>{
  clearTimeout(searchTimer);
  const q=searchBox.value.trim();
  if(q.length<2){closeSearch();return;}
  searchTimer=setTimeout(async()=>{
    try{
      const {results}=await api(`/api/search?q=${encodeURIComponent(q)}`);
      if(searchBox.value.trim()!==q)return;
      const kinds={note:'Note',column:'Column',dataset:'Overview'};
      searchResults.innerHTML=results.length?results.map(r=>`<button class="search-hit" data-id="${esc(r.dataset_id)}" data-kind="${esc(r.source_type)}"><b>${esc(r.title)}</b><small>${kinds[r.source_type]||esc(r.source_type)} in ${esc(r.dataset_name)}</small><p>${esc(r.content)}</p></button>`).join(''):'<div class="search-empty">Nothing matches yet. Try a column name, or a word from one of your notes.</div>';
      searchResults.classList.remove('hidden');
      searchResults.querySelectorAll('.search-hit').forEach(h=>h.onclick=async()=>{closeSearch();await loadDataset(h.dataset.id);$(h.dataset.kind==='note'?'notes-card':'profile-body').scrollIntoView({behavior:'smooth',block:'start'});});
    }catch(e){searchResults.innerHTML=`<div class="search-empty">${esc(e.message)}</div>`;searchResults.classList.remove('hidden');}
  },250);
};
searchBox.onkeydown=e=>{if(e.key==='Escape'){closeSearch();searchBox.blur();}};
document.addEventListener('click',e=>{if(!e.target.closest('.search'))closeSearch();});

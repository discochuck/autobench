"""Offline view. All imported values are rendered as text, never executable markup."""
import json


def render(index):
    return PAGE.replace('__INDEX__', json.dumps(index, allow_nan=False).replace('<', r'\u003c'))


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Release tracker · Autobench</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f8;color:#192439;font:14px system-ui,sans-serif}
header{background:#17233a;color:white}header div,main{width:min(1340px,94%);margin:auto}
header div,.line,nav,.legend{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header div{height:62px}header b{font-size:18px;letter-spacing:-.7px}header b:before{content:'▥';color:#60dfc2;margin-right:10px}
header span{color:#b7c6dc}header strong,.end{margin-left:auto}main{padding:25px 0 55px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3vw,36px);letter-spacing:-1.4px}h2{font-size:18px;letter-spacing:-.4px}
p{line-height:1.55;overflow-wrap:anywhere}small,.sub{color:#596983;font-size:12px}small{display:block;margin-top:4px}
section,article,aside{background:white;border:1px solid #dde2eb;border-radius:13px;padding:19px;min-width:0}
section,nav,.split,details{margin-top:16px}.split{display:grid;grid-template-columns:1.18fr 1fr;gap:16px;align-items:start}
nav{gap:8px}select,input,button{font:inherit;color:inherit;background:white;border:1px solid #cdd5e2;border-radius:8px;padding:9px;max-width:100%}
input{flex:1;min-width:155px}button,summary,select{cursor:pointer}button:hover,button.on{background:#edf4ff;border-color:#82a2df}
.list{max-height:670px;overflow:auto;margin:13px -10px -9px;padding:0 10px 9px}
.row{display:grid;width:100%;align-items:center;grid-template-columns:64px minmax(0,1fr) auto;text-align:left;gap:12px;border:1px solid transparent;border-bottom-color:#e8ebf2;padding:13px 8px}
.row b,.row small{overflow:hidden;white-space:nowrap;text-overflow:ellipsis;display:block}.row time{font-size:12px;color:#566680}
label,.tag{font-size:12px;font-weight:600}.tag{border-radius:6px;padding:5px 8px;display:inline-block;background:#edf1f6;color:#485974}
.good{background:#dff6ed;color:#096854}.bad{background:#ffe7e5;color:#a13432}.warn{background:#fff1d7;color:#865706}
.legend{gap:13px;font-size:12px;color:#556580}.legend i{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:5px}
#plot{display:flex;align-items:end;height:108px;gap:4px;margin:10px 0 6px;border-bottom:1px solid #cbd3df}
#plot button{flex:1;max-width:66px;padding:0;border:0;background:transparent;display:flex;flex-direction:column;justify-content:end;height:100%;font-size:11px;color:#536680;gap:1px}
#plot button:hover,#plot .on{background:#e6eefb}#plot i{display:block;width:100%;border-radius:2px}#plot span{margin:0 auto 2px}
aside p,aside h2,aside h3,aside .sub{margin-top:9px}aside h2,code{overflow-wrap:anywhere}h3{font-size:14px}
.call{background:#f2f5fb;padding:14px;border-radius:9px;margin-top:15px}.links{display:flex;gap:7px;flex-wrap:wrap;margin-top:12px}
a{color:#225cba;text-decoration:none;font-size:12px;overflow-wrap:anywhere}a:hover{text-decoration:underline}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px;margin-top:8px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:9px 6px;border-bottom:1px solid #e4e8ef}th{color:#58677f;background:#f6f8fb}td:first-child,th:first-child{text-align:left}
details{overflow-wrap:anywhere}summary{font-weight:600;font-size:13px}.muted{color:#62718a}#issues{color:#923935}
@media(max-width:925px){.split{grid-template-columns:1fr}.list{max-height:340px}.legend{gap:8px}#plot{gap:2px}#plot span{font-size:9px}}
@media(max-width:550px){header span{display:none}section,article,aside{padding:13px}.row{grid-template-columns:46px minmax(0,1fr) auto;gap:5px}.tag{font-size:11px}#plot span{display:none}}
</style>
<header><div><b>autobench</b><span> / &nbsp; Personal inference</span><strong id="profile"></strong></div></header>
<main><div class="line"><h1>Release tracker</h1><span class="end sub" id="total"></span></div>
<p id="anchor" class="muted"></p><details id="issues" hidden><summary></summary></details>
<nav><input type="search" id="search" placeholder="Search engine, tag or commit" aria-label="Search releases">
<select id="engine" aria-label="Engine"><option value="">All sources</option></select>
<select id="status" aria-label="Recorded verdict"><option value="">All verdicts</option></select>
<select id="decision" aria-label="Recommendation"><option value="">All decisions</option></select>
<button id="reset">Reset filters</button></nav>
<details id="catalog"><summary id="catalog-title"></summary>
<section><div class="line"><h2>Observed releases</h2><label class="end"><input style="min-width:0" type="checkbox" id="untested"> No attempts only</label></div>
<small>Local polling history · Select a measured release to open its latest attempt. Search and source filters apply.</small>
<div class="list" id="releases" style="max-height:310px"></div></section></details>
<section><div class="line"><h2>Run history</h2><div class="legend end" id="legend"></div></div>
<div id="plot" aria-label="Attempts by date, UTC"></div><div class="line sub"><span id="start"></span><span id="hint" class="end"></span><span class="end" id="finish"></span></div></section>
<div class="split"><article><div class="line"><h2>Release attempts</h2><span class="end sub" id="count"></span></div><div class="list" id="list"></div></article>
<aside id="detail" aria-live="polite"></aside></div></main>
<script type="application/json" id="data">__INDEX__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent), all=data.attempts, pin=data.pin;
const byId=new Map(all.map(a=>[a.id,a])),catalog=data.releases;
$('untested').onchange=refresh;
$('catalog').ontoggle=refresh;
function el(tag,text,parent,cls){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;parent.append(e);return e}
const short=x=>String(x||'—').slice(0,12), source=a=>a.source.replace(/^github.com\//,''),
 fmt=x=>typeof x==='number'?x.toLocaleString('en-US',{maximumFractionDigits:5}):x??'—',
 pct=x=>typeof x==='number'?((x-1)*100).toFixed(1)+'%':'—',
 groups=['Improved','Other','Regressed','Failed'], colors=['#169e86','#7094ce','#df9941','#cc646a'],
 group=a=>['improved','faster'].includes(a.status)?0:['regressed','slower'].includes(a.status)?2:['failed','blocked','invalid'].includes(a.status)?3:1;
let day='',selected='', filtered=[];
$('profile').textContent=data.profile+'  /  Offline';
$('total').textContent=all.length+' attempts  ·  '+new Set(all.map(a=>a.source)).size+' tested sources';
$('anchor').textContent=data.pending?'Recovery pending. Check Autobench and Labflow before another run.':pin?
 'Installed '+short(pin.installed)+' · '+pin.gpu+' · '+pin.backend+' · Decode at '+fmt(pin.primary)+' tokens':
 'History only. Pin the installed baseline with --pin recipe.json to enable upgrade decisions.';
if(data.drift)$('anchor').textContent+=' · Decode drift '+data.drift.direction+' (CUSUM across '+data.last_valid.length+' releases)';
if(data.noise!=null)$('anchor').textContent+=' · A/A drift '+(data.noise?'warning':'stable');
if(data.errors.length){$('issues').hidden=false;$('issues').firstChild.textContent=data.errors.length+' import issues';data.errors.forEach(x=>el('p',x,$('issues')))}
for(const [id,key] of [['engine','source'],['status','status'],['decision','decision']]){
 for(const x of [...new Set((id==='engine'?all.concat(catalog):all).map(a=>a[key]))].sort())el('option',x,$(id)).value=x;
 $(id).onchange=()=>{day='';refresh()}
}
$('search').oninput=()=>{day='';refresh()};
$('reset').onclick=()=>{for(const id of ['engine','status','decision','search'])$(id).value='';$('untested').checked=false;day='';refresh()};
function refresh(){
 const q=$('search').value.toLowerCase();
 const releases=catalog.filter(r=>(!$('engine').value||$('engine').value===r.source)&&
 [r.source,r.label,r.revision].join(' ').toLowerCase().includes(q));
 $('catalog-title').textContent=releases.length+' observed releases · '+releases.filter(r=>!r.attempt).length+' without attempts';
 $('releases').replaceChildren();
 if($('catalog').open)for(const r of releases){
 if($('untested').checked&&r.attempt)continue;
 const a=byId.get(r.attempt),b=el(a?'button':'div',null,$('releases'),'row');
 el('time',r.published.slice(0,10)||'Undated',b,'sub');
 const c=el('div',null,b);el('b',source(r)+' · '+r.label,c);el('small',short(r.revision)+(r.files?' · files '+short(r.files):''),c);
 el('span',a?a.status:'No attempt',b,'tag');
 if(a)b.onclick=()=>{selected=a.id;day='';$('catalog').open=false;$('engine').value=r.source;
 $('decision').value=$('status').value='';$('search').value=short(r.revision);refresh();$('detail').scrollIntoView({block:'nearest'})}
 }
 const rows=all.filter(a=>(!$('engine').value||$('engine').value===a.source)&&(!$('status').value||$('status').value===a.status)&&
 (!$('decision').value||$('decision').value===a.decision)&&[a.source,a.label,a.revision,a.baseline].join(' ').toLowerCase().includes(q));
 const buckets=new Map(), totals=[0,0,0,0];
 for(const a of rows){let d=a.date.slice(0,10);if(!buckets.has(d))buckets.set(d,[0,0,0,0]);buckets.get(d)[group(a)]++;totals[group(a)]++}
 $('legend').replaceChildren();groups.forEach((g,i)=>{let e=el('span',g+' '+totals[i],$('legend')),dot=document.createElement('i');dot.style.background=colors[i];e.prepend(dot)});
 const days=[...buckets.keys()].sort(),sum=v=>v.reduce((a,b)=>a+b,0),max=Math.max(1,...[...buckets.values()].map(sum));
 $('plot').replaceChildren();for(const d of days){const b=el('button',null,$('plot'),day===d?'on':''),v=buckets.get(d);
 b.title=d+' UTC · '+groups.map((g,i)=>g+' '+v[i]).join(' · ');b.setAttribute('aria-label',b.title);
 if(days.length<40)el('span',sum(v),b);v.forEach((n,i)=>{if(n){let bar=el('i',null,b);bar.style.height=80*n/max+'%';bar.style.background=colors[i]}});
 b.onclick=()=>{day=day===d?'':d;refresh()}}
 $('start').textContent=days[0]||'';$('finish').textContent=days.at(-1)||'';$('hint').textContent=day?day+' · Select again to clear':'Active days · Select a bar to filter';
 filtered=rows.filter(a=>!day||a.date.startsWith(day));$('count').textContent=filtered.length+' shown';
 $('list').replaceChildren();if(!filtered.length){el('p',all.length?'No matching attempts.':'Import a run directory with --import PATH.',$('list'));$('detail').textContent='No attempt selected.';return}
 for(const a of filtered){const b=el('button',null,$('list'),'row');b.dataset.id=a.id;
 const t=el('time',a.date.slice(5,10),b);el('small',a.date.slice(11,16),t);
 let col=el('div',null,b);el('b',source(a),col);el('small',a.label+' · '+short(a.revision),col);
 el('span',a.status,b,'tag '+['good','','warn','bad'][group(a)]);b.onclick=()=>show(a)}
 show(filtered.find(a=>a.id===selected)||filtered[0])
}
function table(root,heads,rows){let t=el('table',null,el('div',null,root,'scroll')),h=el('tr',null,t);
 heads.forEach(x=>el('th',x,h));for(const cells of rows){let tr=el('tr',null,t);cells.forEach(x=>el('td',fmt(x),tr))}}
function show(a){
 selected=a.id;for(const b of $('list').children)b.classList.toggle('on',b.dataset.id===a.id);
 const p=$('detail');p.replaceChildren();el('span',a.decision,p,'tag '+({'Hold':'warn','Blocked':'bad','Upgrade candidate':'good'}[a.decision]||''));
 el('h2',source(a)+' · '+a.label,p);el('p',short(a.baseline)+' → '+short(a.revision)+' · '+a.date.slice(0,16).replace('T',' ')+' UTC',p,'sub');
 let box=el('div',null,p,'call');el('b',a.note,box);if(a.reason&&(!a.issue||a.status==='failed'))el('p',String(a.reason).slice(0,600),box);
 const prev=all.find(x=>x.revision===a.revision&&x.source===a.source&&x.date<a.date&&data.last_valid.includes(x.id));
 if(prev)el('button','Previous valid result · '+prev.decision,box).onclick=()=>show(prev);
 const id=a.identity,pre=a.preflight;
 el('p',[id.gpu,id.driver,id.backend,a.window&&fmt(a.window)+' allocated tokens',(a.quality_check||'Quality')+' '+a.quality].filter(Boolean).join(' · '),p,'sub');
 if(pre.decision)el('p','VRAM '+pre.decision+' · Free '+fmt(pre.vram_free)+' MiB · Reserve '+fmt(pre.reserve_mib)+' MiB',p);
 if(a.queue||a.wait!=null)el('p','Latest job state '+(a.queue||'—')+' · Wait '+fmt(a.wait)+' s · Restore health '+fmt(a.restore.health_ok),p,'sub');
 a.warnings.forEach(x=>el('p',x,p,'warn'));
 const links=el('div',null,p,'links');for(const [name,url] of Object.entries(a.links)){const l=el('a',name,links);l.href=url;l.target='_blank';l.rel='noopener'}
 if(a.rows.length){el('p','Median · IQR · launches / samples. Change and 95% CI are relative to baseline.',p,'sub');
 for(const metric of new Set(['decode','prefill','ttft',...a.rows.map(r=>r.metric)])){
 const rows=a.rows.filter(r=>r.metric===metric),lengths=new Set(rows.map(r=>r.length));
 if(['decode','prefill','ttft'].includes(metric))for(const n of id.lengths||[])lengths.add(n);
 el('h3',metric+(['decode','prefill'].includes(metric)?' · tok/s':metric==='ttft'?' · s':''),p);
 const arm=v=>v?fmt(v.median)+' · IQR '+fmt(v.iqr)+' · '+v.n_launches+'/'+v.n_samples:'—';
 table(p,['Input','Baseline','Candidate','Δ [CI]','MDE'],[...lengths].sort((a,b)=>a-b).map(n=>{
 const r=rows.find(r=>r.length===n)||{};return [n??'Panel',arm(r.baseline),arm(r.candidate),pct(r.ratio)+' ['+pct(r.ci_low)+', '+pct(r.ci_high)+']',r.mde==null?'—':(r.mde*100).toFixed(1)+'%']}))}}
 else if(Object.keys(a.metrics).length){el('h3','Historical measurements',p);el('small','Reported values only. Launch counts and confidence are unverified.',p);
 table(p,['Metric','Baseline','Matched','Tuned'],Object.entries(a.metrics).map(([k,v])=>[k,v.baseline,v.matched,v.tuned]))}
 let more=el('details',null,p);el('summary','Provenance',more);
 for(const [k,v] of Object.entries({Baseline:a.baseline,Candidate:a.revision,Model:id.model,Environment:a.signature,Attempt:a.id}))el('p',k+' · '+(v||'Unknown'),more,'sub')
}
refresh()
</script></html>"""

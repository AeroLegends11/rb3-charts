"""Source-timed review of backend events; no gameplay or pitch claims."""
import html
import json
from pathlib import Path
from urllib.parse import quote


def create_fretformer_preview(folder, audio, parsed, duration, title, artist, warnings, baseline=None, parts=None, links=None, checks=None):
    payload = {"events": parsed["events"], "baseline": baseline, "duration": duration,
               "counts": parsed["counts"], "issues": parsed["compatibility_issues"], "parts": parts or {}, "links": links or {}, "checks": checks}
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    text = _PAGE.replace("__DATA__", data).replace("__TITLE__", html.escape(title))
    text = text.replace("__ARTIST__", html.escape(artist)).replace("__AUDIO__", quote(Path(audio).name))
    text = text.replace("__WARNINGS__", "".join(f"<li>{html.escape(w)}</li>" for w in warnings))
    path = Path(folder)/"review.html"
    path.write_text(text, encoding="utf-8")
    return path


_PAGE = r'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ — Fretformer Expert review</title>
<style>
:root{color-scheme:dark;font:14px "Segoe UI",system-ui,sans-serif;background:#090d16;color:#edf2ff}
*{box-sizing:border-box}body{max-width:1560px;margin:auto;padding:24px 28px;background:radial-gradient(ellipse at 50% 0,#18223580,transparent 65%)}
h1{font-size:clamp(24px,3vw,36px);letter-spacing:-1px;margin:6px 0}p{color:#a9b8d0;line-height:1.5}h2{font-size:18px;margin:0;font-weight:600;letter-spacing:-.3px}
.badge{color:#79dfca;font-size:11px;font-weight:700;letter-spacing:2px}.song-head{display:flex;justify-content:space-between;align-items:center;gap:18px;margin-bottom:18px}.artist{margin:0;font-size:15px}.session-label{border:1px solid #314052;border-radius:30px;padding:8px 14px;color:#a9bbd4;font-size:12px;white-space:nowrap}
a{color:#94daca;text-decoration:none}a:hover{text-decoration:underline}nav{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0;font-size:12px}audio{width:100%;margin:8px 0}
button,select,input{font:inherit}button,select{min-height:36px;padding:7px 12px;background:#192332;color:inherit;border:1px solid #35445a;border-radius:8px;cursor:pointer}button:hover,select:hover{border-color:#80d9c7}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #80d9c7;outline-offset:3px}
#play{background:#7be1c5;color:#0b2924;border-color:#7be1c5;min-width:88px;font-weight:700}input[type=range]{accent-color:#7be1c5;min-width:70px;cursor:pointer}.transport{background:#131c2a;border:1px solid #29384a;border-radius:14px;padding:12px 16px;margin-bottom:18px;box-shadow:0 8px 30px #0003}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.controls label{display:flex;gap:7px;align-items:center;color:#adbbd0;font-size:12px}.seek-row{display:flex;gap:18px;align-items:center;margin-top:10px}#seek{flex:1;width:100%}#clock{font-variant-numeric:tabular-nums;font-size:12px;min-width:125px;text-align:right;color:#d1dcee}.spacer{flex:1}
.highways{display:flex;gap:18px;align-items:stretch}.track{display:flex;flex-direction:column;flex:1;min-width:0;border:1px solid #2a394e;border-radius:16px;overflow:hidden;background:#101723;box-shadow:0 16px 50px #0004}.track[hidden]{display:none}
.track-head{height:108px;padding:16px 18px 12px;border-bottom:1px solid #26364a;background:linear-gradient(120deg,#1a2738,#121b2a)}.track-controls{height:38px;display:flex;gap:8px;align-items:center;margin:8px 0 0;font-size:12px;color:#9bb0cb}.track-controls select{min-height:30px;padding:4px 8px;font-size:12px}.track-controls label{display:flex;gap:6px;align-items:center}.track-kicker{color:#7894b4;text-transform:uppercase;font-size:10px;letter-spacing:1.5px;display:block;margin-bottom:5px}
canvas{display:block;width:100%;height:clamp(360px,57vh,650px);background:#0a101b}.track-foot{padding:10px 16px;margin:0;min-height:36px;border-top:1px solid #253349;font-size:11px;color:#8fa6c2}.legend{display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;color:#8296b0;font-size:12px;margin:14px 0}#counts{margin:0;font-size:12px}#error:empty{display:none}#error{color:#ffb4a9}
details{border-top:1px solid #263245;padding:12px 0;color:#98abc4}summary{cursor:pointer;color:#aebed3;font-size:12px}li{line-height:1.5;margin:6px 0}.audio-more{border:0;padding:0;margin:8px 0 0}.audio-more summary{font-size:11px;color:#8095b1}
@media(max-width:700px){body{padding:16px 10px}.highways{flex-direction:column}.song-head{align-items:flex-start}.session-label{display:none}.transport{padding:10px}.controls{gap:7px}.spacer{display:none}canvas{height:420px}.track-head{height:108px}}
</style><body>
<header class="song-head"><div><span class="badge">RB3 CHARTS / LISTENING ROOM</span>
<h1>__TITLE__</h1><p class="artist">__ARTIST__</p></div><span class="session-label">Original audio · Synchronized charts</span></header>
<div class="transport"><div class="controls"><button id="play" aria-label="Play or pause">Play</button><button id="back" aria-label="Back five seconds">−5 s</button>
<button id="forward" aria-label="Forward five seconds">+5 s</button><span class="spacer"></span>
<label>Playback <select id="speed"><option>.5</option><option>.75</option><option selected>1</option></select></label>
<label>View <select id="view"><option value="perspective">Highway</option><option value="flat">Flat</option></select></label>
<label>Look ahead <select id="lookahead"><option value="2.5">2.5 s</option><option value="4" selected>4 s</option><option value="6">6 s</option></select></label>
<button id="fullscreen" aria-label="Toggle full screen">Full screen</button></div>
<div class="seek-row"><input id="seek" type="range" min="0" step=".01" value="0" aria-label="Seek in source audio"><output id="clock">0:00</output></div>
<details class="audio-more"><summary>Audio controls</summary><audio id="audio" controls preload="metadata" src="__AUDIO__"></audio></details></div>
<p id="error" role="alert"></p>
<details id="songChecks" hidden><summary id="checkSummary">Whole-song checks</summary><p>Review flags only. Notes are unchanged. A clean scan does not certify musical quality.</p><div id="checkItems"></div></details>
<div class="highways"><section class="track"><div class="track-head"><span class="track-kicker">Original model output</span><h2>Autochart Guitar</h2><p class="track-controls">Expert <span>·</span> Original notes &amp; holds</p></div><canvas id="candidate" aria-label="Autochart guitar highway"></canvas><p class="track-foot">Guitar · Green / Red / Yellow / Blue / Orange</p></section>
<section class="track" id="baselinePanel" hidden><div class="track-head"><span class="track-kicker">Comparison</span><h2>Project Guitar</h2><p class="track-controls">Expert <span>·</span> Saved baseline</p></div><canvas id="baseline" aria-label="Baseline Expert guitar highway"></canvas><p class="track-foot">Same source audio · Historical project chart</p></section>
<section class="track" id="partsPanel" hidden><div class="track-head"><span class="track-kicker">Band chart</span><h2 id="partTitle">Other instruments</h2>
<p class="track-controls"><label>Part <select id="part"></select></label> <label>Level <select id="difficulty"></select></label></p></div>
<canvas id="band" aria-label="Other instrument chart highway"></canvas><p class="track-foot" id="partCount"></p></section></div>
<div class="legend"><span>Space: play / pause · &larr; &rarr; seek · Grid: source seconds</span><span>F: raw force flag · T: raw tap flag · Purple bar: open note</span></div>
<nav id="reviews"></nav>
<details><summary>How to read this preview</summary><p>Notes approach the fret buttons at the bottom. Sustains retain each lane's original end time. All panels use the same audio clock and view settings. Changing the view never changes your chart. Technique labels show raw flags; this is a listening aid, not an RB3 gameplay simulation. No reference chart notes were supplied to the generator.</p></details>
<details><summary>Chart details &amp; review warnings</summary><p id="counts"></p><ul>__WARNINGS__</ul><p id="issues"></p></details>
<details><summary>Generation evidence</summary><p><a href="provenance.json">Provenance</a> ·
<a href="expert-events.json">Lossless Expert events</a> · <a href="engine-output/chart/full_song_report.json">Engine report</a></p>
<p>Event ancestry identifies the model output. Pitch and calibrated note confidence are unknown.
This review cannot be packaged as an RB3 draft.</p></details>
<script id="data" type="application/json">__DATA__</script><script>
'use strict';
const data=JSON.parse(document.getElementById('data').textContent);
const audio=document.getElementById('audio'),seek=document.getElementById('seek');
const play=document.getElementById('play'),clock=document.getElementById('clock');
const colors=['#53d878','#f26066','#f0ce50','#53a5f5','#f6a151'];
for(const [label,url] of Object.entries(data.links)){const a=document.createElement('a');a.textContent=label;a.href=url;a.style.marginRight='20px';document.getElementById('reviews').append(a);}
seek.max=data.duration;
const viewMode=document.getElementById('view'),lookahead=document.getElementById('lookahead');
viewMode.onchange=draw;lookahead.onchange=draw;
document.getElementById('fullscreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch(e){document.getElementById('error').textContent='Full screen is unavailable in this browser.';}};
document.getElementById('counts').textContent=`${data.counts.events} attacks · ${data.counts.chords} chords · ${data.counts.sustains} sustains · ${data.counts.opens} open · ${data.counts.force_markers} force · ${data.counts.taps} tap`;
document.getElementById('issues').textContent=`${data.issues.length} events require compatibility review. All are preserved here.`;
if(data.baseline)document.getElementById('baselinePanel').hidden=false;
const part=document.getElementById('part'),difficulty=document.getElementById('difficulty');
if(Object.keys(data.parts).length){
 document.getElementById('partsPanel').hidden=false;
 for(const instrument of Object.keys(data.parts)){
  const o=document.createElement('option');o.value=instrument;o.textContent=instrument[0].toUpperCase()+instrument.slice(1);part.append(o);
  for(const notes of Object.values(data.parts[instrument]))notes.sort((a,b)=>a.start-b.start);
 }
 if(data.parts.drums)part.value='drums';
 function choosePart(){document.getElementById('partTitle').textContent=part.options[part.selectedIndex].text;difficulty.replaceChildren();for(const d of ['expert','hard','medium','easy']){
  if(data.parts[part.value][d]){const o=document.createElement('option');o.value=d;o.textContent=d[0].toUpperCase()+d.slice(1);difficulty.append(o);}
 }draw();}
 part.onchange=choosePart;difficulty.onchange=draw;choosePart();
}
function timeLabel(t){return `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}.${Math.floor(t%1*10)}`;}
function jump(t){audio.currentTime=Math.max(0,Math.min(Number.isFinite(audio.duration)?audio.duration:data.duration,t));draw();}
async function toggle(){if(audio.paused){try{await audio.play();}catch(e){document.getElementById('error').textContent=e.message;}}else audio.pause();}
play.onclick=toggle;document.getElementById('back').onclick=()=>jump(audio.currentTime-5);
document.getElementById('forward').onclick=()=>jump(audio.currentTime+5);
seek.oninput=()=>jump(Number(seek.value));document.getElementById('speed').onchange=e=>{audio.playbackRate=Number(e.target.value);};
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
if(e.code==='Space'){e.preventDefault();toggle();}else if(e.code==='ArrowLeft'){e.preventDefault();jump(audio.currentTime-5);}else if(e.code==='ArrowRight'){e.preventDefault();jump(audio.currentTime+5);}});
audio.onplay=()=>{play.textContent='Pause';};audio.onpause=()=>{play.textContent='Play';};
audio.onerror=()=>{document.getElementById('error').textContent='The browser could not play this audio format. Open the original MP3 or use a browser that supports it; no chart timing has been changed.';};
// Independent Canvas renderer. Geometry is display-only; event times are never changed.
function highway(id,events,t,drums=false){
 const canvas=document.getElementById(id),r=canvas.getBoundingClientRect(),w=r.width,h=r.height;
 if(!w||!h)return;
 const dpr=Math.min(window.devicePixelRatio||1,2);
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
 const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
 const palette=drums?['#f5ab54','#ff606e','#f3d34f','#5ab5ff','#53e49a']:colors;
 const count=drums?4:5,top=24,hit=h-65,near=w*.86,far=w*.24,span=Number(lookahead.value),tilted=viewMode.value==='perspective';
 const minimum=1/(1+span*.72);
 function project(dt){const u=tilted?(1/(1+Math.max(-.18,dt)*.72)-minimum)/(1-minimum):1-dt/span;
  const width=tilted?far+(near-far)*u:near;return {y:top+(hit-top)*u,left:(w-width)/2,width,u};}
 function laneX(g,l){return g.left+g.width*((drums?l-1:l)+.5)/count;}
 function line(g,color,width=1){c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(g.left,g.y);c.lineTo(g.left+g.width,g.y);c.stroke();}
 function polygon(points,fill,stroke){c.beginPath();points.forEach((p,i)=>i?c.lineTo(...p):c.moveTo(...p));c.closePath();if(fill){c.fillStyle=fill;c.fill();}if(stroke){c.strokeStyle=stroke;c.lineWidth=1;c.stroke();}}
 const glow=c.createRadialGradient(w/2,top,4,w/2,h*.28,w*.75);glow.addColorStop(0,'#243857');glow.addColorStop(1,'#080d17');c.fillStyle=glow;c.fillRect(0,0,w,h);
 const front=project(0),back=project(span),floor=project(-.16);
 const road=c.createLinearGradient(0,top,0,h);road.addColorStop(0,'#161e30');road.addColorStop(.5,'#121b2b');road.addColorStop(1,'#1c293d');
 polygon([[back.left,back.y],[back.left+back.width,back.y],[floor.left+floor.width,floor.y],[floor.left,floor.y]],road);
 for(let l=0;l<count;l++){
  const color=palette[drums?l+1:l];
  polygon([[back.left+back.width*l/count,back.y],[back.left+back.width*(l+1)/count,back.y],[floor.left+floor.width*(l+1)/count,floor.y],[floor.left+floor.width*l/count,floor.y]],color+'09');
 }
 for(let l=0;l<=count;l++){c.beginPath();c.moveTo(back.left+back.width*l/count,back.y);c.lineTo(floor.left+floor.width*l/count,floor.y);c.strokeStyle=l===0||l===count?'#57708e':'#34435c';c.lineWidth=l===0||l===count?2:1;c.stroke();}
 c.font='10px "Segoe UI",sans-serif';c.textAlign='right';
 for(let sec=Math.ceil(t*2)/2;sec<=t+span;sec+=.5){const g=project(sec-t);line(g,Number.isInteger(sec)?'#54668070':'#39476050');if(Number.isInteger(sec)){c.fillStyle='#7891af';c.fillText(String(sec),g.left-8,g.y+3);}}
 line(front,'#a3c6e9',2);
 // Draw tails first, then gems far-to-near. This prevents distant gems covering near attacks.
 const visible=[];for(const e of events){if(e.start>t+span)break;if(e.end<t-.18)continue;visible.push(e);}
 function tail(l,end,start,color,open=false){if(end<=start)return;
  const a=project(Math.max(-.16,start-t)),b=project(Math.min(span,end-t));
  const xa=open?w/2:laneX(a,l),xb=open?w/2:laneX(b,l),wa=open?a.width*.85:Math.max(2,a.width/count*.13),wb=open?b.width*.85:Math.max(1,b.width/count*.13);
  polygon([[xb-wb/2,b.y],[xb+wb/2,b.y],[xa+wa/2,a.y],[xa-wa/2,a.y]],color+'a0');
  if(!open){c.strokeStyle=color;c.lineWidth=1.4;c.beginPath();c.moveTo(xb,b.y);c.lineTo(xa,a.y);c.stroke();}}
 for(const e of visible){if(e.open)tail(7,e.end,e.start,'#b695ff',true);else for(const l of e.lanes){if(!(drums&&l===0))tail(l,e.ends_by_lane?.[String(l)]??e.end,e.start,palette[l]);}}
 function gem(x,y,radius,color,ring=false){
  c.fillStyle='#03060b';c.beginPath();c.ellipse(x,y+3,radius+2,radius*.43+2,0,0,Math.PI*2);c.fill();
  const fill=c.createLinearGradient(0,y-radius*.5,0,y+radius*.55);fill.addColorStop(0,'#ffffff');fill.addColorStop(.18,color);fill.addColorStop(1,'#131c2c');
  c.fillStyle=fill;c.strokeStyle=color;c.lineWidth=1.5;c.beginPath();c.ellipse(x,y,radius,radius*.43,0,0,Math.PI*2);c.fill();c.stroke();
  c.fillStyle=ring?'#eaf6ff':'#ffffff80';c.beginPath();c.ellipse(x,y-1,radius*.60,radius*.20,0,0,Math.PI*2);c.fill();
 }
 for(let i=visible.length-1;i>=0;i--){const e=visible[i],dt=e.start-t;if(dt<-.16)continue;const g=project(dt);
  if(e.open){polygon([[g.left+6,g.y-4],[g.left+g.width-6,g.y-4],[g.left+g.width-6,g.y+4],[g.left+6,g.y+4]],'#b99aff','#e8d8ff');}
  else for(const l of e.lanes){if(drums&&l===0){line(g,'#ffbd6a',6);line(g,'#fff0ca',1.5);}else gem(laneX(g,l),g.y,Math.max(3,Math.min(g.width/count*.34,28)),palette[l],e.tap);}
  if(e.force||e.tap){c.font='bold 10px "Segoe UI",sans-serif';c.textAlign='left';c.fillStyle=e.tap?'#dfcaff':'#d8eaff';c.fillText(`${e.force?'F':''}${e.tap?'T':''}`,g.left+g.width+7,g.y+3);}
 }
 // Fret receptors are visual alignment targets, not a score/gameplay simulation.
 const active=new Set();if(!audio.paused)for(const e of visible)if(e.start<=t+.025&&e.start>=t-.09)for(const l of e.lanes)active.add(l);
 for(let l=drums?1:0;l<5;l++){
  const x=laneX(front,l),radius=Math.min(front.width/count*.34,28),color=palette[l];
  if(active.has(l)){c.shadowColor=color;c.shadowBlur=24;}gem(x,front.y,radius,color,active.has(l));c.shadowBlur=0;
  c.fillStyle='#99aec8';c.font='10px "Segoe UI",sans-serif';c.textAlign='center';c.fillText((drums?['Kick','Red','Yellow','Blue','Green']:['G','R','Y','B','O'])[l],x,hit+34);
 }
 if(drums){c.fillStyle='#ba8d56';c.font='10px "Segoe UI",sans-serif';c.textAlign='center';c.fillText('KICK  -',w/2,h-10);}
 const haze=c.createLinearGradient(0,0,0,top+65);haze.addColorStop(0,'#0b101e');haze.addColorStop(1,'#0b101e00');c.fillStyle=haze;c.fillRect(0,0,w,top+65);
}

function draw(){const t=audio.currentTime||0;seek.value=t;clock.textContent=`${timeLabel(t)} / ${timeLabel(data.duration)}`;highway('candidate',data.events,t);if(data.baseline)highway('baseline',data.baseline.events,t);
 if(part.value&&difficulty.value){const notes=data.parts[part.value][difficulty.value];highway('band',notes,t,part.value==='drums');document.getElementById('partCount').textContent=`${notes.length} events · RB3 Charts ${part.value} · source-audio seconds`;}}
if(data.checks){
 const panel=document.getElementById('songChecks'),items=document.getElementById('checkItems');panel.hidden=false;
 const findings=data.checks.findings||[];
 document.getElementById('checkSummary').textContent=`Whole-song checks: ${data.checks.status==='unavailable'?'unavailable':findings.length+' passages to review'}`;
 if(data.checks.reason){const p=document.createElement('p');p.textContent=data.checks.reason;items.appendChild(p);}
 for(const f of findings){const row=document.createElement('p'),button=document.createElement('button');button.textContent=`${timeLabel(f.start)} - ${timeLabel(f.end)}`;button.onclick=()=>jump(Math.max(0,f.start-1));row.appendChild(button);row.appendChild(document.createTextNode(' '+f.message));
 if(f.reference_start!=null){const ref=document.createElement('button');ref.textContent=`Compare ${timeLabel(f.reference_start)}`;ref.onclick=()=>jump(Math.max(0,f.reference_start-1));row.appendChild(ref);}items.appendChild(row);}
}
function frame(){draw();requestAnimationFrame(frame);}requestAnimationFrame(frame);
</script></body></html>'''

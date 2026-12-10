"""Self-contained interactive replay page (inline JS, data embedded as JSON): play / pause / scrub.

  python scripts/viz/replay_html.py results/viz/runs/alns-greedy_s3.json results/viz/runs/ssi_s3.json \
      --out results/viz/replay.html --json results/viz/replay_s3.json

The data is the same reconstruction scripts/viz/replay.py draws (scripts/viz/reconstruct.py, every job checked
against the executor's t_end); the page only interpolates positions along the logged routes.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP                                               # noqa: E402

from forge.exec.fleet import Fleet                                # noqa: E402
from forge.mission.world import generate_v2                      # noqa: E402


def r3(x):
    return round(float(x), 3)


def export(w, sides):
    names = RP.node_names(w)
    edges = []
    for e in w.edges:
        st = RP.site_style(e)
        lab = []
        if e.gap > 0:
            lab.append(f'gap {e.gap * 100:.0f} cm')
        if e.surface == 'wet':
            lab.append(f'wet ramp {abs(math.degrees(e.slope)):.1f}°')
        elif e.slope != 0:
            lab.append(f'dusty ramp {abs(math.degrees(e.slope)):.1f}°')
        if e.step > 0:
            lab.append(f'step {e.step * 1000:.0f} mm')
        if e.width < 1.0:
            lab.append(f'{e.width * 100:.0f} cm wide')
        if e.height < 1.0:
            lab.append(f'{e.height * 100:.0f} cm ceiling')
        edges.append(dict(a=e.a, b=e.b, color=st['color'], lw=st['lw'], dash=not isinstance(st['ls'], str),
                          label=' / '.join(lab), hard=bool(e.gap > 0 or e.step > 0 or e.surface == 'wet'
                                                          or e.width < 1 or e.height < 1),
                          hard_label=' + '.join(x for x in lab if not x.startswith('dusty'))))
    tasks = [dict(id=t.id, kind=('heavy' if t.kind == 'move' and not t.divisible else t.kind), a=t.a, b=t.b,
                  rel=r3(t.release), due=r3(t.release + t.deadline), grace=r3(t.grace), worth=r3(t.worth),
                  dl=r3(t.deadline)) for t in w.tasks]
    out = dict(horizon=w.horizon, world=w.name, nodes=[[r3(x), r3(y)] for x, y in w.xy], names=names, edges=edges,
               depot=w.depot, tasks=tasks, base_col=RP.BASE_COL, base_txt=RP.BASE_TXT, sides=[])
    for s in sides:
        gl = []
        for g in s.glyphs:
            at = g['at']
            gl.append(dict(t0=r3(g['t0']), t1=r3(g['t1']), u=g['units'], sh=g['shape'], sp=g.get('split_at'),
                           ph=g['phase'], lb=g['label'],
                           at=(['n', at[1]] if at[0] == 'node' else ['p', [[u, v, r3(a), r3(b)] for u, v, a, b in at[1]]])))
        out['sides'].append(dict(
            title=s.title, short=s.short, method=s.run['method'], frac=s.run['result']['frac'],
            value=s.run['result']['value'], worth=s.worth, keys=s.keys, att0=s.att0,
            mounts=[[r3(t), u, a] for t, u, a in s.mounts], deliv=[[r3(t), r3(v), k] for t, v, k, _ in s.deliv],
            done=s.done_t, assigned=s.assigned, docks=[r3(x) for x in s.n_merge_t], splits=[r3(x) for x in s.n_split_t],
            jobs=[[r3(rec['t']), s.job_caption(j, names)] for j, rec in enumerate(s.jobs)], glyphs=gl,
            commit=s.run['commit'], params=s.run['params']))
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>forge mission replay</title>
<style>
:root{--bg:#fbfaf7;--fg:#111827;--mut:#6b7280;--card:#fff;--line:#d1d5db}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15171a;--fg:#e5e7eb;--mut:#9ca3af;--card:#1f2226;--line:#374151}}
:root[data-theme="dark"]{--bg:#15171a;--fg:#e5e7eb;--mut:#9ca3af;--card:#1f2226;--line:#374151}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:12px 16px 4px}h1{font-size:18px;margin:0 0 4px}p.note{margin:0;color:var(--mut);font-size:12.5px;max-width:1100px}
.ctl{display:flex;gap:10px;align-items:center;padding:8px 16px;flex-wrap:wrap}
.ctl button{font:inherit;padding:4px 14px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
.ctl input[type=range]{flex:1;min-width:200px}#clock{font:600 20px ui-monospace,monospace;min-width:80px}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:0 16px}
@media (max-width:900px){.maps{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}
.card h2{font-size:14px;margin:0 0 4px}canvas{width:100%;display:block}
.stats{font:12.5px ui-monospace,monospace;white-space:pre;color:var(--fg)}
.tick{font:11.5px ui-monospace,monospace;white-space:pre;color:var(--mut);min-height:4.4em;overflow:hidden}
.bottom{display:grid;grid-template-columns:2fr 1fr;gap:10px;padding:10px 16px 16px}
@media (max-width:900px){.bottom{grid-template-columns:1fr}}
.leg{font-size:12px;color:var(--mut)}.leg span.sw{display:inline-block;width:11px;height:11px;margin:0 4px -1px 10px;border-radius:2px}
</style></head><body>
<header><h1 id="h1">forge mission replay</h1>
<p class="note">2D schematic of the site graph; body glyphs are not to scale. Bodies follow graph edges at the executor's
edge times; docking, mounting, loading and lifting are timed intervals at a node (the executor charges time, there is no
docking trajectory). Every merge, split, route and task comes from the logged run (each job's phases re-derived with the
executor's router and checked against its logged end time).</p>
<p class="note" id="selnote" style="font-style:italic"></p></header>
<div class="ctl"><button id="play">Play</button><span id="clock">00:00</span>
<input id="scrub" type="range" min="0" max="2400" step="1" value="0">
<label>speed <select id="speed"><option>10</option><option selected>30</option><option>60</option><option>120</option></select>x</label></div>
<div class="maps" id="maps"></div>
<div class="bottom"><div class="card"><h2>Value delivered (% of mission worth)</h2><canvas id="val" height="200"></canvas></div>
<div class="card leg" id="legend"></div></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const H=D.horizon, ATT={lifter:'L',camera:'C',arm:'A',gripper:'G'};
const KIND={move:'■',heavy:'◆',reach:'▲',inspect:'●',tow:'✚',grasp:'★',drag:'✖'};
const PH={idle:'#9aa0a6',travel:'#1f2937',drive:'#111827',carry:'#111827',work:'#16a34a',dock:'#eab308',mount:'#0ea5e9',release:'#ef4444',wait:'#9aa0a6',unexplained:'#ff00ff'};
const XMIN=-100,XMAX=90,YMIN=-98,YMAX=52,CELL=3.4;
const mm=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0');
document.getElementById('selnote').textContent=D.note||'';
document.getElementById('h1').textContent='forge mission replay: '+D.world.split('-').slice(0,2).join(' ')+' (frozen paper world), '+D.sides.map(s=>s.short).join(' vs ');
const maps=document.getElementById('maps');
const S=D.sides.map((s,i)=>{const c=document.createElement('div');c.className='card';
 c.innerHTML=`<h2>${s.title}</h2><canvas width="950" height="750"></canvas><div class="stats"></div><div class="tick"></div>`;
 maps.appendChild(c);return {s,cv:c.querySelector('canvas'),st:c.querySelector('.stats'),tk:c.querySelector('.tick')};});
const css=getComputedStyle(document.documentElement);
function X(cv,x){return (x-XMIN)/(XMAX-XMIN)*cv.width} function Y(cv,y){return (YMAX-y)/(YMAX-YMIN)*cv.height}
const sc=cv=>cv.width/(XMAX-XMIN);
function att(s,u,t){const a=(s.att0[u]||[]).slice();for(const [tm,uu,x] of s.mounts) if(uu==u&&tm<=t) a.push(x);return a}
function posOn(g,t){if(g.at[0]=='n') return [D.nodes[g.at[1]],null];const segs=g.at[1];
 for(let i=0;i<segs.length;i++){const [u,v,a,b]=segs[i]; if(t<=b||i==segs.length-1){const f=b<=a?0:Math.min(1,Math.max(0,(t-a)/(b-a)));
  const p=D.nodes[u],q=D.nodes[v];return [[p[0]+f*(q[0]-p[0]),p[1]+f*(q[1]-p[1])],segs[i]]}}}
function cells(n,sh,sp){const out=[];if(sh=='pair'){const a=sp||Math.floor(n/2);for(let k=0;k<a;k++)out.push([k,0]);for(let k=0;k<n-a;k++)out.push([a+1+k,0]);}
 else if(sh=='block'){for(let k=0;k<n;k++)out.push([Math.floor(k/2),k%2]);} else for(let k=0;k<n;k++)out.push([k,0]);return out}
const EDGE={};D.edges.forEach(e=>{EDGE[e.a+','+e.b]=e;EDGE[e.b+','+e.a]=e});
function drawSite(cv,ctx){const k=sc(cv);
 const zones=[[22,-34,86,32,'warehouse floor','#eef2f7'],[-98,-24,-24,36,'rubble zone','#f5ede3'],[-10,-96,48,-28,'narrow passages','#f1edf8'],[22,34,86,50,'shelves','#eef6ee']];
 for(const [x0,y0,x1,y1,l,c] of zones){ctx.fillStyle=c;ctx.fillRect(X(cv,x0),Y(cv,y1),(x1-x0)*k,(y1-y0)*k);ctx.fillStyle='#6b7280';ctx.font='italic 12px sans-serif';if(l=='warehouse floor'){ctx.textAlign='right';ctx.fillText(l,X(cv,x1)-4,Y(cv,y0)-5)}else if(l=='shelves'){ctx.textAlign='right';ctx.fillText(l,X(cv,x1)-4,Y(cv,y0)-4)}else{ctx.fillText(l,X(cv,x0)+4,Y(cv,y0)-5)}ctx.textAlign='left'}
 for(const e of D.edges){const p=D.nodes[e.a],q=D.nodes[e.b];ctx.strokeStyle=e.color;ctx.lineWidth=e.lw*1.2;ctx.setLineDash(e.dash?[6,4]:[]);ctx.lineCap='round';
  ctx.beginPath();ctx.moveTo(X(cv,p[0]),Y(cv,p[1]));ctx.lineTo(X(cv,q[0]),Y(cv,q[1]));ctx.stroke();ctx.setLineDash([]);
  if(e.label){ctx.fillStyle=e.color;ctx.font='10.5px sans-serif';let dx=q[0]-p[0],dy=q[1]-p[1],dl=Math.hypot(dx,dy)||1,nx=-dy/dl,ny=dx/dl;if(ny<-0.1||(Math.abs(ny)<=0.1&&nx<0)){nx=-nx;ny=-ny}ctx.textAlign=Math.abs(nx)<0.5?'center':(nx>0?'left':'right');ctx.fillText(e.label,X(cv,(p[0]+q[0])/2+3*nx),Y(cv,(p[1]+q[1])/2+3*ny)-(ny>0.5?2:-4));ctx.textAlign='left'}}
 D.nodes.forEach((p,i)=>{if(i==D.depot){ctx.fillStyle='#374151';ctx.fillRect(X(cv,p[0]-4),Y(cv,p[1]+4),8*k,8*k);ctx.font='11px sans-serif';ctx.textAlign='center';ctx.fillText('DEPOT',X(cv,p[0]),Y(cv,p[1]-7));ctx.textAlign='left';return}
  ctx.fillStyle='#6b7280';ctx.beginPath();ctx.arc(X(cv,p[0]),Y(cv,p[1]),3,0,7);ctx.fill();const n=D.names[i];
  if(/^shelf/.test(n)){ctx.font='10.5px sans-serif';ctx.fillText(n,X(cv,p[0])+5,Y(cv,p[1])-3)}else if(n=='narrow entry'){ctx.font='10.5px sans-serif';ctx.textAlign='right';ctx.fillText(n,X(cv,p[0])-5,Y(cv,p[1])+4);ctx.textAlign='left'}else if(/^(rubble|narrow|ramp|detour)/.test(n)){ctx.font='10.5px sans-serif';ctx.textAlign='center';ctx.fillText(n,X(cv,p[0]),Y(cv,p[1])+14);ctx.textAlign='left'}})}
function drawSide(o,t){const {s,cv}=o,ctx=cv.getContext('2d'),k=sc(cv);ctx.fillStyle='#fbfaf7';ctx.fillRect(0,0,cv.width,cv.height);drawSite(cv,ctx);
 // tasks
 const per={};for(const tk of D.tasks){if(tk.rel>t) continue;const dn=s.done[tk.id];if(dn!==undefined&&dn<=t) continue;
  const late=t-tk.due;if(late>tk.grace) continue;(per[tk.a]=per[tk.a]||[]).push(tk)}
 for(const n in per){per[n].sort((a,b)=>a.rel-b.rel).forEach((tk,i)=>{const p=D.nodes[n];const c=t<=tk.due-0.25*tk.dl?'#16a34a':(t<=tk.due?'#f59e0b':'#dc2626');
  const busy=s.assigned[tk.id]!==undefined&&s.assigned[tk.id]<=t;ctx.font=(10+5*Math.sqrt(tk.worth/120))+'px sans-serif';ctx.fillStyle=c;ctx.globalAlpha=busy?0.45:1;
  ctx.fillText(KIND[tk.kind],X(cv,p[0]-6+2.6*(i%6)),Y(cv,p[1]+4.5+2.6*Math.floor(i/6)));ctx.globalAlpha=1})}
 // bodies
 const act=s.glyphs.filter(g=>g.t0<=t&&(t<g.t1||(t>=H&&g.t1>=H)));const atN={},mov=[];
 for(const g of act){const [p,seg]=posOn(g,t);if(!seg){const key=p[0].toFixed(2)+','+p[1].toFixed(2);(atN[key]=atN[key]||[]).push([g,p])} else mov.push([g,p,seg])}
 const put=(g,cx,cy)=>{const cl=cells(g.u.length,g.sh,g.sp);const nx=Math.max(...cl.map(c=>c[0]))+1,ny=Math.max(...cl.map(c=>c[1]))+1;
  const ox=cx-nx*CELL/2,oy=cy-ny*CELL/2;g.u.forEach((u,i)=>{const [a,b]=cl[i];const key=s.keys[u].split('~')[0];ctx.fillStyle=D.base_col[key];
   ctx.strokeStyle=PH[g.ph]||'#111';ctx.lineWidth=['work','dock','mount','release'].includes(g.ph)?2.4:1;
   const x=X(cv,ox+a*CELL),y=Y(cv,oy+(b+1)*CELL);ctx.fillRect(x,y,CELL*0.92*k,CELL*0.92*k);ctx.strokeRect(x,y,CELL*0.92*k,CELL*0.92*k);
   const at=att(s,u,t);if(at.length){ctx.fillStyle='#fff';ctx.font='bold 10px sans-serif';ctx.textAlign='center';ctx.fillText(at.map(x=>ATT[x]).join(''),x+CELL*0.46*k,y+CELL*0.62*k);ctx.textAlign='left'}});
  if(g.ph=='dock'||(g.ph=='release'&&t-g.t0<7)){const col=g.ph=='dock'?'#eab308':'#ef4444';ctx.strokeStyle=col;ctx.lineWidth=3;const pad=CELL*0.5;
   ctx.strokeRect(X(cv,ox-pad),Y(cv,oy+ny*CELL+pad),(nx*CELL+2*pad)*k,(ny*CELL+2*pad)*k);ctx.fillStyle=col;ctx.font='bold 11px sans-serif';ctx.textAlign='center';
   ctx.fillText(g.ph=='dock'?g.lb.replace('dock','DOCK'):'SPLIT',X(cv,cx),Y(cv,oy+ny*CELL+pad)-4);ctx.textAlign='left'}
  if((g.ph=='work'||g.ph=='mount')&&g.lb){ctx.fillStyle=g.ph=='work'?'#15803d':'#0369a1';ctx.font='11px sans-serif';ctx.textAlign='center';ctx.fillText(g.lb,X(cv,cx),Y(cv,oy)+14);ctx.textAlign='left'}
  if(g.ph=='carry'){ctx.fillStyle='#92400e';ctx.fillRect(X(cv,ox+0.3),Y(cv,oy+ny*CELL+0.9),nx*CELL*0.8*k,0.8*k)}};
 for(const key in atN){const gs=atN[key].sort((a,b)=>Math.min(...a[0].u)-Math.min(...b[0].u));const n=gs.length;
  gs.forEach(([g,p],i)=>{let cx=p[0],cy=p[1]-1.6*CELL;if(n>1){const ang=-Math.PI/2+(i-(n-1)/2)*Math.min(0.9,2.6/n),rr=2*CELL+0.5*n;cx=p[0]+rr*Math.cos(ang);cy=p[1]+rr*Math.sin(ang)*0.9}put(g,cx,cy)})}
 for(const [g,p,seg] of mov){const segs=g.at[1];ctx.strokeStyle=g.ph=='carry'?'rgba(194,65,12,.3)':'rgba(31,41,55,.25)';ctx.lineWidth=2;ctx.beginPath();
  let q=D.nodes[segs[0][0]];ctx.moveTo(X(cv,q[0]),Y(cv,q[1]));for(const sg of segs){q=D.nodes[sg[1]];ctx.lineTo(X(cv,q[0]),Y(cv,q[1]))}ctx.stroke();put(g,p[0],p[1]);
  const e=EDGE[seg[0]+','+seg[1]];if(e&&e.hard&&e.hard_label){const who=g.sh=='pair'?'coalition':g.u.length+'-base body';ctx.font='bold 11px sans-serif';
   const txt=who+' crossing '+e.hard_label,w=ctx.measureText(txt).width;ctx.fillStyle='#fef3c7';ctx.fillRect(X(cv,p[0])-w/2-3,Y(cv,p[1]+2.2*CELL)-13,w+6,17);
   ctx.fillStyle='#7f1d1d';ctx.textAlign='center';ctx.fillText(txt,X(cv,p[0]),Y(cv,p[1]+2.2*CELL));ctx.textAlign='left'}}
 const v=s.deliv.filter(d=>d[0]<=t).reduce((a,d)=>a+d[1],0),dk=s.docks.filter(x=>x<=t).length,sp=s.splits.filter(x=>x<=t).length;
 const done=Object.values(s.done).filter(x=>x<=t).length,nb=new Set(act.map(g=>g.u.join(','))).size;
 o.st.textContent=`value ${v.toFixed(0).padStart(6)} (${(v/s.worth*100).toFixed(1)} %)   tasks done ${done}/${D.tasks.length}   bodies now ${nb}   dock events ${dk}   splits ${sp}`;
 o.tk.textContent=s.jobs.filter(j=>j[0]<=t).slice(-4).map(j=>j[1]).join('\n')}
const vc=document.getElementById('val'),COLS=['#c2410c','#475569'];
function drawVal(t){vc.width=vc.clientWidth*devicePixelRatio;vc.height=200*devicePixelRatio;const c=vc.getContext('2d');c.scale(devicePixelRatio,devicePixelRatio);
 const W=vc.clientWidth,Hh=200,L=40,B=20;const top=Math.max(...D.sides.map(s=>s.value/s.worth*100))*1.15;c.clearRect(0,0,W,Hh);
 c.strokeStyle=css.getPropertyValue('--line');c.fillStyle=css.getPropertyValue('--mut');c.font='11px sans-serif';
 for(let x=0;x<=H;x+=600){const px=L+x/H*(W-L-10);c.fillText(mm(x),px-14,Hh-4)}for(let y=0;y<=top;y+=20){const py=Hh-B-y/top*(Hh-B-10);c.fillText(y,8,py+4)}
 D.sides.forEach((s,i)=>{for(const full of [true,false]){c.strokeStyle=COLS[i];c.globalAlpha=full?0.25:1;c.lineWidth=full?1.5:2.5;c.beginPath();let acc=0,px=L,py=Hh-B;c.moveTo(px,py);
  for(const d of s.deliv){if(!full&&d[0]>t) break;const nx=L+d[0]/H*(W-L-10);c.lineTo(nx,py);acc+=d[1];py=Hh-B-acc/s.worth*100/top*(Hh-B-10);c.lineTo(nx,py)}
  c.lineTo(L+(full?H:t)/H*(W-L-10),py);c.stroke();c.globalAlpha=1;if(!full){c.fillStyle=COLS[i];c.font='bold 12px sans-serif';c.fillText(s.short+': '+acc.toFixed(0),L+t/H*(W-L-10)+6,py+4)}}});
 c.strokeStyle='#111827';c.lineWidth=1;c.beginPath();const tx=L+t/H*(W-L-10);c.moveTo(tx,4);c.lineTo(tx,Hh-B);c.stroke()}
document.getElementById('legend').innerHTML='<b>Base modules</b><br>'+Object.entries(D.base_col).map(([k,c])=>`<span class="sw" style="background:${c}"></span>${D.base_txt[k]}`).join('<br>')+
 '<br><br><b>Letters</b>: L lifter, C camera, A arm, G gripper.<br><b>Tasks</b> at their pick node: ■ totes ◆ rigid item ▲ shelf pick ● inspect ✚ tow ★ grasp ✖ drag; green before deadline, orange near it, red decaying, faded = assigned.<br>'+
 '<b>Rings</b>: yellow = dock (latch) interval, red = split.<br><br>'+D.sides.map(s=>`${s.short}: ${(s.frac*100).toFixed(1)} % of worth (value ${s.value}); commit ${s.commit}`).join('<br>');
const sl=document.getElementById('scrub');sl.max=H;let t=0,playing=false,last=null;
function draw(){S.forEach(o=>drawSide(o,t));drawVal(t);document.getElementById('clock').textContent=mm(t);sl.value=t}
sl.oninput=()=>{t=+sl.value;draw()};
document.getElementById('play').onclick=e=>{playing=!playing;e.target.textContent=playing?'Pause':'Play';last=null;if(playing){if(t>=H)t=0;requestAnimationFrame(step)}};
function step(ts){if(!playing)return;if(last!==null)t=Math.min(H,t+(ts-last)/1000*+document.getElementById('speed').value);last=ts;draw();if(t>=H){playing=false;document.getElementById('play').textContent='Play';return}requestAnimationFrame(step)}
window.onresize=draw;draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', default='results/viz/replay.html')
    ap.add_argument('--json', default='')
    ap.add_argument('--note', default='', help='seed-selection note shown under the header')
    a = ap.parse_args()
    Fleet.EXACT_KEYS = True
    seed = json.load(open(a.runs[0]))['seed']
    w = generate_v2(seed, n_bases=8, load=4, scale=3)
    sides = [RP.load_side(w, f) for f in a.runs]
    for s in sides:
        if s.rc.issues:
            print(s.run['method'], 'reconstruction issues:', s.rc.issues[:5])
    data = export(w, sides)
    data['note'] = a.note
    js = json.dumps(data, separators=(',', ':')).replace('</', '<\\/')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        f.write(PAGE.replace('__DATA__', js))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(data, f)
    print(a.out, os.path.getsize(a.out) // 1024, 'kB')


if __name__ == '__main__':
    main()

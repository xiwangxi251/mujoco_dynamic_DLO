import json
import os
from pathlib import Path

ROOT = Path('C:/Users/27642/Desktop/mujoco')
OUT = Path(os.environ.get('VIDEO_RUN_OUT',str(ROOT / 'outputs/targetnode_e7_scratch20m_eval7x10_20261105')))
episodes = json.loads((OUT / 'episodes.json').read_text(encoding='utf-8'))
assert len(episodes)==70 or os.environ.get('STATIC_POINT_SCAN_GALLERY') == '1'
gallery = []
for episode in episodes:
    trace = json.loads((OUT / episode['directory'] / 'trace.json').read_text(encoding='utf-8'))
    rows = [row for row in trace if row.get('reward') is not None]
    rewards = [float(row['reward']) for row in rows]
    cumulative = [float(row['cumulative_reward']) for row in rows]
    if len(rewards) != int(episode['steps']) or not rewards:
        raise RuntimeError(f"Missing per-step rewards for seed {episode['seed']}")
    if abs(cumulative[-1] - float(episode['episode_return'])) > 1e-7:
        raise RuntimeError(f"Cumulative reward does not match episode return for seed {episode['seed']}")
    gallery.append({
        key: episode.get(key) for key in (
            'seed', 'scene', 'stage', 'goal_node', 'goal_tolerance', 'frames', 'steps',
            'duration', 'task_success', 'loaded_lift', 'ever_grasped', 'episode_return',
            'first_grasp', 'first_correct', 'first_grasp_error', 'best_grasp_error', 'checkpoint_steps', 'ever_confirmed', 'ever_goal_match', 'actual_grasp_nodes',
            'max_success_hold', 'min_goal_distance', 'projection_steps',
        )
    } | {'directory':episode['directory'],'step_rewards': rewards, 'cumulative_rewards': cumulative, 'step_times':[float(row['t']) for row in rows]})

data = json.dumps(gallery, ensure_ascii=False, separators=(',', ':'))
plan=json.loads((OUT/'recording_input.json').read_text(encoding='utf8'))
scene_labels = {
    'dev_static_x075_fixed080_collision_v1': '静态',
    'dev_static_midshape_v1_x075_fixed080_collision_v1': '复杂静态',
    'dev_rigid_l1_nominal_x075_fixed080_collision_v1': '整体运动 L1',
    'dev_rigid_l1_midshape_v1_x075_fixed080_collision_v1': '复杂形状整体运动 L1',
    'dev_rigid_replay_shape_nominal_x075_fixed080_collision_v1': '普通形状整体回放',
    'dev_shape_nominal_current_x075_fixed080_collision_v1': '持续形变',
    'dev_combined_l1_nominal_x075_fixed080_collision_v1': '整体运动＋形变',
}
catalog=json.dumps([dict(s, label=scene_labels[s['name']]) for s in plan['scene_catalog']],ensure_ascii=False,separators=(',',':'))
import datetime as dt
report=json.loads((OUT/'summary.json').read_text(encoding='utf8'))
finished=dt.datetime.fromisoformat((report.get('evaluation_finished_at') or report['finished_at'])).astimezone(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
(OUT / 'gallery_data.json').write_text(json.dumps(gallery, ensure_ascii=False, indent=2), encoding='utf-8')
html = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>指定点2000万步模型 · 七场景各10回合测试</title>
<style>
:root{color-scheme:dark;--bg:#091321;--panel:#122238;--line:#2a4562;--muted:#aac0d8;--cyan:#57ddff;--orange:#ffad42;--green:#69f28e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf5ff;font:16px "Segoe UI","Microsoft YaHei",sans-serif}main{max-width:1840px;margin:auto;padding:24px}h1{margin:0 0 8px;font-size:28px}p{color:var(--muted);line-height:1.65}.meta{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}.pill{background:#182c44;border:1px solid var(--line);padding:8px 12px;border-radius:9px}.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0}button,select{font:inherit;color:inherit;background:#1b304b;border:1px solid #466181;border-radius:8px;padding:9px 13px;cursor:pointer}button:hover,select:hover{border-color:var(--cyan)}.players{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}.head{padding:11px 15px;display:flex;justify-content:space-between}.video{width:100%;display:block;aspect-ratio:4/3;background:#03080d;object-fit:contain}.success{color:#8af0ae}.failure{color:#ff9a9e}.pending{color:#ffd27d}input[type=range]{flex:1;min-width:220px;accent-color:var(--cyan)}#plot{width:100%;height:285px;background:#0c1929;border:1px solid var(--line);border-radius:10px}.chart-legend{display:flex;gap:20px;color:#d5e6f6}.legend-line{display:inline-block;width:22px;height:3px;vertical-align:middle;margin-right:7px}.ref{font:14px Consolas,monospace;background:#13253a;border:1px solid var(--line);padding:10px;border-radius:8px;overflow-wrap:anywhere}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;margin-top:20px;background:#101e30}th,td{text-align:left;border-bottom:1px solid #263c55;padding:10px;white-space:nowrap}th{color:#bdd5eb}.focus{position:fixed;inset:0;z-index:20;overflow:auto;background:#07101c;padding:16px}.focus .video{max-height:calc(100vh - 360px);object-fit:contain}body.focused{overflow:hidden}a{color:#9ad8ff}.sub{font-size:14px;color:#a9bfd4}.hidden{display:none!important}@media(max-width:950px){main{padding:12px}.players{grid-template-columns:1fr}.focus .video{max-height:52vh}}
</style></head><body><main>
<h1>指定点2000万步模型 · 七场景各10回合测试</h1>
<p>七个场景各测试10回合，共70回合、140段全局／腕部双视角视频。</p>
<p>使用2000万步检查点；动态场景难度1.0，每回合最长15秒，目标材料节点在回合开始时抽取并固定。原生1280×960、50fps，青色为当前辅助动作工作区，橙色为指定材料节点，绿色为±2邻域，粉色为实际夹持节点。下方曲线来自本回合真实逐步奖励。</p>
<p class="sub">测试完成时间：__FINISHED__（香港时间）。每场景固定种子20260820–20260829。</p><div class="meta" id="summary"></div>
<div class="table-wrap"><table><thead><tr><th>场景</th><th>完整成功</th><th>首次抓对</th></tr></thead><tbody id="scene-results"></tbody></table></div>
<section id="viewer">
<div class="bar"><label>场景 <select id="scene"></select></label><label>回合 <select id="episode"></select></label><label>视角 <select id="view"><option value="both">全局 + 腕部</option><option value="global">仅全局</option><option value="wrist">仅腕部</option></select></label><button id="expand">大画面</button></div>
<div class="players"><div class="panel" id="global-panel"><div class="head"><b>全局相机</b><span id="global-outcome"></span></div><video id="global" class="video" controls preload="auto" playsinline></video></div><div class="panel" id="wrist-panel"><div class="head"><b>腕部相机</b><span id="wrist-outcome"></span></div><video id="wrist" class="video" controls preload="auto" playsinline></video></div></div>
<div class="bar"><button id="play">同步播放</button><button id="pause">暂停</button><button id="restart">从头播放</button><label>速度 <select id="rate"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label><input id="seek" type="range" min="0" max="15" step=".02" value="0" aria-label="视频和奖励曲线同步进度"><output id="clock">0.00 s</output></div>
<div class="bar"><div id="reference" class="ref"></div><button id="copy">复制当前定位</button><span id="copy-status" aria-live="polite"></span></div>
<h2>所选回合的奖励曲线</h2><div class="bar"><label for="reward-mode">显示 <select id="reward-mode"><option value="cumulative" selected>累计奖励</option><option value="step">单步奖励</option></select></label><span id="reward-description" class="sub">当前回合内逐步累加的奖励</span><span class="sub">一次只显示一种奖励；竖线随视频播放</span></div><canvas id="plot" aria-label="当前回合累计奖励曲线"></canvas>
<p id="detail" class="sub"></p></section>
<div class="table-wrap"><table><thead><tr><th>seed</th><th>场景</th><th>目标节点</th><th>结果／首次抓取</th><th>承载抬升</th><th>曾抓住</th><th>确认夹持</th><th>episode return</th><th>步数</th><th>记录</th></tr></thead><tbody id="rows"></tbody></table></div>
<p class="sub">视频规格：1280×960、50 fps。逐步奖励来自当前回合，累计奖励为这些逐步奖励的前缀和。<a href="recording_plan.json">检查点与场景来源</a> · <a href="episodes.json">回合详情</a> · <a href="gallery_data.json">曲线数据</a></p>
</main><script>
const E=window.E=__DATA__, $=id=>document.getElementById(id), vids=[$('global'),$('wrist')];let current=E[0],scrubbing=false,resumeAfterSeek=false,raf=0,seekGeneration=0;
const outcome=e=>`${e.task_success?'成功':'失败'} · ${e.first_grasp===null?'未抓到':(e.first_correct?'首次抓对':'首次抓错')}`;
const SCENES=__SCENES__;
SCENES.forEach(s=>{let o=document.createElement('option');o.value=s.name;o.textContent=s.label;$('scene').append(o)});
function refreshEpisodes(){let scene=$('scene').value;$('episode').innerHTML='';E.forEach((e,i)=>{if(e.scene!==scene)return;let o=document.createElement('option');o.value=i;o.textContent=`seed ${e.seed} · ${outcome(e)} · 目标 ${e.goal_node}`;$('episode').append(o)});}
refreshEpisodes();
$('scene').onchange=()=>{refreshEpisodes();loadEpisode()};
$('summary').innerHTML=`<span class="pill">检查点 ${E[0].checkpoint_steps.toLocaleString()} 步</span><span class="pill">7场景 × 10回合</span><span class="pill">首次抓对 ${E.filter(e=>e.first_correct).length}/${E.length}</span><span class="pill">完整成功 ${E.filter(e=>e.task_success).length}/${E.length}</span>`;
$('scene-results').innerHTML=SCENES.map(s=>{let es=E.filter(e=>e.scene===s.name);return `<tr><td>${s.label}</td><td>${es.filter(e=>e.task_success).length}/${es.length}（${(100*es.filter(e=>e.task_success).length/es.length).toFixed(0)}%）</td><td>${es.filter(e=>e.first_correct).length}/${es.length}</td></tr>`}).join('');
function active(){let v=$('view').value;return vids.filter(x=>v==='both'||x.id===v)}
function showControls(){vids.forEach(v=>v.controls=!scrubbing&&(v.paused||v.ended))}
function markerClass(ok){return ok?'success':'failure'}
function loadEpisode(){seekGeneration++;pendingSeek=null;seekActive=false;if(seekTimer)clearTimeout(seekTimer);vids.forEach(v=>v.pause());current=E[Number($('episode').value)];scrubbing=false;resumeAfterSeek=false;
 vids.forEach(v=>{v.src=`${current.directory}/${v.id}_annotated.mp4`;v.poster=`${current.directory}/${v.id}_annotated_poster.png`;v.playbackRate=Number($('rate').value);v.load()});
 for(const id of ['global-outcome','wrist-outcome']){$(id).textContent=outcome(current);$(id).className=markerClass(current.task_success)}
 $('detail').textContent=`首次抓点 ${current.first_grasp===null?"未抓住":current.first_grasp}；首次节点误差 ${current.first_grasp_error??'—'}，本回合最佳节点误差 ${current.best_grasp_error??'—'}；目标 ${current.goal_node} ±${current.goal_tolerance}；实际抓取节点 ${current.actual_grasp_nodes.length?current.actual_grasp_nodes.join(', '):'无'}；TCP 到目标最近 ${Number(current.min_goal_distance*1000).toFixed(1)} mm；episode return ${Number(current.episode_return).toFixed(5)}。`;
 $('rows').innerHTML=E.filter(e=>e.scene===$('scene').value).map(e=>`<tr><td>${e.seed}</td><td>${SCENES.find(s=>s.name===e.scene).label}</td><td>${e.goal_node} ±${e.goal_tolerance}</td><td class="${markerClass(e.task_success)}">${outcome(e)}</td><td>${e.loaded_lift?'是':'否'}</td><td>${e.ever_grasped?'是':'否'}</td><td>${e.ever_confirmed?'是':'否'}</td><td>${Number(e.episode_return).toFixed(4)}</td><td>${e.steps}</td><td><a href="${e.directory}/result.json">结果</a> · <a href="${e.directory}/trace.json">时序</a></td></tr>`).join('');
 $('seek').value=0;$('seek').max=current.duration+.02;$('clock').textContent='0.00 s';updateReference(0);showControls();drawChart(0)}
function outcomeLabel(){return `${current.first_grasp===null?'未抓到':(current.first_correct?'首次抓对':'首次抓错')}`}
function updateReference(t){$('reference').textContent=`targetnode_e7_scratch20m_eval7x10_20261105 | ${current.scene} | seed ${current.seed} | goal ${current.goal_node} | t=${Number(t).toFixed(2)}s`}
let pendingSeek=null,seekTimer=null,lastSeekAt=0,seekActive=false;
function pumpSeek(){if(seekActive)return;if(vids.some(v=>v.seeking)){seekTimer=setTimeout(pumpSeek,30);return;}if(pendingSeek===null){if(!scrubbing&&resumeAfterSeek){resumeAfterSeek=false;play()}return;}let wait=80-(performance.now()-lastSeekAt);if(wait>0){seekTimer=setTimeout(pumpSeek,wait);return;}let t=pendingSeek;pendingSeek=null;seekActive=true;lastSeekAt=performance.now();let generation=seekGeneration;let jobs=vids.filter(v=>Number.isFinite(v.duration)&&v.readyState>0).map(v=>new Promise(resolve=>{let target=Math.min(Math.max(0,t),Math.max(0,v.duration-.02));if(Math.abs(v.currentTime-target)<.015)return resolve();v.addEventListener('seeked',resolve,{once:true});v.currentTime=target}));Promise.all(jobs).then(()=>{if(generation!==seekGeneration)return;seekActive=false;let settled=active()[0]?.currentTime??t;updateReference(settled);drawChart(settled);$('seek').value=settled;$('clock').textContent=`${settled.toFixed(2)} s`;pumpSeek()})}
function syncTo(t){pendingSeek=t;if(seekTimer)clearTimeout(seekTimer);pumpSeek();updateReference(t);drawChart(t)}
async function play(){await Promise.allSettled(active().filter(v=>!v.ended).map(v=>v.play()));showControls()}
function pause(){vids.forEach(v=>v.pause());showControls()}
function seekStart(){if(scrubbing)return;scrubbing=true;resumeAfterSeek=active().some(v=>!v.paused&&!v.ended);pause();showControls()}
function seekInput(){let t=Number($('seek').value);syncTo(t);$('clock').textContent=`${t.toFixed(2)} s`}
function seekEnd(){scrubbing=false;pumpSeek();showControls()}
vids.forEach(v=>{v.addEventListener('timeupdate',()=>{if(scrubbing)return;let t=v.currentTime;if(v===vids[0]||active().includes(v)){let other=vids.find(x=>x!==v);if(other.readyState>0&&!other.seeking&&Math.abs(other.currentTime-t)>.09){try{other.currentTime=Math.min(t,Math.max(0,other.duration-.02))}catch{}}$('seek').value=t;$('clock').textContent=`${t.toFixed(2)} s`;updateReference(t);drawChart(t)}});['play','pause','ended'].forEach(ev=>v.addEventListener(ev,showControls))});
$('play').onclick=play;$('pause').onclick=()=>{resumeAfterSeek=false;pause()};$('restart').onclick=()=>{pause();syncTo(0);play()};$('episode').onchange=loadEpisode;$('view').onchange=()=>{pause();$('global-panel').classList.toggle('hidden',$('view').value==='wrist');$('wrist-panel').classList.toggle('hidden',$('view').value==='global');drawChart(vids[0].currentTime||0)};
$('rate').onchange=()=>vids.forEach(v=>v.playbackRate=Number($('rate').value));$('seek').addEventListener('pointerdown',seekStart);$('seek').addEventListener('input',seekInput);['pointerup','pointercancel','change','blur'].forEach(ev=>$('seek').addEventListener(ev,seekEnd));
function drawChart(time){
 let c=$('plot'),r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1,w=Math.max(320,r.width),h=285;
 c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);let x=c.getContext('2d');x.setTransform(dpr,0,0,dpr,0,0);x.clearRect(0,0,w,h);x.fillStyle='#0c1929';x.fillRect(0,0,w,h);
 let cumulative=$('reward-mode').value==='cumulative',series=cumulative?current.cumulative_rewards:current.step_rewards,label=cumulative?'累计奖励':'单步奖励',color=cumulative?'#57ddff':'#ffad42',n=series.length,L=70,R=w-25,T=28,B=h-42,pw=R-L,ph=B-T;
 c.dataset.rewardMode=cumulative?'cumulative':'step';c.dataset.seriesCount='1';c.setAttribute('aria-label',`当前回合${label}曲线`);$('reward-description').textContent=cumulative?'当前回合内逐步累加的奖励':'每个环境步实际得到的奖励';
 let lo=Math.min(0,...series),hi=Math.max(0,...series);if(lo===hi){lo-=1;hi+=1}let pad=(hi-lo)*.08;lo-=pad;hi+=pad;
 const xx=step=>L+Math.max(0,Math.min(n,step))/n*pw,yy=value=>B-(value-lo)/(hi-lo)*ph;
 x.font='12px Segoe UI';x.strokeStyle='#243b55';x.fillStyle='#aac0d8';x.lineWidth=1;
 for(let i=0;i<=4;i++){let py=T+ph*i/4;x.beginPath();x.moveTo(L,py);x.lineTo(R,py);x.stroke();x.fillText((hi-(hi-lo)*i/4).toFixed(cumulative?1:2),5,py+4)}
 x.strokeStyle=color;x.lineWidth=2;x.beginPath();if(cumulative)x.moveTo(xx(0),yy(0));
 series.forEach((v,i)=>{let px=xx(i+1),py=yy(v);if(i===0&&!cumulative)x.moveTo(px,py);else x.lineTo(px,py)});x.stroke();
 x.fillStyle=color;x.fillText(label,L,T-9);x.fillStyle='#aac0d8';x.fillText('0',L-2,h-13);x.fillText(String(n),R-22,h-13);x.fillText('环境步（50 Hz）',w/2-48,h-8);
 let lowStep=0,highStep=current.step_times.length;while(lowStep<highStep){let mid=Math.floor((lowStep+highStep)/2);if(current.step_times[mid]<=time+1e-6)lowStep=mid+1;else highStep=mid;}let step=lowStep,value=step===0?0:series[step-1],px=xx(step);
 x.strokeStyle='#f0f6ff';x.lineWidth=1;x.setLineDash([5,4]);x.beginPath();x.moveTo(px,T);x.lineTo(px,B);x.stroke();x.setLineDash([]);x.fillStyle='#f0f6ff';x.fillText(`step ${step} · ${label}=${Number(value).toFixed(3)}`,Math.min(Math.max(px+8,L+4),R-235),T+14)
}
$('reward-mode').onchange=()=>drawChart(active()[0]?.currentTime||0);
$('expand').onclick=()=>{let on=$('viewer').classList.toggle('focus');document.body.classList.toggle('focused',on);$('expand').textContent=on?'退出大画面':'大画面'};document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('viewer').classList.contains('focus'))$('expand').click()});
$('copy').onclick=async()=>{let s=$('reference').textContent;try{await navigator.clipboard.writeText(s)}catch{let t=document.createElement('textarea');t.value=s;document.body.append(t);t.select();document.execCommand('copy');t.remove()}$('copy-status').textContent='已复制'};
window.addEventListener('resize',()=>drawChart(vids[0].currentTime||0));loadEpisode();
</script></body></html>'''.replace('__DATA__', data).replace('__SCENES__',catalog).replace('__FINISHED__',finished)
steps=episodes[0]['checkpoint_steps']
html=html.replace('2000万步',f'{steps//10000}万步').replace('targetnode_e7_scratch20m_eval7x10_20261105',OUT.parent.name+'/'+OUT.name)
if os.environ.get('STATIC_POINT_SCAN_GALLERY') == '1':
    html=html.replace('七场景各10回合测试','静态逐点测试示例')
    html=html.replace('七个场景各测试10回合，共70回合、140段全局／腕部双视角视频。',
                      f'静态逐点测试选取{len(episodes)}回合，共{2*len(episodes)}段全局／腕部视频。')
    html=html.replace('7场景 × 10回合','静态逐点示例')
    html=html.replace('动态场景难度1.0，每回合最长15秒','静态场景难度0，每回合最长15秒')
html=html.replace('下方曲线来自本回合真实逐步奖励。','多股夹持时，任一已确认股命中目标±2即满足抓对条件。下方曲线来自本回合真实逐步奖励。')
(OUT / 'index.html').write_text(html, encoding='utf-8')
print(OUT / 'index.html')

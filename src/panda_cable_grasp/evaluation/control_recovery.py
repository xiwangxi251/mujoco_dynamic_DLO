"""Recovery CSV/summary and playback annotations shared by train/evaluate."""
import csv
import json
from pathlib import Path

from ..env.recovery import RECOVERY_FIELDS, RecoverySummary, recovery_fields


class RecoveryReportWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory/'control_recovery_episodes.csv'
        self.summary = RecoverySummary()
        self.episodes = 0
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists:
            with self.path.open(encoding='utf-8', newline='') as stream:
                for row in csv.DictReader(stream):
                    self.summary.add(row, int(row['success']))
                    self.episodes = max(self.episodes, int(row['episode']))
        self.stream = self.path.open('a', encoding='utf-8', newline='')
        self.writer = csv.DictWriter(self.stream,
            fieldnames=('episode', 'timesteps', 'scenario_name', 'success', *RECOVERY_FIELDS))
        if not exists:
            self.writer.writeheader()
            self.stream.flush()

    def observe(self, info, success, *, timesteps=0):
        self.episodes += 1
        self.summary.add(info, bool(success))
        self.writer.writerow(dict(episode=self.episodes, timesteps=timesteps,
            scenario_name=info.get('scenario_name'), success=int(success), **recovery_fields(info)))
        self.stream.flush()
        result = self.summary.result()
        path = self.directory/'control_recovery_summary.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
        return result

    def close(self):
        self.stream.close()


def annotate_recovery(frame, info, now):
    """Annotate only pixels; raw simulator states and rewards are unchanged."""
    import cv2
    result = frame.copy()
    events = json.loads(info.get('control_recovery_events_json', '[]'))
    active = [e['kind'] for e in events if e['start_s']-1e-8 <= now <= e['end_s']+1e-8]
    label = ('RECOVERY: '+', '.join(sorted(set(active)))) if active else 'NORMAL CONTROL'
    cv2.putText(result, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (255, 80, 30) if active else (30, 220, 80), 1, cv2.LINE_AA)
    return result


def write_recovery_page(directory, episodes):
    """A local paired-video page with event intervals on the shared timeline."""
    payload = json.dumps(episodes, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    page = '''<!doctype html><meta charset="utf-8"><title>Control recovery recordings</title>
<style>body{background:#171c24;color:#eee;font:16px system-ui;margin:24px}video{width:48%}
input{width:96%}pre{white-space:pre-wrap}#status{color:#ffb15e}</style>
<h1>Control recovery / 兜底记录</h1><p>成功判定保持任务原定义；兜底回合单独统计。</p>
<select id="episode"></select><button id="play">播放 / 暂停</button>
<p id="result"></p><video id="global" muted></video><video id="wrist" muted></video>
<input id="time" type="range" min="0" max="1" step=".002" value="0">
<p id="status"></p><pre id="events"></pre>
<a href="control_recovery_summary.json">分组成功率与汇总</a>
<script id="data" type="application/json">PAYLOAD</script><script>
const rows=JSON.parse(document.getElementById('data').textContent);
const pick=document.getElementById('episode'),g=document.getElementById('global'),
w=document.getElementById('wrist'),slider=document.getElementById('time');let row,events;
rows.forEach((r,i)=>{const o=document.createElement('option');o.value=i;
o.textContent='Episode '+r.episode+' | '+r.scenario_name;pick.appendChild(o)});
function show(){row=rows[Number(pick.value)];if(!row)return;g.pause();w.pause();
g.src=row.global_video;w.src=row.wrist_video;events=JSON.parse(row.control_recovery_events_json);
document.getElementById('result').textContent='success='+row.success+' | recovery='+row.control_recovery_used;
document.getElementById('events').textContent=events.map(e=>e.start_s.toFixed(3)+'–'+e.end_s.toFixed(3)+' s | '+e.kind+' | '+e.reason+' | max residual='+e.max_table_residual_m_s+' m/s').join('\\n')||'无兜底事件';}
pick.onchange=show;document.getElementById('play').onclick=()=>{if(g.paused){g.play();w.play()}else{g.pause();w.pause()}};
g.onloadedmetadata=()=>{slider.max=g.duration};slider.oninput=()=>{g.currentTime=Number(slider.value);w.currentTime=g.currentTime};
g.ontimeupdate=()=>{slider.value=g.currentTime;if(Math.abs(w.currentTime-g.currentTime)>.06)w.currentTime=g.currentTime;
const ft=row.frame_times_s||[],x=g.currentTime*(row.video_fps||25),i=Math.min(Math.floor(x),ft.length-1);
const t=ft.length?(ft[i]+(ft[Math.min(i+1,ft.length-1)]-ft[i])*(x-i)):g.currentTime;
const active=events.filter(e=>e.start_s<=t&&t<=e.end_s);
document.getElementById('status').textContent='simulation t='+t.toFixed(3)+' s | '+(active.map(e=>e.kind).join(', ')||'正常控制')};
g.onended=()=>w.pause();show();</script>'''.replace('PAYLOAD', payload)
    (Path(directory)/'control_recovery.html').write_text(page, encoding='utf-8')

"""Save the baseline/final rates and seven separate training success panels."""
import datetime as dt
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

root=Path(sys.argv[1])
read=lambda p:json.loads(p.read_text())
baseline=read(root/'baseline/summary.json')
final=read(root/'final_eval/summary.json')
catalog=read(root/'reference_recording_input.json')['scene_catalog']
labels=['静态','复杂静态','整体运动 L1','复杂形状整体运动 L1','普通形状整体回放','持续形变','整体运动＋形变']
rows=[json.loads(line) for line in (root/'train/target_selection_episodes.jsonl').read_text().splitlines() if line.strip()]
font=FontProperties(fname=str(root/'inputs/font.ttc'))
fig,axes=plt.subplots(4,2,figsize=(13,13),sharex=True,sharey=True)
for ax,scene,label in zip(axes.flat,catalog,labels):
    selected=[r for r in rows if r['scene']==scene['name']]
    if selected:
        values=np.array([r['success'] for r in selected],dtype=float)
        cumulative=np.r_[0.,np.cumsum(values)]
        ends=np.arange(1,len(values)+1);starts=np.maximum(0,ends-100)
        rate=(cumulative[ends]-cumulative[starts])/(ends-starts)*100
        ax.plot([r['timesteps']/1e6 for r in selected],rate,lw=1.2)
    ax.set_title(label,fontproperties=font)
    ax.set_ylim(0,100);ax.set_xlim(20,25);ax.grid(alpha=.25)
    ax.set_ylabel('Success (%)');ax.set_xlabel('Total training steps (million)')
axes.flat[-1].axis('off')
fig.suptitle('续训成功率：每场景最近100个已完成回合',fontproperties=font,fontsize=16)
fig.tight_layout();fig.savefig(root/'training_success_by_scene.png',dpi=150);plt.close(fig)
stamp=lambda x:dt.datetime.fromisoformat(x).astimezone(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
comparison=[]
for scene,label in zip(catalog,labels):
    s=scene['name'];a=baseline['scenes'][s];b=final['scenes'][s]
    comparison.append(dict(scene=s,label=label,baseline=a,final=b))
(root/'comparison.json').write_text(json.dumps(dict(baseline_time=baseline['evaluation_finished_at'],final_time=final['evaluation_finished_at'],scoring_version='any_confirmed_strand_v1',scenes=comparison),indent=2,ensure_ascii=False))
table=''.join(f"<tr><td>{r['label']}</td><td>{r['baseline']['successes']}/10（{r['baseline']['success_percent']:.0f}%）</td><td>{r['final']['successes']}/10（{r['final']['success_percent']:.0f}%）</td></tr>" for r in comparison)
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>指定点模型 · 动态课程续训</title>
<style>body{{background:#0b1524;color:#e3edf8;font:17px system-ui;max-width:1200px;margin:32px auto;padding:0 24px}}a{{color:#69dfff}}table{{border-collapse:collapse;width:100%;margin:24px 0}}td,th{{padding:14px;border-bottom:1px solid #34445b;text-align:left}}img{{width:100%;background:white}}p{{line-height:1.7}}</style>
<h1>指定点模型 · 动态课程续训</h1><p>2000万步模型续训500万步；多股夹持中任一已确认股命中目标±2。基线与最终测试均为7场景各10回合，种子20260820～20260829。</p>
<p>基线完成：{stamp(baseline['evaluation_finished_at'])}；最终测试完成：{stamp(final['evaluation_finished_at'])}（香港时间）。</p>
<p><a href="final_eval/">打开最终全部70回合、140段视频</a>　<a href="comparison.json">结果数据</a>　<a href="run_manifest.json">运行配置</a></p>
<table><tr><th>场景</th><th>2000万步基线</th><th>2500万步最终测试</th></tr>{table}</table>
<h2>各场景训练成功率</h2><img src="training_success_by_scene.png" alt="七个场景分别绘制的训练成功率曲线">
<p>前300万步：单项动态强度1/3、2/3、1，各100万步。后200万步：加入组合动态，强度依次1/3、2/3、1，分别100万、50万、50万步。静态场景占20%。阶段在完整PPO采样批次边界切换。</p></html>'''
(root/'index.html').write_text(html)
(root/'README.md').write_text('指定点动态课程续训完成。\n\n'+f"基线：{stamp(baseline['evaluation_finished_at'])}；最终测试：{stamp(final['evaluation_finished_at'])}（香港时间）。\n\n"+'\n'.join(f"- {r['label']}：基线{r['baseline']['successes']}/10，最终{r['final']['successes']}/10。" for r in comparison)+'\n')

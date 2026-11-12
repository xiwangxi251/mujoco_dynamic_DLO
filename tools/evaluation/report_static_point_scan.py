"""Figures and paired initial-state summaries for the static point sweep."""
import csv
import datetime as dt
import html
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(sys.argv[1])
SOURCE = Path(__file__).resolve().parents[2]
read = lambda name: json.loads((ROOT/name).read_text(encoding='utf8'))
config = read('recording_input.json')
rows = read('episodes.json')
layouts = read('layouts.json')
selected = read('video_selection.json')
scenes = [s['name'] for s in config['scene_catalog']]
labels = {s['name']:s['short_label'] for s in config['scene_catalog']}
font = FontProperties(fname=config['font_file'])
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False})
finish = max(r['recorded_at'] for r in rows)
stamp = dt.datetime.fromisoformat(finish).astimezone(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
metrics = {}
flat = []
palette = ['#dce1e7','#aeb9c8','#e8844b','#e5c451','#359e73']


def category(row):
    if row['task_success']:return 4
    if row['ever_goal_match']:return 3
    if row['ever_confirmed']:return 2
    return 1


def rates(group):
    n=len(group)
    first=sum(r['first_correct'] for r in group)
    ever=sum(r['ever_goal_match'] for r in group)
    success=sum(r['task_success'] for r in group)
    return dict(episodes=n,first_correct=first,ever_goal_match=ever,success=success,
                first_rate=first/n,ever_rate=ever/n,success_rate=success/n,
                success_given_target_hold=success/ever if ever else None)


for scene in scenes:
    group=[r for r in rows if r['scene']==scene]
    subset=[a for a in layouts if a['scene']==scene]
    n_nodes=subset[0]['node_count']
    assert len(group)==sum(len(a['candidates']) for a in subset)
    matrix=np.zeros((len(subset),n_nodes))
    node_rates=[]
    for i,layout in enumerate(subset):
        for row in [r for r in group if r['seed']==layout['seed']]:
            assert row['initial_state_sha256']==layout['initial_state_sha256']
            matrix[i,row['goal_node']]=category(row)
            flat.append(dict(**layout['features'][str(row['goal_node'])],
                first_correct=int(row['first_correct']),ever_goal_match=int(row['ever_goal_match']),
                success=int(row['task_success']),category=category(row),duration=row['duration'],
                first_grasp_nodes=row['first_grasp_nodes'],actual_grasp_nodes=row['actual_grasp_nodes'],
                termination_reason=row.get('termination_reason'),directory=row['directory']))
    for node in range(n_nodes):
        cases=[r for r in group if r['goal_node']==node]
        node_rates.append(dict(node=node,**rates(cases)) if cases else dict(node=node,episodes=0))
    metrics[scene]=dict(label=labels[scene],**rates(group),by_node=node_rates,
                       per_initial_state=[dict(seed=a['seed'],**rates([r for r in group if r['seed']==a['seed']])) for a in subset])
    fig,ax=plt.subplots(figsize=(13,4.5))
    ax.imshow(matrix,cmap=ListedColormap(palette),vmin=-.5,vmax=4.5,aspect='auto',interpolation='nearest')
    ax.set_yticks(range(len(subset)),[str(a['seed']) for a in subset])
    ax.set_xticks(range(0,n_nodes,2))
    ax.set_xlabel('目标材料节点',fontproperties=font)
    ax.set_ylabel('固定初态种子',fontproperties=font)
    ax.set_title(labels[scene]+' · 同初态逐点测试',fontproperties=font,fontsize=15,loc='left')
    from matplotlib.patches import Patch
    handles=[Patch(color=color,label=name) for color,name in zip(palette,['初始工作区外','未确认夹持','仅夹到其他点','曾抓对、完整任务失败','完整成功'])]
    ax.legend(handles=handles,prop=font,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False)
    fig.tight_layout();fig.savefig(ROOT/(scene+'_heatmap.png'),dpi=150,bbox_inches='tight');plt.close(fig)
    fig,(ax,count_ax)=plt.subplots(2,1,figsize=(12,5.4),sharex=True,gridspec_kw={'height_ratios':[3,1]})
    for key,name,color in [('first_rate','首次抓对','#3977b8'),('ever_rate','曾抓对','#d68a2e'),('success_rate','完整成功','#268667')]:
        ax.plot([r['node']/(n_nodes-1) for r in node_rates],
                [100*r[key] if r['episodes'] else np.nan for r in node_rates],label=name,color=color,marker='.',lw=1.4)
    ax.set_ylim(0,103);ax.set_ylabel('比例（%）',fontproperties=font);ax.grid(alpha=.2)
    ax.legend(prop=font);ax.set_title(labels[scene]+' · 沿线缆位置的成功率',fontproperties=font,loc='left')
    count_ax.bar([r['node']/(n_nodes-1) for r in node_rates],[r['episodes'] for r in node_rates],width=.8/(n_nodes-1),color='#899caf')
    count_ax.set_xlabel('归一化材料位置 u（0和1分别对应两端）',fontproperties=font)
    count_ax.set_ylabel('测试初态数',fontproperties=font);count_ax.set_yticks([0,5,10])
    fig.tight_layout();fig.savefig(ROOT/(scene+'_position_rates.png'),dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(15,6))
    for ax,layout in zip(axes.flat,subset):
        xyz=np.array(layout['cable_xyz'])
        ax.plot(xyz[:,0],xyz[:,1],color='#bac2cc',lw=1.2)
        cases=sorted([r for r in group if r['seed']==layout['seed']],key=lambda r:r['goal_node'])
        points=np.array([xyz[r['goal_node']] for r in cases])
        ax.scatter(points[:,0],points[:,1],c=[palette[category(r)] for r in cases],s=24,zorder=3)
        for node in (0,len(xyz)-1):ax.annotate(str(node),xyz[node,:2],fontsize=8)
        ax.set_title(str(layout['seed']),fontsize=10);ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.15);ax.tick_params(labelsize=8)
    fig.suptitle(labels[scene]+' · 初始空间位置与最终结果',fontproperties=font,fontsize=15)
    fig.supxlabel('World X (m)');fig.supylabel('World Y (m)')
    fig.tight_layout();fig.savefig(ROOT/(scene+'_spatial.png'),dpi=140);plt.close(fig)

features=['initial_tcp_distance_m','curvature_per_m','nonlocal_clearance_m','tangent_yaw_deg']
feature_labels=['初始TCP距离（m）','局部曲率（1/m）','非邻接线段中心线距离（m）','初始切线方位角（°）']
feature_stats={}
fig,axes=plt.subplots(2,4,figsize=(14,7))
for line,scene in enumerate(scenes):
    group=[r for r in flat if r['scene']==scene]
    feature_stats[scene]={}
    for ax,key,label in zip(axes[line],features,feature_labels):
        valid=[r for r in group if r[key] is not None]
        edges=np.unique(np.quantile([r[key] for r in valid],np.linspace(0,1,5)))
        bins=[]
        for i,(low,high) in enumerate(zip(edges[:-1],edges[1:])):
            cases=[r for r in valid if low<=r[key] and (r[key]<high or i==len(edges)-2)]
            if cases:
                success=sum(r['success'] for r in cases);n=len(cases)
                bins.append(dict(low=float(low),high=float(high),n=n,success=success,rate=success/n))
        feature_stats[scene][key]=bins
        for i,cell in enumerate(bins):
            ax.bar(i,100*cell['rate'],color='#5489a5')
            ax.text(i,100*cell['rate']+2,f"n={cell['n']}",ha='center',fontsize=8)
        ax.set_xticks(range(len(bins)),[f"{b['low']:.2g}–{b['high']:.2g}" for b in bins],rotation=25,fontsize=8)
        ax.set_ylim(0,110);ax.set_title(label,fontproperties=font,fontsize=10)
        if key==features[0]:ax.set_ylabel(labels[scene]+'成功率（%）',fontproperties=font)
fig.suptitle('目标点几何特征分组与完整成功率',fontproperties=font,fontsize=15)
fig.tight_layout();fig.savefig(ROOT/'geometry_success_rates.png',dpi=160);plt.close(fig)

summary=dict(finished_at=finish,test_time_local=stamp,checkpoint_steps=25_000_000,
             checkpoint_sha256=config['checkpoint_sha256'],scoring_version='any_confirmed_strand_v1',
             episodes=len(rows),scenes=metrics,geometry_groups=feature_stats,video_episodes=len(selected['episodes']))
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
fields=list(flat[0])
with (ROOT/'point_results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(flat)
(ROOT/'point_results.json').write_text(json.dumps(flat,indent=2,ensure_ascii=False),encoding='utf8')

videos=ROOT/'videos';videos.mkdir(exist_ok=True)
video_rows=[dict(r,directory='../'+r['directory']) for r in selected['episodes']]
(videos/'episodes.json').write_text(json.dumps(video_rows,ensure_ascii=False),encoding='utf8')
(videos/'recording_input.json').write_text(json.dumps(config,ensure_ascii=False),encoding='utf8')
(videos/'summary.json').write_text(json.dumps(dict(finished_at=finish,evaluation_finished_at=finish)),encoding='utf8')
(videos/'recording_plan.json').write_text(json.dumps(config,ensure_ascii=False),encoding='utf8')
subprocess.run([sys.executable,str(SOURCE/'tools/recording/build_eval7x10_gallery.py')],check=True,
               env=dict(os.environ,VIDEO_RUN_OUT=str(videos),STATIC_POINT_SCAN_GALLERY='1'))

def percent(value):
    return '—' if value is None else f'{100*value:.1f}%'

table=''
sections=''
for scene in scenes:
    m=metrics[scene]
    table+=f"<tr><td>{labels[scene]}</td><td>{m['episodes']}</td><td>{m['first_correct']}（{percent(m['first_rate'])}）</td><td>{m['ever_goal_match']}（{percent(m['ever_rate'])}）</td><td>{m['success']}（{percent(m['success_rate'])}）</td><td>{percent(m['success_given_target_hold'])}</td></tr>"
    by_seed=''.join(f"<tr><td>{r['seed']}</td><td>{r['episodes']}</td><td>{r['first_correct']}</td><td>{r['ever_goal_match']}</td><td>{r['success']}</td><td>{percent(r['success_given_target_hold'])}</td></tr>" for r in m['per_initial_state'])
    sections+=f"<section><h2>{labels[scene]}</h2><img src='{scene}_heatmap.png'><img src='{scene}_position_rates.png'><details><summary>初始空间位置</summary><img src='{scene}_spatial.png'></details><details><summary>逐初态统计</summary><table><tr><th>种子</th><th>目标点数</th><th>首次抓对</th><th>曾抓对</th><th>完整成功</th><th>抓对后成功率</th></tr>{by_seed}</table></details></section>"
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>静态抓取点选择分析</title>
<style>body{{background:#0c1624;color:#e4edf8;font:16px system-ui;max-width:1250px;margin:32px auto;padding:0 24px}}p{{line-height:1.8}}a{{color:#70d9f1}}table{{width:100%;border-collapse:collapse;margin:24px 0}}td,th{{padding:12px;border-bottom:1px solid #33435a;text-align:left}}img{{width:100%;background:white;border-radius:8px;margin:12px 0}}section{{margin:40px 0}}summary{{cursor:pointer;padding:12px;background:#19293e}}details{{margin:12px 0}}</style>
<h1>静态抓取点选择分析</h1><p>测试完成时间为{stamp}（北京时间）。使用2500万步模型，静态和复杂静态各10个固定初态，种子20260820～20260829。每个初态遍历初始工作区内全部合法目标节点，共{len(rows)}回合。</p>
<p>每次恢复同一初态并指定一个目标节点，执行确定性策略，最长15秒。首次抓对采用第一次确认夹持的全部节点。曾抓对表示至少一股已确认夹持命中目标±2。完整成功还要求抬升条件连续保持0.8秒。</p>
<p><a href="videos/">查看同初态成功／失败点视频</a>　<a href="point_results.csv">下载逐点结果表</a>　<a href="summary.json">查看统计数据</a></p>
<table><tr><th>场景</th><th>回合数</th><th>首次抓对</th><th>曾抓对</th><th>完整成功</th><th>抓对后成功率</th></tr>{table}</table>
{sections}<h2>目标点几何特征</h2><p>距离、曲率、邻股间距和方向按各场景实际样本分位数分组，图中标注各组回合数。这些分组描述本次初态与目标点的共同分布。端点曲率留空，非邻接线段距离排除材料编号±5邻域。</p><img src="geometry_success_rates.png">
<p>视频对按每个初态中材料编号距离最近的成功点与失败点选择。全成功或全失败初态展示合法目标范围两端的回合。测试源代码与模型校验信息保存在<a href="manifest.json">运行记录</a>。</p></html>"""
(ROOT/'index.html').write_text(page,encoding='utf8')
print(json.dumps(dict(episodes=len(rows),scenes={k:rates([r for r in rows if r['scene']==k]) for k in scenes}),ensure_ascii=False))

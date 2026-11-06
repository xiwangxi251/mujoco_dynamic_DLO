"""Independent Windows collector; sync compact status and fetch the delivery."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

root=Path(sys.argv[1])
remote='/home/hxai/mujoco/outputs/'+root.name
flags=subprocess.CREATE_NO_WINDOW
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-p','60022','hxai@10.108.17.152']
scp=['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=10','-P','60022']
def write(name,value):
    path=root/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(path)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def notify(kind,message):
    script=Path(__file__).with_name('notify_target_dynamic.ps1')
    command=['powershell.exe','-NoProfile','-NonInteractive','-File',str(script),
             '-Title','152实验任务','-Message',message,
             '-AppId',os.environ.get('NIGHT_NOTIFICATION_APP_ID',r'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe')]
    result=subprocess.run(command,capture_output=True,text=True,timeout=30,creationflags=flags)
    write('notification_'+kind+'.json',dict(at=now(),kind=kind,submitted=result.returncode==0,
          stdout=result.stdout,stderr=result.stderr))
state=dict(status='running',started_at=now(),pid=os.getpid(),error=None,source_status=None,url=os.environ.get('NIGHT_URL','http://127.0.0.1:8826/'))
stale_notified=False
try:
    while True:
        state['heartbeat_at']=now()
        try:
            p=subprocess.run(ssh+['cat '+remote+'/pipeline_status.json'],capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=flags)
            if p.returncode:raise RuntimeError(p.stderr[-1000:])
            source=json.loads(p.stdout)
            state.update(source_status=source,error=None)
            write('pipeline_status.json',source)
            if source['status'] not in ('failed','complete') and (
                dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(source['heartbeat_at'])).total_seconds()>180:
                state['error']='Remote supervisor heartbeat is stale'
                if not stale_notified:
                    notify('stale','152监督进程心跳超时，请查看实验页面。'+state['url'])
                    stale_notified=True
            if source['status']=='failed':
                state.update(status='failed',error=source['error']);write('collector_status.json',state)
                notify('failed','152实验在'+source['stage']+'阶段停止，已有结果已保留。'+state['url'])
                break
            if source['status']=='complete' and source.get('mode')=='formal':
                state['status']='downloading';write('collector_status.json',state)
                subprocess.run(scp+['hxai@10.108.17.152:'+remote+'/delivery.tar.gz',str(root/'delivery.tar.gz')],check=True,timeout=1800,creationflags=flags)
                with tarfile.open(root/'delivery.tar.gz') as archive:
                    for member in archive.getmembers():
                        assert (root/member.name).resolve().is_relative_to(root.resolve())
                        assert member.isfile()
                    archive.extractall(root)
                files=json.loads((root/'delivery_files.json').read_text(encoding='utf8'))
                for name,digest in files.items():
                    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
                state.update(status='complete',finished_at=now(),verified_files=len(files),error=None)
                write('collector_status.json',state)
                notify('complete','152续训、最终测试和全部视频已完成并下载校验。'+state['url'])
                break
        except (subprocess.SubprocessError,OSError,ValueError,RuntimeError) as error:
            state['error']=str(error)
            previous=state.get('source_status')
            if previous and not stale_notified and (dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(previous['heartbeat_at'])).total_seconds()>180:
                notify('connection_lost','152状态同步中断，请查看实验页面。'+state['url'])
                stale_notified=True
        write('collector_status.json',state)
        if time.time()-dt.datetime.fromisoformat(state['started_at']).timestamp()>13*3600:
            raise RuntimeError('Collector exceeded the 13-hour delivery deadline')
        time.sleep(60)
except BaseException:
    state.update(status='failed',error=traceback.format_exc(),heartbeat_at=now());write('collector_status.json',state)
    try:notify('collector_failed','152结果收集出现故障，已有文件已保留。'+state['url'])
    except Exception:pass
    raise

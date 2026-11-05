"""Durable supervisor for all-case evaluation and native headless rendering."""
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

SOURCE = Path(__file__).resolve().parents[2]
BASE = SOURCE.parent.parent/'outputs/targetnode_e7_scratch20m_eval7x10_20261105'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'formal'
OUT = BASE if MODE == 'formal' else BASE/MODE
OUT.mkdir(parents=True, exist_ok=True)
PLANNED = 2 if MODE == 'smoke' else 70

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def birth(pid):
    return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19]

def save(x):
    p=OUT/'supervisor_status.tmp'
    p.write_text(json.dumps(x, indent=2), encoding='utf8')
    p.replace(OUT/'supervisor_status.json')

state=dict(run_id=BASE.name, mode=MODE, status='starting', stage='setup',
           supervisor_pid=os.getpid(), supervisor_birth=birth(os.getpid()),
           started_at=now(), heartbeat_at=now(), source_updated_at=now(), last_progress_at=now(),
           completed=0, planned=PLANNED, heartbeat_timeout_seconds=120,
           progress_timeout_seconds=1200, recovery_attempts=0, recovery_limit=2,
           error=None, exit_code=None, record_workers=2 if MODE=='smoke' else 6,
           render_workers=2 if MODE=='smoke' else 4, render_gpus=[3,5])
child=None
try:
    with (OUT/'launch.lock').open('x') as f:
        f.write(str(os.getpid()))
    save(state)
    env=dict(os.environ, VIDEO_RUN_OUT=str(OUT), PYTHONPYCACHEPREFIX=str(OUT/'cache'),
             MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MUJOCO_EGL_DEVICE_ID='3',
             VIDEO_FONT_FILE='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
             VIDEO_RECORD_WORKERS=str(state['record_workers']),
             VIDEO_RENDER_WORKERS=str(state['render_workers']), CUDA_VISIBLE_DEVICES='',
             OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    stages=[('failure_probe',[sys.executable,'-c','raise RuntimeError("intentional eval-video failure probe")'])] if MODE=='failure_probe' else [
        ('evaluation',[sys.executable,str(SOURCE/'tools/recording/record_eval7x10.py')]),
        ('render',[sys.executable,str(SOURCE/'tools/recording/render_eval7x10.py')])]
    began=time.monotonic()
    for stage,command in stages:
        state.update(stage=stage,status='starting',completed=0,last_progress_at=now())
        with (OUT/(stage+'.stdout.log')).open('ab') as stdout, (OUT/(stage+'.stderr.log')).open('ab') as stderr:
            child=subprocess.Popen(command,cwd=SOURCE,env=env,stdin=subprocess.DEVNULL,
                                   stdout=stdout,stderr=stderr,start_new_session=True)
            state.update(child_pid=child.pid,child_birth=birth(child.pid),child_pgid=child.pid,command=command)
            previous=None
            last_progress=last_resource=time.monotonic()
            while child.poll() is None:
                progress=[]
                filename='render_progress.json' if stage=='render' else 'progress.json'
                for p in sorted((OUT/'episodes').glob('*/*/'+filename)):
                    try:
                        j=json.loads(p.read_text())
                        progress.append([str(p.parent.relative_to(OUT/'episodes')),j['stage'],j.get('frames',j.get('steps',0))])
                    except (OSError,ValueError):
                        pass
                if repr(progress)!=previous:
                    state['last_progress_at']=now();last_progress=time.monotonic();previous=repr(progress)
                count_name='render_verification.json' if stage=='render' else 'result.json'
                state.update(status='running',completed=len(list((OUT/'episodes').glob('*/*/'+count_name))),
                             heartbeat_at=now(),source_updated_at=now(),progress=progress,load=os.getloadavg(),
                             memory={line.split(':')[0]:line.split(':')[1].strip()
                                     for line in Path('/proc/meminfo').read_text().splitlines()
                                     if line.startswith(('MemAvailable:','SwapFree:'))})
                if time.monotonic()-last_resource>=30:
                    state['gpu']=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total',
                                                 '--format=csv,noheader'],capture_output=True,text=True).stdout
                    last_resource=time.monotonic()
                save(state)
                if time.monotonic()-began>14400 or time.monotonic()-last_progress>1200:
                    os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30)
                    raise RuntimeError('Own evaluation stage exceeded its wall/progress budget; partial outputs preserved')
                time.sleep(5)
        if child.returncode:
            raise RuntimeError(stage+' exited '+str(child.returncode)+': '+
                               (OUT/(stage+'.stderr.log')).read_text()[-5000:])
        if stage=='evaluation':
            episodes=json.loads((OUT/'episodes.json').read_text())
            assert len(episodes)==PLANNED
            assert all(e['checkpoint_steps']==20000000 for e in episodes)
    episodes=json.loads((OUT/'episodes.json').read_text())
    scenes={}
    for e in episodes:
        scenes.setdefault(e['scene'],[]).append(e)
        folder=OUT/e['directory']
        assert (folder/'render_verification.json').exists()
    if MODE=='formal':
        assert len(scenes)==7 and all(len(v)==10 for v in scenes.values())
    report=dict(run_id=BASE.name,checkpoint_steps=20000000,episodes=len(episodes),videos=2*len(episodes),
                finished_at=now(),scenes={n:dict(episodes=len(v),successes=sum(e['task_success'] for e in v),
                success_percent=100*sum(e['task_success'] for e in v)/len(v),
                first_correct=sum(e['first_correct'] for e in v),missing=sum(e['first_grasp'] is None for e in v))
                for n,v in scenes.items()})
    (OUT/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    state.update(status='complete',stage='rendered',completed=PLANNED,heartbeat_at=now(),
                 source_updated_at=now(),last_progress_at=now(),exit_code=0,report=str(OUT/'summary.json'))
    save(state)
except BaseException:
    state.update(status='failed',error=traceback.format_exc(),exit_code=child.returncode if child else None,
                 heartbeat_at=now(),source_updated_at=now())
    save(state)
    raise

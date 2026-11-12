"""Persistent bounded supervisor for the exhaustive static target experiment."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import traceback

SOURCE=Path(__file__).resolve().parents[2]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False))
    temporary.replace(path)


def birth(pid):
    return Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]


def resources():
    memory={line.split(':')[0]:int(line.split()[1])*1024
            for line in Path('/proc/meminfo').read_text().splitlines()
            if line.startswith(('MemAvailable:','SwapFree:','SwapTotal:'))}
    return dict(at=now(),host=os.uname().nodename,cpus=os.cpu_count(),affinity_cpus=len(os.sched_getaffinity(0)),
                load=os.getloadavg(),memory=memory,disk_free=__import__('shutil').disk_usage(SOURCE).free,
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total',
                                             '--format=csv,noheader'],text=True))


class Supervisor:
    def __init__(self,root,probe=False):
        self.root=root
        self.status=root/('failure_probe_status.json' if probe else 'pipeline_status.json')
        manifest=read(root/'manifest.json')
        self.manifest=manifest
        self.state=dict(run_id=root.name,status='starting',stage='setup',mode='formal',
                        supervisor_pid=os.getpid(),supervisor_birth=birth(os.getpid()),
                        started_at=now(),heartbeat_at=now(),last_progress_at=now(),
                        heartbeat_timeout_seconds=180,progress_deadline_at=now(),
                        planned=0,completed=0,recovery_attempts=0,recovery_limit=2,
                        exit_code=None,error=None,health=resources(),report=str(root/'index.html'))
        self.child=None
        self.probe=probe
        self.deadline=time.time()+8*3600
        self.env=dict(os.environ,VIDEO_RUN_OUT=str(root),VIDEO_MODEL=manifest['checkpoint'],
                      VIDEO_INPUT_ROOT=manifest['input_root'],PYTHONPATH=str(SOURCE/'src'),
                      PYTHONPYCACHEPREFIX=str(root/'cache'),SCAN_WORKERS='16',
                      MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='0',
                      VIDEO_RENDER_GPUS='0,1',VIDEO_RENDER_WORKERS='4',CUDA_VISIBLE_DEVICES='',
                      VIDEO_FONT_FILE=manifest['font_file'],FFMPEG=manifest['ffmpeg'],FFPROBE=manifest['ffprobe'],
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        self.save()

    def save(self,**changes):
        self.state.update(changes,heartbeat_at=now())
        write(self.status,self.state)

    def progress(self,folder):
        return dict(results=len(list((folder/'episodes').glob('*/*/result.json'))),
                    rendered=len(list((folder/'episodes').glob('*/*/render_verification.json'))))

    def run(self,stage,command,folder,timeout,extra=None):
        folder.mkdir(parents=True,exist_ok=True)
        self.save(stage=stage,status='starting',last_progress_at=now())
        with (self.root/(stage+'.stdout.log')).open('ab') as out,(self.root/(stage+'.stderr.log')).open('ab') as err:
            self.child=subprocess.Popen(command,cwd=SOURCE,env=self.env | (extra or {}),
                                        stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
            self.save(child_pid=self.child.pid,child_birth=birth(self.child.pid),command=command)
            started=last_progress=last_resource=time.monotonic()
            previous=None
            while self.child.poll() is None:
                progress=self.progress(folder)
                if progress!=previous:
                    previous=progress
                    last_progress=time.monotonic()
                    self.state['last_progress_at']=now()
                if time.monotonic()-last_resource>=60:
                    health=resources()
                    self.state['health']=health
                    with (self.root/'resource_checks.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(stage=stage,**health))+'\n')
                    last_resource=time.monotonic()
                    if health['memory']['MemAvailable']<12*1024**3 or health['disk_free']<60*1024**3:
                        raise RuntimeError('Available memory or disk crossed the experiment resource floor')
                self.save(status='running',progress=progress,completed=progress['results'],
                          progress_deadline_at=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(
                              seconds=max(0,1800-time.monotonic()+last_progress))).isoformat())
                if time.time()>self.deadline or time.monotonic()-started>timeout or time.monotonic()-last_progress>1800:
                    raise RuntimeError('Experiment exceeded a bounded stage/progress deadline')
                time.sleep(10)
        if self.child.returncode:
            raise RuntimeError(stage+' exited '+str(self.child.returncode)+'\n'+(self.root/(stage+'.stderr.log')).read_text()[-3500:])
        self.save(exit_code=0,last_progress_at=now())

    def execute(self):
        if self.probe:
            self.run('intentional_failure',[sys.executable,'-c','raise RuntimeError("intentional static scan supervisor failure")'],self.root,30)
            raise AssertionError('Expected failure was not reported')
        with (self.root/'launch.lock').open('x') as lock:
            lock.write(str(os.getpid()))
        assert read(self.root/'failure_probe_status.json')['status']=='failed'
        tool=SOURCE/'tools/evaluation/static_point_scan.py'
        self.run('plan',[sys.executable,str(tool),'plan'],self.root,600)
        plan=read(self.root/'recording_input.json')
        self.save(planned=len(plan['jobs']))
        smoke=self.root/'smoke'
        smoke.mkdir()
        scenes=[s['name'] for s in plan['scene_catalog']]
        jobs=[next(j for j in plan['jobs'] if j[1]==scene and j[0]==plan['seeds'][0]) for scene in scenes]
        write(smoke/'recording_input.json',dict(plan,jobs=jobs))
        for i,scene in enumerate(scenes):
            self.run('smoke_'+str(i),[sys.executable,str(tool),'evaluate','--scene',scene],smoke,900,
                     dict(VIDEO_RUN_OUT=str(smoke),SCAN_WORKERS='2'))
        samples=read(smoke/'episodes.json')
        assert len(samples)==2
        write(smoke/'video_selection.json',dict(episodes=samples))
        self.run('smoke_render',[sys.executable,str(tool),'render'],smoke,900,dict(VIDEO_RUN_OUT=str(smoke)))
        assert read(smoke/'render_status.json')['videos']==4
        write(self.root/'startup_verified.json',dict(at=now(),episodes=2,videos=4,
              initial_state_matches=True,checkpoint_sha256=plan['checkpoint_sha256'],
              smoke_separate_from_formal=True))
        for i,scene in enumerate(scenes):
            self.run('static_simple' if i==0 else 'static_complex',
                     [sys.executable,str(tool),'evaluate','--scene',scene],self.root,3*3600)
        self.run('select_videos',[sys.executable,str(tool),'select'],self.root,120)
        self.run('report',[sys.executable,str(SOURCE/'tools/evaluation/report_static_point_scan.py'),str(self.root)],self.root,300)
        self.run('render',[sys.executable,str(tool),'render'],self.root,3600)
        files={}
        for path in self.root.rglob('*'):
            if not path.is_file():
                continue
            relative=path.relative_to(self.root)
            if relative.parts[0] in ('smoke','cache') or '.partial_' in path.name:
                continue
            if path.name in ('pipeline_status.json','delivery_files.json','source_snapshot.tar','manifest.json'):
                continue
            if path.suffix in ('.png','.json','.csv','.html','.mp4'):
                files[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
        files['manifest.json']=hashlib.sha256((self.root/'manifest.json').read_bytes()).hexdigest()
        write(self.root/'delivery_files.json',files)
        with tarfile.open(self.root/'delivery.tar.gz','w:gz',compresslevel=1) as archive:
            for name in files:
                archive.add(self.root/name,arcname=name)
            archive.add(self.root/'delivery_files.json',arcname='delivery_files.json')
        self.save(status='complete',stage='complete',completed=len(plan['jobs']),finished_at=now(),
                  exit_code=0,error=None,health=resources(),last_progress_at=now())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--failure-probe',action='store_true')
    args=parser.parse_args()
    supervisor=Supervisor(args.root,args.failure_probe)
    try:
        supervisor.execute()
    except BaseException:
        if supervisor.child is not None and supervisor.child.poll() is None:
            os.killpg(supervisor.child.pid,signal.SIGTERM)
            try:supervisor.child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(supervisor.child.pid,signal.SIGKILL)
        supervisor.save(status='failed',error=traceback.format_exc(),
                        exit_code=supervisor.child.returncode if supervisor.child else None,health=resources())
        raise

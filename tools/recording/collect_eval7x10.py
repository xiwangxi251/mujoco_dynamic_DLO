"""Collect completed native videos and build the local seven-scene gallery."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import time
import traceback
import psutil

ROOT=Path('C:/Users/27642/Desktop/mujoco')
OUT=ROOT/'outputs/targetnode_e7_scratch20m_eval7x10_20261105'
TOOLS=ROOT/'worktrees/targetnode-scratch20m-eval7x10-20261105/tools/recording'
REMOTE='/data1/hxai/mujoco/outputs/'+OUT.name
FAIL='--fail-probe' in sys.argv
RESUME='--resume' in sys.argv
STATUS=OUT/('local_failure_status.json' if FAIL else 'local_pipeline_status.json')
FLAGS=subprocess.CREATE_NO_WINDOW

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(4*1024*1024):
            h.update(block)
    return h.hexdigest()

def write(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8');tmp.replace(path)

state=dict(run_id=OUT.name,status='starting',stage='sync',supervisor_pid=os.getpid(),
           supervisor_birth=psutil.Process().create_time(),started_at=now(),heartbeat_at=now(),
           last_progress_at=now(),completed=0,planned=70,error=None,exit_code=None,
           recovery_attempts=0,recovery_limit=2,heartbeat_timeout_seconds=180,
           progress_timeout_seconds=1500,experiment_state='starting',sync_state='starting')

def save(**changes):
    state.update(changes,heartbeat_at=now());write(STATUS,state)

def remote(script,timeout=240):
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','10.108.17.151','python3 -'],
                     input=script,capture_output=True,text=True,encoding='utf8',
                     creationflags=FLAGS,timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stdout+'\n'+p.stderr)
    return p.stdout

def run_child(command,stage,timeout=1800):
    with (OUT/(stage+'.stdout.log')).open('ab') as stdout,(OUT/(stage+'.stderr.log')).open('ab') as stderr:
        child=subprocess.Popen(command,cwd=OUT,env=dict(os.environ,PYTHONPYCACHEPREFIX=str(OUT/'cache_local')),
                               stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=FLAGS)
        save(stage=stage,child_pid=child.pid,child_birth=psutil.Process(child.pid).create_time(),command=command)
        started=time.monotonic()
        while child.poll() is None:
            save()
            if time.monotonic()-started>timeout:
                child.terminate();child.wait(timeout=30);raise RuntimeError(stage+' exceeded its time budget')
            time.sleep(5)
        if child.returncode:
            save(exit_code=child.returncode)
            raise RuntimeError(stage+' exited '+str(child.returncode)+': '+(OUT/(stage+'.stderr.log')).read_text(errors='replace')[-4000:])

try:
    if RESUME:
        old=json.loads(STATUS.read_text(encoding='utf8'));assert old['status']=='failed'
        try:assert psutil.Process(old['supervisor_pid']).create_time()!=old['supervisor_birth']
        except psutil.NoSuchProcess:pass
        write(OUT/'local_failure_preserved.json',old);state['recovery_attempts']=old.get('recovery_attempts',0)+1
        assert state['recovery_attempts']<=state['recovery_limit']
    with (OUT/('local_failure.lock' if FAIL else ('local_resume1.lock' if RESUME else 'local_delivery.lock'))).open('x') as f:
        f.write(str(os.getpid()))
    save()
    if FAIL:
        run_child([sys.executable,'-c','raise RuntimeError("intentional collection failure probe")'],'failure_probe',30)
    else:
        faults=0
        previous=None
        while True:
            try:
                source=json.loads(remote("import pathlib;print(pathlib.Path("+repr(REMOTE+'/supervisor_status.json')+").read_text())",40))
                faults=0
            except Exception:
                faults+=1
                save(sync_state='error',sync_error=traceback.format_exc(),experiment_state='unconfirmed')
                if faults>=3:
                    raise
                time.sleep(20)
                continue
            fingerprint=(source['stage'],source['completed'],source['last_progress_at'])
            if fingerprint!=previous:
                state['last_progress_at']=now();previous=fingerprint
            save(status='running',stage=source['stage'],completed=source['completed'],source_status=source,
                 source_updated_at=source['source_updated_at'],synced_at=now(),sync_state='complete',
                 experiment_state=source['status'],sync_error=None)
            if source['status']=='complete':
                break
            if source['status']=='failed':
                raise RuntimeError(source['error'])
            age=(dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(source['heartbeat_at'])).total_seconds()
            assert age<120,'Remote supervisor heartbeat expired'
            time.sleep(25)
        save(stage='collect',last_progress_at=now())
        manifest=json.loads(remote('''import pathlib,tarfile,hashlib,json
r=pathlib.Path('''+repr(REMOTE)+''')
files=[p for p in (r/'episodes').rglob('*') if p.is_file() and p.suffix in ('.json','.png','.mp4')]
files += [r/n for n in ['episodes.json','recording_input.json','recording_plan.json','camera_equivalence.json','summary.json','plan_physics_audit.json','preflight.json','supervisor_status.json']]
files += [p for p in (r/'inputs').rglob('*') if p.is_file()]
archive=r/'videos_for_local.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in files:t.add(p,arcname=str(p.relative_to(r)),recursive=False)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
x=dict(archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,files={str(p.relative_to(r)):sha(p) for p in files})
print(json.dumps(x))''',300))
        write(OUT/'source_file_manifest.json',manifest)
        run_child(['scp','-q','-o','BatchMode=yes','10.108.17.151:'+REMOTE+'/videos_for_local.tar.gz',str(OUT/'videos_for_local.tar.gz')],'download',1800)
        assert sha(OUT/'videos_for_local.tar.gz')==manifest['archive_sha256']
        with tarfile.open(OUT/'videos_for_local.tar.gz') as archive:
            archive.extractall(OUT,filter='data')
        assert all(sha(OUT/name)==expected for name,expected in manifest['files'].items())
        write(OUT/'download_receipt.json',dict(at=now(),sha256_verified=True,files=len(manifest['files'])))
        run_child([sys.executable,str(TOOLS/'build_eval7x10_gallery.py')],'gallery',120)
        episodes=json.loads((OUT/'episodes.json').read_text())
        assert len(episodes)==70 and len({e['scene'] for e in episodes})==7
        videos=[]
        for e in episodes:
            folder=OUT/e['directory'];v=json.loads((folder/'render_verification.json').read_text())
            assert v['render_state_max_difference']==0 and v['per_frame_tcp_fk_max_error']<1e-10
            for view in ('global','wrist'):
                p=folder/(view+'_annotated.mp4');assert sha(p)==v['streams'][view]['sha256'];videos.append(p)
        assert len(videos)==140
        port=None
        for candidate in range(8824,8846):
            with socket.socket() as sock:
                try:sock.bind(('127.0.0.1',candidate));port=candidate;break
                except OSError:pass
        assert port
        with (OUT/'server.log').open('ab') as log:
            server=subprocess.Popen([sys.executable,str(TOOLS/'serve_eval7x10_gallery.py'),'--port',str(port)],
                                     cwd=OUT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=FLAGS)
        write(OUT/'delivery_receipt.json',dict(at=now(),episodes=70,videos=140,all_files_sha256_verified=True,
             url=f'http://127.0.0.1:{port}/',server_pid=server.pid,summary=json.loads((OUT/'summary.json').read_text())))
        save(status='ready_for_review',stage='browser_review',completed=70,url=f'http://127.0.0.1:{port}/',
             server_pid=server.pid,last_progress_at=now(),exit_code=0)
except BaseException:
    save(status='failed',error=traceback.format_exc())
    raise

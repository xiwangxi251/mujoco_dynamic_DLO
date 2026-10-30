"""Independent recovery attempt with retained failed run and completed-update checkpoints."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile
import ctypes
from ctypes import wintypes

SOURCE=Path(__file__).resolve().parents[2]
ROOT=SOURCE.parent.parent
PARENT=ROOT/'outputs/targetnode_e7_selection_pilot_20261030'
RUN=PARENT/'recovery1'
FLAGS=subprocess.CREATE_NO_WINDOW

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,indent=2),encoding='utf8');temp.replace(p)

def process_in_job():
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE
    k.IsProcessInJob.argtypes=[wintypes.HANDLE,wintypes.HANDLE,ctypes.POINTER(wintypes.BOOL)]
    value=wintypes.BOOL()
    if not k.IsProcessInJob(k.GetCurrentProcess(),None,ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    return bool(value.value)

def main(failure_probe=False):
    os.environ.update(PYTHONPATH=str(SOURCE/'src'),PYTHONPYCACHEPREFIX=str(RUN/'cache'),
        MUJOCO_MENAGERIE_PATH=str(ROOT/'mujoco_menagerie'),OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    sys.path.insert(0,str(SOURCE/'src'))
    sys.path.insert(0,str(SOURCE))
    from tools.experiments import target_selection_pilot as original
    RUN.mkdir(parents=True,exist_ok=True)
    filename='failure_probe_status.json' if failure_probe else 'pipeline_status.json'
    start=time.time();deadline=start+10800
    status=dict(run_id='targetnode_e7_selection_pilot_20261030/recovery1',status='starting',
        stage='preparing',supervisor_pid=os.getpid(),supervisor_birth=original.process_birth(os.getpid()),
        supervisor_in_windows_job=process_in_job(),started_at=now(),heartbeat_at=now(),source_updated_at=now(),
        last_progress_at=now(),completed=0,planned=200000,heartbeat_timeout_seconds=120,
        progress_timeout_seconds=1800,recovery_attempts=0,recovery_limit=2,
        previous_failed_samples=28672,previous_failed_samples_in_new_checkpoint=False,
        overall_deadline_at=dt.datetime.fromtimestamp(deadline,dt.timezone.utc).isoformat(),error=None,exit_code=None)
    path=RUN/filename;save(path,status)
    child=None
    try:
        if status['supervisor_in_windows_job']:
            raise RuntimeError('Supervisor still belongs to a disposable Windows job; refuse training launch')
        if failure_probe:
            stages=[('intentional_failure',[sys.executable,'-c','raise RuntimeError("repaired supervisor failure probe")'],None)]
        else:
            with (RUN/'launch.lock').open('x') as lock:lock.write(str(os.getpid()))
            preflight=read(PARENT/'repair_preflight.json')
            if not preflight['exact_old_process_groups_absent']:raise RuntimeError('Old process absence not verified')
            assert sha(PARENT/'baseline_goal_probe/report.json')==preflight['baseline_report_sha256']
            original.RUN=RUN
            values=read(PARENT/'inputs/selection_rl_config.json')
            save(RUN/'inputs/selection_rl_config.json',values)
            command=original.common(RUN/'pilot',200000)
            command[command.index('--checkpoint-steps')+1]='4096'
            stages=[('pilot_training',command,RUN/'pilot/training_health.json'),
                ('pilot_goal_probe',[sys.executable,str(SOURCE/'tools/experiments/target_selection_pilot.py'),
                    '--probe',str(RUN/'pilot/final_model.zip'),'--output',str(RUN/'pilot_goal_probe')],RUN/'pilot_goal_probe/status.json')]
            commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True,creationflags=FLAGS).strip()
            if subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain'],creationflags=FLAGS).strip():
                raise RuntimeError('Freeze clean source before training')
            manifest=dict(run_id=status['run_id'],source=str(SOURCE),source_commit=commit,
                parent_manifest_sha256=sha(PARENT/'manifest_continuation1.json'),parent_failed_samples=28672,
                restart_kind='fresh200k isolated attempt because no original pilot model survived; not a continuation checkpoint',
                pilot_new_samples=200000,total_including_failed_samples=228672,workers=4,
                scientific_config_sha256=sha(RUN/'inputs/selection_rl_config.json'),
                ordinary_model_sha256=sha(ROOT/'outputs/targetnode_e7_10m_20261030/ordinary_model.zip'),
                reused_baseline_report_sha256=preflight['baseline_report_sha256'],
                previous_smoke_reused=True,checkpoint_samples=4096,
                atomic_checkpoint='also after each completed PPO update, policy and optimizer checked finite',
                launch='WMI Create + pythonw; independent of terminal job, IsProcessInJob=False required',
                commands=[dict(stage=n,command=c) for n,c,_ in stages],created_at=now(),
                overall_deadline_at=status['overall_deadline_at'],recovery_limit=2,
                scope='same scientific task, seeds, success criteria and PPO configuration; no videos or dev integration')
            assert manifest['ordinary_model_sha256']=='83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34'
            save(RUN/'manifest.json',manifest)
            status.update(manifest_sha256=sha(RUN/'manifest.json'),source_commit=commit)
        for stage,command,health_path in stages:
            status.update(stage=stage,status='starting',stage_completed=0,last_progress_at=now())
            last_progress=time.time();last_value=-1
            with (RUN/(stage+'.stdout.log')).open('ab') as out,(RUN/(stage+'.stderr.log')).open('ab') as err:
                child=subprocess.Popen(command,cwd=SOURCE,env=os.environ.copy(),stdout=out,stderr=err,creationflags=FLAGS)
                status.update(child_pid=child.pid,child_birth=original.process_birth(child.pid),command=command)
                while True:
                    stamp=time.time();status.update(heartbeat_at=now(),source_updated_at=now())
                    if health_path and health_path.exists():
                        health=read(health_path);value=int(health.get('timesteps',health.get('completed',0)))
                        status['stage_completed']=value
                        if stage=='pilot_training':
                            status['health']=health;status['completed']=value
                            if health.get('normal_training') and health.get('parameters_finite'):status['status']='running'
                        elif value>0:status['status']='running'
                        if value>last_value:
                            last_value=value;last_progress=stamp;status['last_progress_at']=now()
                    checkpoint=RUN/'pilot/latest_complete_checkpoint.json'
                    if checkpoint.exists():status['latest_complete_checkpoint']=read(checkpoint)
                    status['progress_deadline_at']=dt.datetime.fromtimestamp(last_progress+1800,dt.timezone.utc).isoformat()
                    save(path,status)
                    code=child.poll()
                    if code is not None:
                        status['exit_code']=code
                        if code:raise RuntimeError(stage+' exited '+str(code)+': '+(RUN/(stage+'.stderr.log')).read_text(errors='replace')[-5000:])
                        if stage=='pilot_training':
                            with zipfile.ZipFile(RUN/'pilot/final_model.zip') as z:meta=json.loads(z.read('data'))
                            h=read(health_path)
                            assert meta['num_timesteps']==200000 and h['normal_training'] and h['parameters_finite']
                            audit=read(RUN/'pilot/worker_configuration_audit.json')
                            expected=read(original.INPUT/'worker_physics_identity.json')
                            for worker in audit:
                                assert worker['compiled_hashes']==expected['compiled_hashes']
                                assert worker['robot_execution_layout']==expected['robot_execution_layout']
                            save(RUN/'pilot/training_summary.json',dict(timesteps=200000,
                                normal_training=True,parameters_finite=True,sha256=sha(RUN/'pilot/final_model.zip')))
                        break
                    if stamp-last_progress>1800 or stamp>deadline:
                        raise RuntimeError('Progress/wall deadline exceeded; preserve exact child for bounded diagnosis')
                    time.sleep(5)
        report=dict(status='complete',baseline=read(PARENT/'baseline_goal_probe/report.json'),
            pilot=read(RUN/'pilot_goal_probe/report.json'),pilot_new_samples=200000,
            failed_previous_samples=28672,total_training_including_failed_attempt=228672,
            baseline_reused=True,scientific_scope='same 15 fixed initial-state/goal comparisons; not held-out generalization')
        save(RUN/'report.json',report)
        status.update(status='complete',stage='ready',completed=200000,report=str(RUN/'report.json'),heartbeat_at=now())
    except BaseException:
        status.update(status='failed',error=traceback.format_exc(),child_alive=child is not None and child.poll() is None,
            exit_code=child.poll() if child else None,heartbeat_at=now(),source_updated_at=now())
    save(path,status)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--failure-probe',action='store_true');args=p.parse_args()
    main(args.failure_probe)

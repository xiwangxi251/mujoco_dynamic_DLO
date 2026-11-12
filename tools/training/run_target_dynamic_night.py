"""Supervised baseline -> 5M continuation -> final native videos and report."""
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
import zipfile

SOURCE = Path(__file__).resolve().parents[2]
TOOLS = SOURCE/'tools/recording'


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def birth(pid):
    return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19]


def health():
    memory = {line.split(':')[0]: int(line.split()[1])*1024
              for line in Path('/proc/meminfo').read_text().splitlines()
              if line.startswith(('MemAvailable:', 'SwapFree:', 'SwapTotal:'))}
    return dict(host=os.uname().nodename, cpus=os.cpu_count(), load=os.getloadavg(), memory=memory,
                gpu=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total',
                                    '--format=csv,noheader'],capture_output=True,text=True).stdout,
                disk_free=__import__('shutil').disk_usage(SOURCE).free)


class Pipeline:
    def __init__(self, root, mode, resume=False, resume_render=False):
        self.root, self.mode = root, mode
        self.resume = resume
        self.resume_render = resume_render
        self.resume_checkpoint = root/'inputs/model.zip'
        self.resume_steps = 20_000_000
        self.manifest = read(root/'run_manifest.json')
        self.out = root if mode == 'formal' else root/mode
        self.out.mkdir(parents=True, exist_ok=True)
        self.status = self.out/'pipeline_status.json'
        old = read(self.status) if resume or resume_render else {}
        if resume_render:
            assert mode == 'formal' and old['status'] == 'failed' and old['stage'] == 'render'
            assert old['run_id'] == root.name and old['recovery_attempts'] < old['recovery_limit']
            for kind in ('supervisor', 'child'):
                pid = old[kind+'_pid']
                path = Path('/proc', str(pid), 'stat')
                if path.exists():
                    assert birth(pid) != old[kind+'_birth'] or path.read_text().rsplit(')',1)[1].split()[0] == 'Z'
            assert read(root/'final_eval/summary.json')['episodes'] == 70
            (root/'render_recovery.lock').touch(exist_ok=False)
            write(root/'archive/render_failure_status.json', old)
        if resume:
            assert mode=='formal' and old['status']=='failed'
            assert old['run_id']==root.name and old.get('recovery_attempts',0)<old['recovery_limit']
            for kind in ('supervisor','child'):
                pid=old.get(kind+'_pid')
                path=Path('/proc',str(pid),'stat')
                if path.exists():
                    assert birth(pid)!=old[kind+'_birth'] or path.read_text().rsplit(')',1)[1].split()[0]=='Z'
            complete=read(root/'train/latest_complete_checkpoint.json')
            checkpoint=Path(complete['checkpoint'])
            assert complete['parameters_and_optimizer_finite'] and sha(checkpoint)==complete['sha256']
            assert 20_000_000<=complete['timesteps']<25_000_000
            archive=root/'archive'/('failed_attempt'+str(old.get('recovery_attempts',0)))
            archive.mkdir(parents=True,exist_ok=False)
            for name in ('pipeline_status.json','launch.lock','train','train.stdout.log','train.stderr.log'):
                path=root/name
                assert path.resolve().is_relative_to(root.resolve())
                if path.exists():path.rename(archive/name)
            self.resume_checkpoint=archive/checkpoint.relative_to(root)
            self.resume_steps=complete['timesteps']
            assert sha(self.resume_checkpoint)==complete['sha256']
        self.state = dict(run_id=root.name, mode=mode, status='starting', stage='setup',
                          supervisor_pid=os.getpid(), supervisor_birth=birth(os.getpid()),
                          started_at=now(), heartbeat_at=now(), last_progress_at=now(),
                          completed=0, planned=5_000_000 if mode=='formal' else 256,
                          heartbeat_timeout_seconds=180, progress_timeout_seconds=1800,
                          progress_deadline_at=now(), recovery_attempts=old.get('recovery_attempts',0)+int(resume or resume_render), recovery_limit=2,
                          error=None, exit_code=None,
                          report=str(self.out/'index.html'), health=health())
        if resume:
            self.state.update(original_started_at=old.get('original_started_at',old['started_at']),
                              last_recovery_at=now(),last_recovery_action='Resume verified completed-update checkpoint after paired curriculum reset fix',
                              resumed_steps=self.resume_steps,baseline_preserved=True)
        if resume_render:
            self.state.update(last_recovery_at=now(), last_recovery_action='Resume rendering from saved evaluation states',
                              original_started_at=old.get('original_started_at',old['started_at']),
                              render_source=str(SOURCE), baseline_preserved=True)
        self.deadline = time.time()+(2 if resume_render else 12)*3600
        self.child = None
        self.save()
        self.env = dict(os.environ, PYTHONPATH=str(SOURCE/'src'),
                        PYTHONPYCACHEPREFIX=str(self.out/'cache'),
                        MUJOCO_MENAGERIE_PATH=self.manifest['menagerie'],
                        MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MUJOCO_EGL_DEVICE_ID='0',
                        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='',
                        VIDEO_FONT_FILE=str(root/'inputs/font.ttc'),
                        VIDEO_INPUT_ROOT=str(root), VIDEO_RENDER_GPUS='0,1',
                        VIDEO_RECORD_WORKERS='2' if mode=='smoke' else '8',
                        VIDEO_RENDER_WORKERS='2' if mode=='smoke' else '4',
                        FFMPEG=self.manifest['ffmpeg'], FFPROBE=self.manifest['ffprobe'])

    def save(self, **changes):
        self.state.update(changes, heartbeat_at=now())
        write(self.status, self.state)
        if self.mode=='smoke':
            write(self.root/'pipeline_status.json',self.state)

    def run(self, stage, command, folder, timeout, extra=None):
        folder.mkdir(parents=True, exist_ok=True)
        self.save(stage=stage, status='starting', last_progress_at=now(),
                  progress_deadline_at=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=1800)).isoformat())
        with (self.out/(stage+'.stdout.log')).open('ab') as out, (self.out/(stage+'.stderr.log')).open('ab') as err:
            self.child = subprocess.Popen(command,cwd=SOURCE,env=self.env | (extra or {}),
                                          stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
            self.save(child_pid=self.child.pid,child_birth=birth(self.child.pid),command=command)
            started = last_progress = last_health = time.monotonic()
            previous = None
            while self.child.poll() is None:
                progress = self.progress(stage, folder)
                if progress != previous:
                    previous, last_progress = progress, time.monotonic()
                    self.state['last_progress_at'] = now()
                if time.monotonic()-last_health >= 60:
                    sample = health()
                    self.state['health'] = sample
                    with (self.out/'resource_checks.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(at=now(),stage=stage,**sample))+'\n')
                    last_health = time.monotonic()
                    if sample['memory']['MemAvailable'] < 12*1024**3 or sample['disk_free'] < 25*1024**3:
                        raise RuntimeError('Resource guard: low available memory or disk')
                self.save(status='running',progress=progress,
                          progress_deadline_at=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(
                              seconds=max(0,1800-(time.monotonic()-last_progress)))).isoformat())
                if time.time()>self.deadline or time.monotonic()-started>timeout or time.monotonic()-last_progress>1800:
                    raise RuntimeError('Stage exceeded its wall/progress deadline')
                time.sleep(10)
        if self.child.returncode:
            raise RuntimeError(f'{stage} exited {self.child.returncode}: '+(self.out/(stage+'.stderr.log')).read_text()[-3500:])
        self.save(exit_code=0)

    def progress(self, stage, folder):
        if stage in ('train','train_smoke'):
            result = {}
            for name in ('target_selection_status.json','sampler_progress.json','latest_complete_checkpoint.json'):
                path = folder/name
                if path.exists():
                    try:
                        data = read(path)
                        result[name] = {key:data[key] for key in ('timesteps','returned_unoptimized_samples','updates') if key in data}
                    except (OSError,ValueError):
                        pass
            return result
        return dict(results=len(list((folder/'episodes').glob('*/*/result.json'))),
                    rendered=len(list((folder/'episodes').glob('*/*/render_verification.json'))),
                    plan=(folder/'plan_physics_audit.json').exists())

    def evaluate(self, name, model, steps, smoke=False):
        folder = self.out/name
        folder.mkdir(exist_ok=True)
        plan = read(self.root/'reference_recording_input.json')
        plan.update(checkpoint_steps=steps,checkpoint_sha256=sha(model),
                    source_commit=self.manifest['remote_snapshot_commit'],
                    evaluation_source_parent_commit=self.manifest['source_commit'],
                    target_grasp_scoring_version='any_confirmed_strand_v1')
        if smoke:
            scenes = (plan['scene_catalog'][0]['name'],plan['scene_catalog'][-1]['name'])
            plan['jobs'] = [next(job for job in plan['jobs'] if job[1]==s) for s in scenes]
        write(folder/'recording_input.json', plan)
        self.run(name,[sys.executable,str(TOOLS/'record_eval7x10.py')],folder,3600,
                 dict(VIDEO_RUN_OUT=str(folder),VIDEO_MODEL=str(model)))
        episodes = read(folder/'episodes.json')
        assert len(episodes)==(2 if smoke else 70)
        assert all(e['checkpoint_sha256']==plan['checkpoint_sha256'] and
                   e['target_grasp_scoring_version']=='any_confirmed_strand_v1' for e in episodes)
        groups = {}
        for e in episodes:
            groups.setdefault(e['scene'],[]).append(e)
        report = dict(run_id=self.root.name,checkpoint_steps=steps,episodes=len(episodes),
                      evaluation_finished_at=now(),finished_at=now(),videos=0,
                      scoring_version='any_confirmed_strand_v1',scenes={s:dict(
                          episodes=len(rows),successes=sum(e['task_success'] for e in rows),
                          first_correct=sum(e['first_correct'] for e in rows),
                          success_percent=100*sum(e['task_success'] for e in rows)/len(rows)) for s,rows in groups.items()})
        write(folder/'summary.json',report)
        return folder

    def training_command(self, smoke):
        args = list(read(self.root/'reference_train_command.json')['command'])
        args[0] = sys.executable
        def setarg(key,value):
            args[args.index(key)+1] = str(value)
        setarg('--output',self.out/('train_smoke' if smoke else 'train'))
        setarg('--rl-config-file',self.root/'inputs/wide_rl_config.json')
        setarg('--action-workspace',SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json')
        setarg('--replay-bank-dir',self.root/'inputs/banks')
        setarg('--continuation-total-timesteps',25_000_000)
        setarg('--checkpoint-steps',1_000_000)
        setarg('--timesteps',256 if smoke else 25_000_000-self.resume_steps)
        setarg('--workers',4 if smoke else 48)
        setarg('--n-steps',64 if smoke else 1024)
        setarg('--resume',self.root/'inputs/model.zip' if smoke else self.resume_checkpoint)
        args += ['--target-dynamic-course']
        if smoke:
            args += ['--batch-size','128','--n-epochs','2']
        return args

    def render(self, folder):
        self.run('render',[sys.executable,str(TOOLS/'render_eval7x10.py')],folder,7200,
                 dict(VIDEO_RUN_OUT=str(folder)))
        episodes=read(folder/'episodes.json')
        for e in episodes:
            assert (folder/e['directory']/'render_verification.json').exists()
        report=read(folder/'summary.json')
        report.update(videos=2*len(episodes),finished_at=now())
        write(folder/'summary.json',report)

    def deliver(self, final, model, complete):
        self.render(final)
        self.run('gallery',[sys.executable,str(TOOLS/'build_eval7x10_gallery.py')],final,120,
                 dict(VIDEO_RUN_OUT=str(final)))
        self.run('report',[sys.executable,str(SOURCE/'tools/training/report_target_dynamic_night.py'),str(self.root)],self.root,180)
        __import__('shutil').copy2(model,self.root/'final_model.zip')
        write(self.root/'selected_model.json',complete)
        files={}
        for path in final.rglob('*'):
            if path.is_file() and '.partial_' not in path.name and path.suffix in ('.json','.mp4','.png','.html'):
                files[str(path.relative_to(self.root))]=sha(path)
        for path in self.root.glob('*'):
            if path.is_file() and path.suffix in ('.json','.png','.html','.md') and path.name not in ('pipeline_status.json','delivery_files.json'):
                files[str(path.relative_to(self.root))]=sha(path)
        for name in ('baseline/episodes.json','baseline/summary.json','train/target_selection_episodes.jsonl',
                     'train/dynamic_course_status.json','train/dynamic_course_transitions.jsonl','train/training_config.json'):
            if (self.root/name).is_file():files[name]=sha(self.root/name)
        files['final_model.zip']=sha(self.root/'final_model.zip')
        write(self.root/'delivery_files.json',files)
        with tarfile.open(self.root/'delivery.tar.gz','w:gz',compresslevel=1) as tar:
            for name in files:
                tar.add(self.root/name,arcname=name)
            tar.add(self.root/'delivery_files.json',arcname='delivery_files.json')

    def execute(self):
        if self.resume_render:
            complete = read(self.root/'train/latest_complete_checkpoint.json')
            model = Path(complete['checkpoint'])
            final = self.root/'final_eval'
            rows = read(final/'episodes.json')
            assert complete['timesteps'] == 25_000_000 and complete['parameters_and_optimizer_finite']
            assert sha(model) == complete['sha256'] and len(rows) == 70
            assert all(row['checkpoint_sha256'] == complete['sha256'] for row in rows)
            self.deliver(final, model, complete)
            self.save(status='complete',stage='complete',completed=self.state['planned'],finished_at=now(),
                      last_progress_at=now(),health=health(),error=None,exit_code=0)
            return
        with (self.out/'launch.lock').open('x') as lock:
            lock.write(str(os.getpid()))
        if self.mode=='failure_probe':
            self.run('intentional_failure',[sys.executable,'-c','raise RuntimeError("intentional night supervisor failure probe")'],self.out,30)
            raise AssertionError('Failure probe was not detected')
        if self.mode=='formal':
            assert read(self.root/'failure_probe/pipeline_status.json')['status']=='failed'
            assert read(self.root/'smoke/startup_verified.json')['real_episodes']==2
        if self.resume:
            baseline=self.root/'baseline'
            assert read(baseline/'summary.json')['episodes']==70
            rows=read(baseline/'episodes.json')
            assert len(rows)==70 and all(e['checkpoint_steps']==20_000_000 and e['target_grasp_scoring_version']=='any_confirmed_strand_v1' for e in rows)
        else:
            baseline=self.evaluate('baseline',self.root/'inputs/model.zip',20_000_000,self.mode=='smoke')
        self.run('train_smoke' if self.mode=='smoke' else 'train',self.training_command(self.mode=='smoke'),
                 self.out/('train_smoke' if self.mode=='smoke' else 'train'),9*3600)
        train=self.out/('train_smoke' if self.mode=='smoke' else 'train')
        model=train/'final_model.zip'
        complete=read(train/'latest_complete_checkpoint.json')
        assert complete['timesteps']==(20_000_256 if self.mode=='smoke' else 25_000_000)
        model=Path(complete['checkpoint'])
        assert sha(model)==complete['sha256']
        if self.mode=='smoke':
            self.render(baseline)
            write(self.out/'startup_verified.json',dict(at=now(),real_episodes=2,videos=4,
                  training_samples=256,complete_update=complete,separate_from_formal=True))
        else:
            final=self.evaluate('final_eval',model,25_000_000)
            self.deliver(final,model,complete)
        self.save(status='complete',stage='complete',completed=self.state['planned'],finished_at=now(),
                  last_progress_at=now(),health=health(),error=None,exit_code=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--mode',choices=('formal','smoke','failure_probe'),default='formal')
    parser.add_argument('--chain',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--resume-render',action='store_true')
    args=parser.parse_args()
    pipeline=Pipeline(args.root,args.mode,args.resume,args.resume_render)
    try:
        pipeline.execute()
        if args.chain:
            assert args.mode=='smoke'
            with (args.root/'formal_supervisor.stdout.log').open('ab') as out, (args.root/'formal_supervisor.stderr.log').open('ab') as err:
                process=subprocess.Popen([sys.executable,__file__,str(args.root),'--mode','formal'],
                    cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
            write(args.root/'formal_launch.json',dict(pid=process.pid,birth=birth(process.pid),at=now()))
    except BaseException:
        if pipeline.child is not None and pipeline.child.poll() is None:
            os.killpg(pipeline.child.pid,signal.SIGTERM)
            try: pipeline.child.wait(timeout=30)
            except subprocess.TimeoutExpired: os.killpg(pipeline.child.pid,signal.SIGKILL)
        pipeline.save(status='failed',error=traceback.format_exc(),
                      exit_code=pipeline.child.returncode if pipeline.child else None,health=health())
        raise

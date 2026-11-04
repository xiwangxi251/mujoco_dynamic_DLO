"""Independent recording supervisor with durable failure and resource evidence."""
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
BASE = SOURCE.parent.parent / 'outputs/targetnode_e7_scratch20m_videos15_20261105'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'formal'
OUT = BASE / MODE if MODE != 'formal' else BASE
OUT.mkdir(parents=True, exist_ok=True)

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def birth(pid):
    return Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19]

def save(x):
    p = OUT / 'supervisor_status.tmp'
    p.write_text(json.dumps(x, indent=2), encoding='utf8')
    p.replace(OUT / 'supervisor_status.json')

state = dict(run_id=BASE.name, mode=MODE, status='starting', stage='recording',
             supervisor_pid=os.getpid(), supervisor_birth=birth(os.getpid()),
             started_at=now(), heartbeat_at=now(), last_progress_at=now(),
             completed=0, planned=1 if MODE == 'smoke' else 15,
             heartbeat_timeout_seconds=120, progress_timeout_seconds=900,
             recovery_attempts=0, recovery_limit=2, error=None, exit_code=None)
child = None
try:
    with (OUT / 'launch.lock').open('x') as f:
        f.write(str(os.getpid()))
    save(state)
    command = ([sys.executable, '-c', 'raise RuntimeError("intentional recording failure probe")']
               if MODE == 'failure_probe' else
               [sys.executable, str(SOURCE / 'tools/recording/record_scratch20m_all15.py')])
    env = dict(os.environ, VIDEO_RUN_OUT=str(OUT), PYTHONPYCACHEPREFIX=str(OUT / 'cache'),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', MUJOCO_GL='glfw')
    with (OUT / 'worker.stdout.log').open('ab') as stdout, (OUT / 'worker.stderr.log').open('ab') as stderr:
        child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stdout, stderr=stderr, start_new_session=True)
        state.update(child_pid=child.pid, child_birth=birth(child.pid), child_pgid=child.pid,
                     command=command)
        started = last_progress = time.monotonic()
        previous = None
        while child.poll() is None:
            progress = []
            for p in sorted((OUT / 'episodes').glob('*/progress.json')):
                try:
                    j = json.loads(p.read_text())
                    progress.append([p.parent.name, j['stage'], j.get('steps', 0)])
                except (OSError, ValueError):
                    pass
            fingerprint = repr(progress)
            if fingerprint != previous:
                last_progress = time.monotonic()
                state['last_progress_at'] = now()
                previous = fingerprint
            complete = len(list((OUT / 'episodes').glob('*/result.json')))
            state.update(status='running', heartbeat_at=now(), source_updated_at=now(),
                         completed=complete, progress=progress, load=os.getloadavg(),
                         memory={line.split(':')[0]: line.split(':')[1].strip()
                                 for line in Path('/proc/meminfo').read_text().splitlines()
                                 if line.startswith(('MemAvailable:', 'SwapFree:'))})
            save(state)
            if time.monotonic() - started > 7200 or time.monotonic() - last_progress > 900:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=30)
                raise RuntimeError('Recording wall/progress deadline reached; own child group stopped')
            time.sleep(5)
    if child.returncode:
        raise RuntimeError('Recording child exited %s: %s' %
                           (child.returncode, (OUT / 'worker.stderr.log').read_text()[-5000:]))
    episodes = json.loads((OUT / 'episodes.json').read_text())
    assert len(episodes) == state['planned']
    assert all(e['original_test_actions_rewards_tcp_matched'] for e in episodes)
    state.update(status='complete', completed=len(episodes), exit_code=0,
                 heartbeat_at=now(), source_updated_at=now(), last_progress_at=now())
    save(state)
except BaseException:
    state.update(status='failed', error=traceback.format_exc(), exit_code=child.returncode if child else None,
                 heartbeat_at=now(), source_updated_at=now())
    save(state)
    raise

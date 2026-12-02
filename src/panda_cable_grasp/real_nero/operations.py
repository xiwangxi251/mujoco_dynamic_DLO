"""Stage 2A mock execution. Real transmission remains disabled."""
import dataclasses, math, time
from .safety import SafetyGovernor, SafetyError
from .trajectory import plan_jog

def execute_mock(backend,cfg,latch,kind,*,width=.05,force=1.,seconds=2.,joint=1,delta=.02,clock=time.monotonic,sleep=time.sleep):
    # The read_only override is confined to the in-memory mock.
    from .robot import MockNeroBackend
    if type(backend) is not MockNeroBackend: raise SafetyError('stage 2A execution is mock only')
    cfg=dataclasses.replace(cfg,read_only=False); gov=SafetyGovernor(cfg,latch)
    backend.connect(); initial=backend.state(); initial_q=list(initial.q_rad)
    try:
        if kind=='test-gripper':
            gov.validate_gripper_test(initial,width,force)
            print(f'mock gripper: {initial.gripper_width_m:.4f} m -> {width:.4f} m; force {force:.3f} N',flush=True)
            backend.set_gripper(width,force); end=clock()+1.5
            while clock()<end:
                gov.validate_gripper_test(backend.state(),width,force); sleep(min(.05,max(0,end-clock())))
            return {'mode':'mock','initial_width_m':initial.gripper_width_m,'requested_width_m':width,'final_width_m':backend.state().gripper_width_m,'force_n':force}
        if kind=='hold-verify':
            if not math.isfinite(seconds) or not 0<seconds<=10: raise SafetyError('invalid hold seconds')
            samples=[initial_q]*(math.ceil(seconds/.02)+1); duration=(len(samples)-1)*.02
        elif kind=='jog-joint': samples,duration=plan_jog(initial_q,joint,delta)
        else: raise SafetyError('invalid operation')
        print(f'mock {kind}: initial_rad={initial_q}, target_rad={samples[-1]}, target_deg={[math.degrees(x) for x in samples[-1]]}, duration_s={duration:.3f}',flush=True)
        prev=initial_q; v=[0.]*7; max_error=0.; begin=clock()
        for i,target in enumerate(samples[1:],1):
            delay=begin+i*.02-clock()
            if delay>0: sleep(delay)
            if latch.latched: raise SafetyError('estop latched')
            state=backend.state(); v=gov.validate_stage2_jog(state,target,.02,origin=initial_q,previous_target=prev,previous_velocity=v)
            backend.send_move_js(target); current=backend.state(); gov.tracking(current.q_rad,target)
            max_error=max(max_error,max(abs(a-b) for a,b in zip(current.q_rad,target))); prev=target
        return {'mode':'mock','operation':kind,'initial_q_rad':initial_q,'target_q_rad':samples[-1],'final_q_rad':backend.state().q_rad,'duration_s':duration,'max_tracking_error_rad':max_error}
    except (KeyboardInterrupt,SafetyError):
        latch.trigger(); raise
    finally: backend.close()


def read_initial(backend,timeout_s=3.0):
    deadline=time.monotonic()+timeout_s
    while time.monotonic()<deadline:
        state=backend.state()
        if state is not None and 0 <= (time.perf_counter_ns()-state.host_mono_ns)/1e9 <= backend.cfg.feedback_timeout_s:
            return state
        time.sleep(.01)
    raise SafetyError('fresh complete robot feedback unavailable')


def execute_real(backend,cfg,latch,kind,expected,*,width=.05,force=1.,seconds=2.,joint=1,delta=.02,allow_singularity_joint_jog=False,claim_idle_ethernet=False):
    """Called only after an interactive human confirmation; never by this task's tests with hardware."""
    cfg=dataclasses.replace(cfg,read_only=False); gov=SafetyGovernor(cfg,latch)
    backend.set_governor(gov); backend.connect(); max_error=0.
    try:
        state=read_initial(backend)
        if max(abs(a-b) for a,b in zip(state.q_rad,expected.q_rad))>.001: raise SafetyError('pose changed after confirmation')
        if kind=='test-gripper':
            gov.validate_gripper_test(state,width,force)
            if claim_idle_ethernet and state.ctrl_mode.split('(')[0]=='ETHERNET_CONTROL_MODE':
                backend.prepare_streaming(expected.q_rad,claim_idle_ethernet=True)
            backend.set_gripper(width,force)
            end=time.monotonic()+1.5
            while time.monotonic()<end:
                now=read_initial(backend,timeout_s=cfg.feedback_timeout_s)
                gov.validate_gripper_test(now,width,force)
                print(f'gripper_width_m={now.gripper_width_m:.6f}',flush=True)
                time.sleep(min(.05,max(0,end-time.monotonic())))
            return {'max_tracking_error_rad':None,'final_state':dataclasses.asdict(read_initial(backend))}
        if kind=='hold-verify':
            if not math.isfinite(seconds) or not 0<seconds<=10: raise SafetyError('invalid hold seconds')
            samples=[list(state.q_rad)]*(math.ceil(seconds/.02)+1)
        elif kind=='jog-joint': samples,_=plan_jog(state.q_rad,joint,delta)
        else: raise SafetyError('invalid command')
        prepared=backend.prepare_streaming(expected.q_rad,allow_singularity_joint_jog=allow_singularity_joint_jog,claim_idle_ethernet=claim_idle_ethernet)
        origin=list(prepared.q_rad)
        # Replan from the freshly measured seed, never from the preview.
        if kind=='jog-joint': samples,_=plan_jog(origin,joint,delta)
        else: samples=[origin]*len(samples)
        import ctypes, os
        winmm=ctypes.windll.winmm if os.name=='nt' else None
        if winmm: winmm.timeBeginPeriod(1)
        try:
            begin=time.monotonic()
            for i,target in enumerate(samples[1:],1):
                deadline=begin+i*.02
                delay=deadline-time.monotonic()
                if delay>.002: time.sleep(delay-.001)
                last_ns=getattr(backend,'_last_send_ns',0)
                while time.monotonic()<deadline or (last_ns and (time.perf_counter_ns()-last_ns)<16_000_000):
                    time.sleep(.0005)
                if time.monotonic()-deadline>.05: raise SafetyError('streaming deadline missed')
                if latch.latched: raise SafetyError('estop latched')
                backend.send_move_js(target)
                current=read_initial(backend,timeout_s=cfg.feedback_timeout_s)
                gov.tracking(current.q_rad,target)
                error=max(abs(a-b) for a,b in zip(current.q_rad,target)); max_error=max(max_error,error)
                backend._operation_max_error=max_error
            return {'max_tracking_error_rad':max_error,'final_state':dataclasses.asdict(read_initial(backend))}
        finally:
            if winmm: winmm.timeEndPeriod(1)
    except BaseException as original:
        try:
            if backend._prepared: backend.try_measured_hold()
        except Exception as hold_error:
            original.add_note(f'measured hold attempt failed: {hold_error}')
        finally:
            latch.trigger()
        raise
    finally: backend.close()

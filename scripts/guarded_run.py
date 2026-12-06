"""Run one short Linux workload with CPU/NPU telemetry and fail-closed limits.

Stops the workload, not the board. This cannot prevent PSU faults or guarantee
hardware safety. Limits are conservative project choices, not vendor ratings.
"""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import signal
import subprocess
import time


def stop_reason(sample, cpu_limit=65, npu_limit=65):
    for key in ['cpu_c','npu0_c','npu1_c']:
        value=sample.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not -10<=value<=130:
            return f'invalid_sensor:{key}'
    if sample['cpu_c']>=cpu_limit:return 'cpu_temperature_limit'
    if max(sample['npu0_c'],sample['npu1_c'])>=npu_limit:return 'npu_temperature_limit'
    if sample.get('throttled',0)&0xf:return 'current_power_or_throttling_flag'
    return None


class BoardSensors:
    def __init__(self):
        import hailo_platform as hp
        self.device=hp.Device()
        self.fan=next((p for p in Path('/sys/class/hwmon').glob('hwmon*')
                       if (p/'name').read_text().strip()=='pwmfan'),None)
        if self.fan is None:
            self.device.release()
            raise RuntimeError('Expected Pi cooling fan telemetry is unavailable')

    def read(self):
        # A separate watchdog process reads both Hailo sensors while the workload
        # owns its VDevice. A device/firmware/read failure aborts the workload.
        t=self.device.control.get_chip_temperature()
        flags=subprocess.check_output(['vcgencmd','get_throttled'],text=True,timeout=2)
        match=re.search(r'0x[0-9a-fA-F]+',flags)
        if not match:raise ValueError('Unreadable throttling flags')
        return dict(cpu_c=int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000,
                    npu0_c=float(t.ts0_temperature),npu1_c=float(t.ts1_temperature),
                    fan_pwm=int((self.fan/'pwm1').read_text()),
                    fan_rpm=int((self.fan/'fan1_input').read_text()),
                    throttled=int(match.group(),16))

    def close(self):self.device.release()


def sensor_worker(connection):
    sensors=None
    try:
        sensors=BoardSensors()
        while connection.recv()=='read':
            connection.send(('ok',sensors.read()))
    except Exception as e:
        try:connection.send(('error',f'{type(e).__name__}:{e}'))
        except (BrokenPipeError,EOFError):pass
    finally:
        if sensors is not None:sensors.close()
        connection.close()


class Sensors:
    """Keep potentially blocking driver reads outside the supervisor process."""
    def __init__(self):
        context=multiprocessing.get_context('spawn')
        self.connection,remote=context.Pipe()
        self.process=context.Process(target=sensor_worker,args=(remote,),daemon=True)
        self.process.start();remote.close()

    def read(self):
        self.connection.send('read')
        if not self.connection.poll(2):raise TimeoutError('telemetry_read_timeout')
        status,value=self.connection.recv()
        if status!='ok':raise RuntimeError(value)
        return value

    def close(self):
        try:self.connection.send('stop')
        except (BrokenPipeError,EOFError):pass
        self.process.join(1)
        if self.process.is_alive():self.process.kill();self.process.join(1)
        self.connection.close()


def terminate_group(process):
    if process.poll() is not None:return
    for sig,timeout in [(signal.SIGINT,3),(signal.SIGTERM,2),(signal.SIGKILL,2)]:
        try:os.killpg(process.pid,sig)
        except ProcessLookupError:return
        try:process.wait(timeout=timeout);return
        except subprocess.TimeoutExpired:pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--cpu-stop',type=float,default=65)
    p.add_argument('--npu-stop',type=float,default=65)
    p.add_argument('--cool-below',type=float,default=45)
    p.add_argument('--max-seconds',type=float,default=20)
    p.add_argument('--cooldown-timeout',type=float,default=180)
    p.add_argument('--min-rest',type=float,default=20)
    p.add_argument('command',nargs=argparse.REMAINDER)
    args=p.parse_args()
    command=args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:p.error('Provide a command after --')
    if not 30<=args.cool_below<min(args.cpu_stop,args.npu_stop)<=70:
        p.error('Require 30 <= cool-below < both stop limits <= 70 C')
    if max(args.cpu_stop,args.npu_stop)>70 or not 1<=args.max_seconds<=30:
        p.error('Stop limits must be <=70 C; chunk time must be 1..30 seconds')
    if not 10<=args.min_rest<=120 or not 30<=args.cooldown_timeout<=600:
        p.error('Rest must be 10..120 seconds, cooldown timeout 30..600 seconds')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if (args.output_dir/'telemetry.jsonl').exists():p.error('Use a new output directory; preserve previous telemetry')
    report=dict(status='NOT_STARTED',command=command,limits=vars(args).copy())
    report['limits']['output_dir']=str(args.output_dir)
    sensors=None;child=None;fan_bad_since=None;initial_flags=None
    telemetry=(args.output_dir/'telemetry.jsonl').open('w',buffering=1)

    def sample(phase):
        nonlocal fan_bad_since,initial_flags
        try:s=sensors.read()
        except Exception as e:raise RuntimeError(f'sensor_failure:{type(e).__name__}:{e}') from e
        s.update(phase=phase,unix_time=time.time())
        telemetry.write(json.dumps(s)+'\n');telemetry.flush();os.fsync(telemetry.fileno())
        reason=stop_reason(s,args.cpu_stop,args.npu_stop)
        if reason:raise RuntimeError(reason)
        if initial_flags is None:initial_flags=s['throttled']
        if ((s['throttled']>>16)&0xf)&~((initial_flags>>16)&0xf):
            raise RuntimeError('new_power_or_throttling_history_flag')
        if s['fan_pwm']>0 and s['fan_rpm']<=0:
            if fan_bad_since is None:fan_bad_since=time.monotonic()
            if time.monotonic()-fan_bad_since>=3:raise RuntimeError('fan_commanded_but_no_rpm')
        else:fan_bad_since=None
        return s

    def wait_cool(phase,rest):
        start=time.monotonic()
        while True:
            s=sample(phase)
            if max(s[k] for k in ['cpu_c','npu0_c','npu1_c'])<=args.cool_below and time.monotonic()-start>=rest:return
            if time.monotonic()-start>=args.cooldown_timeout:raise RuntimeError('cooldown_timeout')
            time.sleep(.5)

    try:
        sensors=Sensors();wait_cool('before',0)
        with (args.output_dir/'workload.log').open('w') as log:
            environment=os.environ.copy();environment['HAILO_GUARDED_RUN']='1'
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=True,env=environment)
            start=time.monotonic();report['status']='RUNNING'
            while True:
                sample('running')
                code=child.poll()
                if code is not None:break
                if time.monotonic()-start>=args.max_seconds:raise RuntimeError('chunk_time_limit')
                time.sleep(.5)
            report.update(workload_exit_code=code,workload_seconds=time.monotonic()-start,
                          status='COMPLETE' if code==0 else 'WORKLOAD_FAILED')
        wait_cool('after',args.min_rest)
    except (Exception,KeyboardInterrupt) as e:
        report.update(status='STOPPED',reason=str(e) or type(e).__name__)
        if child is not None:terminate_group(child)
    finally:
        if child is not None:report['workload_exit_code']=child.poll()
        telemetry.close()
        if sensors is not None:sensors.close()
        (args.output_dir/'guard-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if report['status']!='COMPLETE':raise SystemExit(2)


if __name__=='__main__':main()

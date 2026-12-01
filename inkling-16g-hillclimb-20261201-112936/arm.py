"""Run inside the reserved HIP container. Time the native Maya token protocol."""
import ctypes
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

out = Path('/arm')
cfg = json.loads((out/'config.json').read_text())
fixtures = json.loads(Path('/study/fixtures.json').read_text())
if cfg.get('calibration'):
    fixtures.update(json.loads(Path('/study/calibration-ids.json').read_text()))
hip = ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
free, total = ctypes.c_size_t(), ctypes.c_size_t()
def sample():
    if hip.hipMemGetInfo(ctypes.byref(free),ctypes.byref(total)) or not 15*2**30 < total.value < 17*2**30:
        raise RuntimeError('RX 9070 XT HIP memory probe failed')
    return (total.value-free.value)/2**20
if hip.hipInit(0):
    raise RuntimeError('HIP init failed')
start = time.monotonic()
peak = sample()
limit = cfg['cap_mib']
if peak >= 1024:
    raise RuntimeError('Expected an idle GPU before Maya startup')
cmd = ['/engine/maya-ik2','--model','/weights/Inkling-2-Mini-Abliterated-Aggressive-UD-Q4_K_XL.gguf','--serve',
       '--ctx',str(cfg['window']),'--chunk',str(cfg['chunk']),'--eos','200006','--drafting',cfg['draft']]
if cfg.get('binary') == 'mapped':
    cmd[0]='/opt/maya-ik2-mapped'
elif cfg.get('binary') == 'request-tier':
    cmd[0]='/study/kernels/request-tier'
elif cfg.get('binary')=='experiment':
    binary=Path('/study/kernels')/cfg['executable']
    if binary.parent != Path('/study/kernels') or hashlib.sha256(binary.read_bytes()).hexdigest()!=cfg['executable_sha256']:
        raise RuntimeError('Experimental executable digest mismatch')
    cmd[0]=str(binary)

use_dspark = cfg['draft']=='on' and cfg.get('dspark',True)
if use_dspark:
    cmd += ['--draft','/draft.gguf']
env = {**os.environ,'IK2_KV':'fp8','IK2_WARM':'/study/decode-profile.bin','IK2_ROOM_MB':str(cfg['room']),'IK2_LT_STORE':'/study/lt-picks.txt',**cfg['env']}
(out/'command.json').write_text(json.dumps({'argv':cmd,'env':{k:v for k,v in env.items() if k.startswith('IK2_')}},indent=2))
events = queue.Queue()
stopped = threading.Event()
fault = []
def watcher():
    global peak
    try:
        with (out/'memory.jsonl').open('w') as file:
            while not stopped.is_set():
                mib = sample()
                peak = max(mib,peak)
                print(json.dumps([time.time(),mib]),file=file,flush=True)
                if mib >= limit:
                    raise RuntimeError(f'board guard {mib:.0f} MiB >= {limit}')
                stopped.wait(.2)
    except BaseException as e:
        fault.append(str(e))
        events.put((time.monotonic(),None))
def pump():
    with (out/'protocol.log').open('w') as file:
        for line in engine.stdout:
            t=time.monotonic()
            print(line.rstrip(),file=file,flush=True)
            events.put((t,line.strip()))
    events.put((time.monotonic(),None))
def read(deadline):
    if fault:
        raise RuntimeError(fault[0])
    t,line = events.get(timeout=max(.05,deadline-time.monotonic()))
    if line is None:
        raise RuntimeError(fault[0] if fault else f'Engine exited ({engine.poll()})')
    return t,line
def send(line):
    engine.stdin.write(line+'\n')
    engine.stdin.flush()
def request(ids,cap):
    now=time.monotonic()
    send(f'GEN {cap} temperature=0 top_k=1 seed=42 '+','.join(map(str,ids)))
    deadline=now+max(180,len(ids)/3)
    times,tokens=[],[]
    while True:
        t,line=read(deadline)
        if line.startswith('T '):
            times.append(t-now)
            tokens.append(int(line.split()[1]))
        if line.startswith('ERR '):
            raise RuntimeError(line)
        if line.startswith('DONE '):
            _,gen,prompt,pp,dec,finish,kept,offered,cached,hits,picks=line.split()
            if int(prompt)!=len(ids) or int(gen)!=len(tokens) or finish=='cancel':
                raise RuntimeError(f'Invalid completion {line} ({len(tokens)} tokens received)')
            return dict(input=len(ids),output=len(tokens),ids=tokens,arrival_s=times,finish=finish,
                        cache=int(cached),engine_prefill_ms=float(pp),engine_decode_ms=float(dec),
                        prefill=len(ids)*1000/float(pp) if float(pp)>0 else None,
                        decode=(len(tokens)-1)/(times[-1]-times[0]) if len(tokens)>1 and times[-1]>times[0] else None,
                        ttft=times[0] if times else None,wall=t-now,kept=int(kept),offered=int(offered),hits=int(hits),picks=int(picks))
ready=False
identity={}
with (out/'stderr.log').open('w') as log:
    engine=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
    threading.Thread(target=pump,daemon=True).start()
    monitor=threading.Thread(target=watcher,daemon=True)
    monitor.start()
    try:
        while True:
            _,line=read(start+480)
            if line.startswith('INFO engine=ik2'):
                identity=dict(item.split('=',1) for item in line.split()[1:] if '=' in item)
            if line.startswith('READY '):
                assert int(line.split()[1])==cfg['window']
                ready=True
                break
        (out/'startup.json').write_text(json.dumps({'ready_s':time.monotonic()-start,'engine':identity}))
        if identity.get('kv')!='fp8' or identity.get('parallel')!='1' or identity.get('dspark')!=str(int(use_dspark)):
            raise RuntimeError(f'Maya selected different runtime settings: {identity}')
        if cfg['draft']=='on' and identity.get('lookup')!='1':
            raise RuntimeError(f'Prompt lookup was unavailable: {identity}')
        for name,cap in cfg['panel']:
            # The one-token reset shares no prefix with rendered chat. Require zero reuse on every measured request.
            request([17],1)
            result=request(fixtures[name],cap)
            result.update(case=name,peak_mib=peak)
            with (out/'samples.jsonl').open('a') as f:
                print(json.dumps(result),file=f)
            if result['cache']:
                raise RuntimeError(f'{name} reused {result["cache"]} input tokens')
    finally:
        if engine.poll() is None:
            if ready:
                try:
                    send('STOP')
                    send('QUIT')
                    engine.stdin.close()
                except BrokenPipeError:
                    pass
            else:
                engine.terminate()
            engine.wait(timeout=90)
        stopped.set()
        monitor.join()
        (out/'guard.json').write_text(json.dumps(dict(peak_mib=peak,limit_mib=limit,guard_errors=fault,returncode=engine.returncode)))

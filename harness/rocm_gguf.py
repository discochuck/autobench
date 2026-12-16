"""Bounded, serialized hill-climb with raw evidence, HIP watchdog, and restoration."""
import contextlib
import datetime
import http.client
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import bench_prompts as _bench_prompts
from .gguf_info import inventory

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT.parents[1]
CONTAINER = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')
AUX = 'inference-4b-hillclimb-sensor'
CANDIDATE = 'inference-4b-hillclimb-candidate'
BASE = 'http://127.0.0.1:8082'
MIB = 2**20
CTX = 262144
MODEL_FILE = 'Qwen3.5-4B-GLB-3D-Coder-MTP.Q8_0.gguf'
POWERCFG = '/mnt/c/Windows/System32/powercfg.exe'


def configure(*, root, model_root, ctx, aux, candidate):
    global ROOT, MODEL_ROOT, CTX, AUX, CANDIDATE
    ROOT = Path(root)
    MODEL_ROOT = Path(model_root)
    CTX = int(ctx)
    AUX = aux
    CANDIDATE = candidate


class InvalidOutput(RuntimeError):
    pass


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + '\n')


def log(*parts):
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(), *parts, flush=True)


def journal(message):
    with (ROOT / 'PLAN.md').open('a') as f:
        f.write('\n' + datetime.datetime.now(datetime.timezone.utc).isoformat() + ' ' + message + '\n')
    log(message)


def command(*args, timeout=120):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError('Command failed: ' + args[0] + ' ' + p.stderr[-4000:])
    return p.stdout


def api(path, body=None, timeout=10):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def power():
    if sys.platform == 'win32':
        exe = 'powercfg.exe'
    elif Path(POWERCFG).exists():
        exe = POWERCFG
    else:
        return 'unavailable: non-windows'
    try:
        return command(exe, '/getactivescheme', timeout=15).strip()
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return 'unavailable: powercfg failed'


def job_labels():
    job = os.environ.get('LABFLOW_JOB')
    return ['--label', 'labflow.job=' + job, '--label', 'autobench.labflow-job=' + job] if job else []


def sensor_command(name, image, path, flags):
    return ['docker', 'run', '--pull', 'never', '--rm', '--init', '-i', '--name', name,
            '--network', 'none', *job_labels(), *flags,
            '--entrypoint', 'python3', image, '-u', path, '--heartbeat']


def single_gpu(gpu=None):
    val = '' if gpu is None else str(gpu).strip()
    if val in ('', 'default'):
        masks = {os.environ[key].strip() for key in GPU_KEYS if key in os.environ}
        if not masks:
            return 'default'
        if len(masks) != 1:
            raise ValueError('Conflicting GPU visibility settings')
        val = masks.pop()
    if not val.isascii() or not val.isdigit():
        raise ValueError(f'Unsupported GPU selection for single-GPU ROCm container: {val!r}')
    return val


GPU_KEYS = ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')


def gpu_env_flags(gpu=None):
    val = single_gpu(gpu)
    if val == 'default':
        return []
    return [arg for key in GPU_KEYS for arg in ('-e', f'{key}={val}')]


def rocm_sensor_command(name, image, output, *, native_linux=False, gpu=None):
    devices = (['--device', '/dev/kfd', '--device', '/dev/dri', '--group-add', 'video', *gpu_env_flags(gpu)]
               if native_linux else ['--device', '/dev/dxg', '-e', 'HSA_ENABLE_DXG_DETECTION=1',
                                     '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro'])
    return sensor_command(name, image, f'/models/{output.name}/memprobe.py', [
        '--memory', '2g', '--memory-swap', '2g', *devices, '-v', f'{output}:/models/{output.name}:ro',
    ])


def spawn_sensor(cmd, output):
    with (output / 'sensor.stderr').open('w') as stderr:
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True)


def stop_sensor(process, watch):
    if watch:
        watch.done.set()
    if process is None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    if watch:
        watch.reader.join(timeout=2)
    if process.stdin is not None:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
    process.stdout.close()


class Watch:
    startup_timeout = 15
    sample_timeout = 10

    def __init__(self, process):
        self.process, self.last, self.error = process, None, None
        self.lock = threading.Lock()
        self.responses = set()
        self.sockets = set()
        self.samples = []
        self.done = threading.Event()
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        self.timer = threading.Thread(target=self.check_stale, daemon=True)
        self.timer.start()

    def trip(self, reason):
        with self.lock:
            if not self.error:
                self.error = reason
                log('WATCHDOG', reason)
            responses = list(self.responses)
            sockets = list(self.sockets)
        for response in responses:
            try:
                response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
            except (AttributeError, OSError):
                pass
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except (AttributeError, OSError):
                pass

    def parse_sample(self, line):
        return json.loads(line)

    def read(self):
        try:
            for line in self.process.stdout:
                row = self.parse_sample(line)
                if row is None:
                    continue
                if self.process.stdin is not None:
                    self.process.stdin.write('\n')
                    self.process.stdin.flush()
                with self.lock:
                    self.samples.append(row)
                    self.last = time.monotonic()
                with (ROOT / 'memory.jsonl').open('a') as f:
                    f.write(json.dumps(row) + '\n')
                if row['gpu_free'] < 128*MIB:
                    self.trip('GPU free memory below 128 MiB screening reserve')
                if row['host_available'] < 2048*MIB:
                    self.trip('Host available memory below 2048 MiB')
            if not self.done.is_set():
                self.trip('Memory probe exited unexpectedly')
        except Exception as e:
            if not self.done.is_set():
                self.trip('Memory probe failure: ' + repr(e))

    def check_stale(self):
        started = time.monotonic()
        while not self.done.wait(1):
            grace = self.startup_timeout if self.last is None else self.sample_timeout
            if time.monotonic() - (self.last or started) > grace:
                self.trip(f'Memory probe stale for more than {grace} seconds')
                return

    def check(self):
        if self.last is not None and time.monotonic() - self.last > self.sample_timeout:
            self.trip(f'Memory probe stale for more than {self.sample_timeout} seconds')
        if self.error:
            raise RuntimeError(self.error)
        if self.last is None:
            raise RuntimeError('Memory sensor not ready')

    def summary(self, start):
        with self.lock:
            rows = self.samples[start:] or self.samples[-1:]
        if not rows:
            raise RuntimeError('Missing memory samples for run')
        return {'samples':len(rows), 'gpu_peak_used_mib':max((r['gpu_total']-r['gpu_free'])/MIB for r in rows),
                'gpu_min_free_mib':min(r['gpu_free']/MIB for r in rows),
                'host_min_available_mib':min(r['host_available']/MIB for r in rows),
                'full_benchmark_headroom_passed':all(r['gpu_free'] >= 256*MIB for r in rows)}


@contextlib.contextmanager
def open_watched_request(watch, url, data, headers, timeout=1800):
    watch.check()
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    path = (parsed.path or '/') + (f'?{parsed.query}' if parsed.query else '')
    conn_cls = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=min(timeout, 15))
    sock = None
    try:
        conn.connect()
        sock = conn.sock
        sock.settimeout(timeout)
        with watch.lock:
            if watch.error:
                raise RuntimeError(watch.error)
            watch.sockets.add(sock)
        conn.request('POST', path, body=data, headers=headers)
        response = conn.getresponse()
        if response.status >= 400:
            raise urllib.error.HTTPError(url, response.status, response.reason, response.headers, None)
        watch.check()
        yield response
    except (OSError, http.client.HTTPException):
        if watch.error:
            raise RuntimeError(watch.error)
        raise
    finally:
        if sock is not None:
            with watch.lock:
                watch.sockets.discard(sock)
        conn.close()


def streaming(tokens, count, watch, *, ignore_eos=False):
    watch.check()
    payload = dict(prompt=tokens, n_predict=count, temperature=0, seed=42,
                   stream=True, cache_prompt=False, ignore_eos=ignore_eos,
                   top_k=20, top_p=.95, min_p=0)
    start, first, pieces, last = time.monotonic(), None, [], {}
    with open_watched_request(watch, BASE + '/completion', json.dumps(payload).encode(),
                              {'Content-Type': 'application/json'}, timeout=1800) as response:
        for line in response:
            watch.check()
            if not line.startswith(b'data:'):
                continue
            event = json.loads(line[5:])
            if 'error' in event:
                raise RuntimeError(str(event['error']))
            if event.get('content'):
                first = first or time.monotonic()
                pieces.append(event['content'])
            if event.get('stop'):
                last = event
    watch.check()
    text, timings = ''.join(pieces), last.get('timings', {})
    if not last or not timings.get('predicted_n') or first is None:
        raise RuntimeError('Completion missing output or final server token timing')
    return {'text':text, 'timings':timings, 'ttft_s':first-start,
            'wall_s':time.monotonic()-start, 'stop_type':last.get('stop_type'),
            'truncated':last.get('truncated'), 'tokens_evaluated':last.get('tokens_evaluated'),'native_final':last}


def replace_arg(args, key, value):
    args = list(args)
    if key in args:
        args[args.index(key)+1] = str(value)
    else:
        args += [key, str(value)]
    return args


class Experiment:
    def __init__(self):
        self.before = json.loads(command('docker','inspect',CONTAINER))[0]
        self.image = self.before['Image']
        self.base = json.loads((ROOT/'configs/baseline.json').read_text())
        self.watch = None
        self.ordinal = 0
        self.current = None
        self.prepared = False
        self.rows = []

    def create(self, name, args, entrypoint, port=False):
        h, c = self.before['HostConfig'], self.before['Config']
        cmd = ['docker','run','-d','--name',name,'--memory',str(h['Memory']),
               '--memory-swap',str(h['MemorySwap']),'--shm-size',str(h['ShmSize']),
               '--log-opt','max-size=10m','--log-opt','max-file=3', *job_labels()]
        for d in h['Devices']:
            cmd += ['--device',d['PathOnHost']+':'+d['PathInContainer']+':'+d['CgroupPermissions']]
        for mount in self.before['Mounts']:
            if mount['Type'] != 'bind':
                raise RuntimeError('Unexpected mount type')
            cmd += ['--mount',f"type=bind,src={mount['Source']},dst={mount['Destination']}" + (',readonly' if not mount['RW'] else '')]
        for env in c['Env']:
            cmd += ['-e',env]
        if port:
            cmd += ['-p','127.0.0.1:8082:8080']
        cmd += ['--entrypoint',entrypoint,self.image,*args]
        command(*cmd)

    def start_sensor(self):
        path = '/models/' + str(ROOT.relative_to(MODEL_ROOT)) + '/memprobe.py'
        cmd = self.sensor_command(path)
        self.probe = spawn_sensor(cmd, ROOT)
        self.watch = Watch(self.probe)
        deadline = time.monotonic() + 15
        while self.watch.last is None and time.monotonic() < deadline:
            if self.watch.error:
                raise RuntimeError(self.watch.error)
            time.sleep(.1)
        self.watch.check()

    def sensor_command(self, path):
        h, c = self.before['HostConfig'], self.before['Config']
        cmd = ['--memory', str(h['Memory']), '--memory-swap', str(h['MemorySwap']),
               '--shm-size', str(h['ShmSize'])]
        for d in h['Devices']:
            cmd += ['--device', d['PathOnHost'] + ':' + d['PathInContainer'] + ':' + d['CgroupPermissions']]
        for mount in self.before['Mounts']:
            if mount['Type'] != 'bind':
                raise RuntimeError('Unexpected mount type')
            cmd += ['--mount', f"type=bind,src={mount['Source']},dst={mount['Destination']}" + (',readonly' if not mount['RW'] else '')]
        for env in c['Env']:
            cmd += ['-e', env]
        return sensor_command(AUX, self.image, path, cmd)

    def stop_candidate(self):
        if self.current is None:
            return
        if subprocess.run(['docker','inspect',CANDIDATE],capture_output=True).returncode:
            self.current=None
            return
        deadline=time.monotonic()+180
        while True:
            try:
                busy=any(s.get('is_processing') for s in api('/slots'))
            except Exception:
                state=command('docker','inspect',CANDIDATE,'--format','{{.State.Running}}').strip()
                if state=='false':break
                busy=False
            if not busy:break
            if time.monotonic()>deadline:
                raise RuntimeError('Requests did not drain; refusing to stop mid-batch')
            time.sleep(1)
        p=subprocess.run(['docker','logs',CANDIDATE],capture_output=True,text=True)
        (ROOT/f"server-{self.ordinal:02}-{self.current['name']}.log").write_text(p.stdout+p.stderr)
        command('docker','stop','-t','120',CANDIDATE,timeout=140)
        command('docker','rm',CANDIDATE)
        self.current=None

    def start(self, config):
        self.stop_candidate()
        self.watch.check()
        self.ordinal+=1
        self.current=config
        t=time.monotonic()
        self.create(CANDIDATE,config['args'],'/app/llama-server',True)
        deadline=time.monotonic()+180
        while True:
            self.watch.check()
            try:
                if api('/health',timeout=2).get('status')=='ok':break
            except Exception:
                pass
            if command('docker','inspect',CANDIDATE,'--format','{{.State.Running}}').strip()=='false':
                p=subprocess.run(['docker','logs',CANDIDATE],capture_output=True,text=True)
                raise RuntimeError('Candidate exited: '+(p.stdout+p.stderr)[-4000:])
            if time.monotonic()>deadline:
                raise RuntimeError('Candidate readiness timeout')
            time.sleep(1)
        startup=time.monotonic()-t
        if api('/props')['default_generation_settings']['n_ctx']!=CTX:
            raise RuntimeError('Context allocation changed')
        return startup

    def template(self, text):
        prompt=api('/apply-template',{'messages':[{'role':'user','content':text}],
                    'chat_template_kwargs':{'enable_thinking':False}}, timeout=60)['prompt']
        return api('/tokenize',{'content':prompt,'add_special':False,'parse_special':True}, timeout=60)['tokens']

    def prepare(self, custom_prompts=None):
        skill = _bench_prompts
        texts = list(custom_prompts) if custom_prompts else list(skill.PROMPTS[:6])
        write('prompt-texts.json',texts)
        self.panels=[self.template(p) for p in texts]
        self.prefills={}
        for length in (4096,8192):
            prompt,_=skill.document(length,seed=length)
            tokens=self.template(prompt)
            self.prefills[str(length)]=tokens[:length]
        self.short=self.template('Reply with the single word: ready')
        self.skill=skill
        write('prompts.json',{'panel':self.panels,'prefills':self.prefills,'short':self.short})
        self.prepared=True

    def measure(self, config, label):
        memory_start=len(self.watch.samples)
        before_power=power()
        started=time.time()
        startup=self.start(config)
        if not self.prepared:self.prepare()
        streaming(self.panels[0],32,self.watch)
        streaming(self.short,8,self.watch)
        short_samples=[streaming(self.short,8,self.watch) for _ in range(6)]
        short_ttft=statistics.median(r['ttft_s'] for r in short_samples)
        samples=[]
        for index,prompt in enumerate(self.panels):
            row=streaming(prompt,192,self.watch,ignore_eos=True)
            if self.skill.looping(row['text']):
                write(f'invalid-output-{label}-{index}.json',row)
                raise InvalidOutput('Looping output in decode panel')
            samples.append(row)
            log('SAMPLE',label,index+1,round(row['timings']['predicted_per_second'],3))
        prefills={}
        for length,tokens in self.prefills.items():
            streaming(tokens,1,self.watch)  # discard shape warm-up; still no prefix reuse
            probes=[streaming(tokens,1,self.watch) for _ in range(3)]
            if any(row['timings'].get('cache_n',0) for row in probes):
                raise RuntimeError('Prefill unexpectedly reused cached prompt')
            prefills[length]={'samples':probes,'timings':{'prompt_per_second':statistics.median(
                row['timings']['prompt_per_second'] for row in probes)}}
        after_power=power()
        if before_power!=after_power:
            raise RuntimeError('Power scheme changed during run')
        row={'config':config['name'],'label':label,'started_at':started,'startup_s':startup,
             'c1_decode':statistics.median(r['timings']['predicted_per_second'] for r in samples),
             'samples':samples,'short_samples':short_samples,'ttft_short_s':short_ttft,'prefills':prefills,
             'power_scheme':before_power,'memory':self.watch.summary(memory_start),'ok':True}
        self.rows.append(row)
        with (ROOT/'ledger.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write('progress.json',{'stage':'screening','last':{k:row[k] for k in ('config','label','c1_decode','memory')},
                               'completed_runs':len(self.rows)})
        journal(f"{label}: c1 median {row['c1_decode']:.3f} tok/s; min free GPU {row['memory']['gpu_min_free_mib']:.1f} MiB")
        return row

    def long_gate(self, config):
        if self.current['name']!=config['name']:
            self.start(config)
        results=[]
        for target in (CTX//2,int(CTX*.98)):
            guess=target
            for _ in range(6):
                prompt,codes=self.skill.document(guess,seed=target)
                tokens=self.template(prompt)
                if abs(len(tokens)-target)<=target*.005:break
                guess=max(100,int(guess*target/len(tokens)))
            if len(tokens)+128>CTX:
                raise RuntimeError('Long-context prompt exceeds allocated context')
            journal(f"Long-context retrieval starting: {len(tokens)} actual input tokens")
            write(f'long-prompt-{target}.json',{'tokens':tokens,'expected_codes':codes,'seed':target,'word_budget':guess})
            memory_start=len(self.watch.samples)
            row=streaming(tokens,128,self.watch)
            observed=re.findall(r'\b[A-Z0-9]{8}\b',row['text'])
            passed=observed==codes and not row.get('truncated')
            results.append({'target':target,'input_tokens':len(tokens),'expected_codes':codes,
                            'observed_codes':observed,'passed':passed,'response':row,'memory':self.watch.summary(memory_start)})
            write('long-context.json',results)
            journal(f"Long-context retrieval: {'PASS' if passed else 'FAIL'} at {len(tokens)} tokens")
        return results

    def close(self):
        if self.watch and self.watch.error:
            self.watch.trip(self.watch.error)
        try:
            self.stop_candidate()
        finally:
            stop_sensor(getattr(self, 'probe', None), self.watch)


def theory(info, hw):
    md=info['metadata'];arch=md['general.architecture']
    heads=md.get(arch+'.attention.head_count_kv',0)
    kd=md.get(arch+'.attention.key_length',md.get(arch+'.embedding_length',0)/md.get(arch+'.attention.head_count',1))
    vd=md.get(arch+'.attention.value_length',kd)
    kv=len(info['full_attention_layers'])*heads*(kd+vd)*34/32
    draft_kv=len(info['draft_full_attention_layers'])*heads*(kd+vd)*34/32
    bw=statistics.median(hw['copy_traffic_gbs'])
    peak=statistics.median(hw['fp16_tflops']['8192'])
    forward=info['short_forward_weight_bytes']
    ceiling=bw*1e9/forward
    scenarios=[]
    for drafts in (0,1,2,3,4):
        traffic=forward+drafts*(info['draft_layer_bytes']+info['head_bytes'])
        scenarios.append({'drafts':drafts,'weight_bytes_per_step':traffic,
             'accepted_length_range':[1,drafts+1],
             'short_decode_range_toks':[bw*1e9/traffic,bw*1e9*(drafts+1)/traffic]})
    inputs={'bandwidth_gbs':bw,'peak_tflops':peak,'mfu':.5,
            'dense_gb':(forward-info['head_bytes'])/1e9,'lm_head_gb':info['head_bytes']/1e9,
            'experts_gb':0,'active_params_b':info['trunk_params']/1e9,
            'attn_layers':len(info['full_attention_layers']),
            'attn_heads':md.get(arch+'.attention.head_count',0),'head_dim':kd,
            'kv_bytes_per_token':kv,'draft_layer_gb':info['draft_layer_bytes']/1e9,
            'draft_head_gb':info['head_bytes']/1e9,
            'contexts':[4096,8192,CTX//2,int(CTX*.98)],'concurrency':[1]}
    write('ceiling-input.json',inputs)
    write('ceilings.json',{'no_spec_short_decode_toks':ceiling,'speculation_scenarios':scenarios,
                          'target_kv_bytes_per_token':kv,'draft_kv_bytes_per_token':draft_kv,
                          'bandwidth_gbs':bw,'fp16_peak_tflops':peak,
                          'limitations':['Acceptance-dependent speculation estimates, not guaranteed physical bounds',
                          'Recurrent-state traffic, dequantization efficiency, and full verification-query KV traffic not separately modeled',
                          'Copy bandwidth counts both read and write memory traffic']})
    (ROOT/'THEORY.md').write_text(f"""# Measured hardware and acceptance-dependent ceilings

Pinned runtime and exact tensor inventory: `inventory.json`, `model-tensors.json`.
128 MiB D2D copy buffers, seven trials, 20 copies per trial; traffic bandwidth
counts read plus write bytes: median {bw:.2f} GB/s.
8192-cubed FP16 rocBLAS GEMM with FP32 accumulation: median {peak:.2f} TFLOPS.
Target forward weight traffic: {forward/1e9:.6f} GB, including the tied output head.
MTP layer weights: {info['draft_layer_bytes']/1e9:.6f} GB; shared output head:
{info['head_bytes']/1e9:.6f} GB read per draft.
No-speculation short-context bandwidth estimate: {ceiling:.2f} tokens/s.
Target KV: {kv:.0f} bytes per context token across {len(info['full_attention_layers'])} full-attention layers.
Draft KV: {draft_kv:.0f} additional bytes per context token when MTP is enabled.

For k drafts and accepted length a, weight-traffic estimate is
(target_bytes + k * (draft_layer_bytes + head_bytes)) / a per emitted token.
The accepted-length scenarios in `ceilings.json` span 1 through k+1; they do not
assume successful speculation. Report measured acceptance counters separately.
The no-speculation estimate is not a ceiling for a speculative run.

Recurrent-state traffic, quantized kernels, verification-query KV reuse, scheduling,
and cache effects are not separately modeled. Prefill uses 50% of measured GEMM
throughput with approximate trunk/attention FLOPs; omitted hybrid terms make it
optimistic. These are practical estimates, not guaranteed physical bounds.
""")


def assess(trial, left, right):
    from autobench_stats import DEFAULT_DELTAS
    dec_min = 1.0 - DEFAULT_DELTAS['decode']['delta']
    pre_min = 1.0 - DEFAULT_DELTAS['prefill']['delta']
    ttft_max = 1.0 + DEFAULT_DELTAS['ttft']['delta']
    ratios=[trial['c1_decode']/control['c1_decode'] for control in (left,right)]
    regressions=[]
    for metric in ('4096','8192'):
        if any(trial['prefills'][metric]['timings']['prompt_per_second'] < pre_min*control['prefills'][metric]['timings']['prompt_per_second'] for control in (left,right)):
            regressions.append('prefill_'+metric)
    if any(trial['ttft_short_s'] > ttft_max*control['ttft_short_s'] for control in (left,right)):
        regressions.append('ttft_short')
    equivalent=all(a['text']==b['text'] for a,b in zip(trial['samples'],right['samples']))
    return {'speed_ratios':ratios,'regressions':regressions,
            'greedy_panel_equivalent':equivalent,
            'accepted':min(ratios)> (1.0 + (1.0 - dec_min)) and not regressions and equivalent}


def main():
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('Run through autobench or labflow (AUTOBENCH_LEASE required)')
    e=Experiment()
    write('inventory.json',{'model':'glb-3d-coder','image':e.image,'baseline':e.base,
          'context_tokens':CTX,'memory_cap_bytes':e.before['HostConfig']['Memory'],
          'screening_gpu_reserve_mib':128,'qualification_gpu_reserve_mib':256,'host_available_min_mib':2048,
          'cpu':command('lscpu'),'power_scheme':power(),
          'known_limits':['WSL exposes limited real-time GPU clock and background Windows GPU activity telemetry',
                          'Global GPU memory includes desktop and sensor context; conservative accounting']})
    info=inventory(MODEL_ROOT/MODEL_FILE)
    arch=info['metadata']['general.architecture']
    n_mtp=info['metadata'].get(arch+'.nextn_predict_layers',0)
    first_mtp=info['metadata'][arch+'.block_count']-n_mtp
    draft_tensors=[r for r in info['tensors'] if (match:=re.match(r'blk\.(\d+)\.',r['name'])) and int(match.group(1))>=first_mtp]
    info['draft_layer_bytes']=sum(r['stored_bytes'] for r in draft_tensors)
    info['draft_full_attention_layers']=[x for x in info['full_attention_layers'] if x>=first_mtp]
    info['full_attention_layers']=[x for x in info['full_attention_layers'] if x<first_mtp]
    info['short_forward_weight_bytes']-=info['draft_layer_bytes']
    info['trunk_params']-=sum(r['elements'] for r in draft_tensors)
    write('model-tensors.json',info)
    write('manifest.json',{'runtime_image':e.image,'weight_file':MODEL_FILE,
          'weight_bytes':(MODEL_ROOT/MODEL_FILE).stat().st_size,
          'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [*ROOT.glob('*.py'),ROOT/'hardware.cpp',ROOT/'configs/baseline.json',ROOT/'preset.json']},
          'original_container_command':e.before['Config']['Cmd'],
          'runtime_image_sha_is_authoritative':True})
    journal('Coverage audit excludes previously tuned 27B, 9B, and Sage. First hill-climb for the 4B GLB/3D coder. Preserve Q8_0 weights, Q8_0 K/V, 262144 context, and daily deployment.')
    baseline=e.base
    best=baseline
    decisions=[]
    try:
        command('docker','stop','-t','120',CONTAINER,timeout=140)
        e.start_sensor()
        source='/models/'+str(ROOT.relative_to(MODEL_ROOT))+'/hardware.cpp'
        command('docker','exec',AUX,'hipcc','--offload-arch=gfx1201',source,'-I/opt/rocm/include',
                '-L/opt/rocm/lib','-lrocblas','-Wl,-rpath,/opt/rocm/lib','-O3','-o','/tmp/hardware',timeout=180)
        hw=json.loads(command('docker','exec',AUX,'/tmp/hardware',timeout=180))
        write('hardware.json',hw);theory(info,hw)
        journal('Hardware measurements and acceptance-dependent MTP ceilings complete; beginning baseline.')
        left=e.measure(best,'control-0')
        failed_groups=0
        groups=[('mtp',[('mtp1','--spec-draft-n-max','1'),('mtp2','--spec-draft-n-max','2'),
                        ('mtp4','--spec-draft-n-max','4'),('mtp-off','--spec-type','none')]),
                ('sampler',[('backend-sampling','--backend-sampling',None)]),
                ('microbatch',[('ubatch1024','--ubatch-size','1024')]),
                ('threads',[('threads4','--threads','4')])]
        for group,variants in groups:
            improved_group=False
            for lever,key,value in variants:
                if value is not None and key in best['args'] and best['args'][best['args'].index(key)+1]==value:
                    continue
                args=best['args']+[key] if value is None else replace_arg(best['args'],key,value)
                candidate={'name':best['name']+'-'+lever,'args':args}
                write('configs/'+candidate['name']+'.json',candidate)
                try:
                    trial=e.measure(candidate,'candidate-'+lever)
                except Exception as error:
                    if e.watch.error:raise
                    journal('Candidate did not yield valid measurements: '+lever+' '+repr(error))
                    decisions.append({'group':group,'lever':lever,'candidate':candidate['name'],'accepted':False,
                                      'outcome':'model_output_failure' if isinstance(error,InvalidOutput) else 'infrastructure_failure','error':repr(error)})
                    write('decisions.json',decisions)
                    left=e.measure(best,'control-after-invalid-'+lever)
                    continue
                right=e.measure(best,'control-after-'+lever)
                assessment=assess(trial,left,right)
                decision={'group':group,'lever':lever,'candidate':candidate['name'],
                          'controls':[left['label'],right['label']],**assessment,'outcome':'measured'}
                accepted=assessment['accepted']
                if accepted:
                    repeat=e.measure(candidate,'confirm-'+lever)
                    after=e.measure(best,'control-confirm-'+lever)
                    confirmation=assess(repeat,right,after)
                    accepted=confirmation['accepted']
                    decision['accepted']=accepted;decision['confirmation']=confirmation
                    decision['confirmation_c1']=repeat['c1_decode']
                    if accepted:
                        best=candidate;improved_group=True
                        left=e.measure(best,'new-best-control-'+lever)
                    else:left=after
                else:left=right
                decisions.append(decision);write('decisions.json',decisions)
                journal(('ACCEPT provisional ' if accepted else 'REJECT ')+lever+': '+json.dumps(decision))
            failed_groups=0 if improved_group else failed_groups+1
            journal(f'Completed lever group {group}; consecutive unsuccessful groups: {failed_groups}')
            if failed_groups>=3:
                journal('Configuration plateau: three distinct lever groups failed to qualify an improvement.')
                break
        gates=e.long_gate(best)
        long_ok=len(gates)==2 and all(g['passed'] for g in gates)
        final={'name':best['name'],'args':best['args'],'image':e.image,
               'changed_from_baseline':best['name']!='baseline','long_context_passed':long_ok,
               'hillclimb_stability_qualified':long_ok and all(g['memory']['full_benchmark_headroom_passed'] for g in gates),
               'qualified_for_deployment':False,
               'reason':'Original daily server restored. Deployment remains subject to full quality/screening and review gates.'}
        write('best-config.json',final)
        write('summary.json',{'model':'glb-3d-coder','context_tokens':CTX,'baseline_c1':e.rows[0]['c1_decode'],
                             'best_config':final,'decisions':decisions,
                             'runs':[{'config':r['config'],'label':r['label'],'c1_decode':r['c1_decode'],
                                      'memory':r['memory']} for r in e.rows],
                             'long_context_passed':long_ok})
        write('progress.json',{'stage':'completed','runs':len(e.rows),'long_context_passed':long_ok,
                               'best':best['name'],'deployment_changed':False})
        journal('4B hill-climb complete; remove temporary containers and restore the original daily server through labflow.')
    except BaseException as error:
        write('failure.json',{'error':repr(error),'time':time.time()})
        journal('Run stopped: '+repr(error))
        raise
    finally:
        e.close()


if __name__=='__main__':
    main()

import json, secrets, subprocess, tempfile, time, threading, queue
from pathlib import Path
import sys
sys.path.insert(0, '/home/uv/models/amd-llm/t3-integration/pi-maya')
from support import MODEL, backend_get

def main():
    proof={'model':'maya-local/'+MODEL,'transport':'Pi RPC through local gateway','gpu':'RX 9070 XT','context':131072}
    with tempfile.TemporaryDirectory(prefix='pi-maya-smoke-') as temp:
        nonce=secrets.token_hex(4).upper()
        (Path(temp)/'station.txt').write_text('Cedar station code: '+nonce+'\n')
        child=subprocess.Popen([str(Path.home()/'.local/bin/pi'),'--mode','rpc','--no-session','--no-mcp','--no-extensions','--no-skills','--tools','read','--model','maya-local/'+MODEL,'--thinking','off'],
                               cwd=temp,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        pending=queue.Queue()
        def reader():
            for line in child.stdout:
                try:pending.put(json.loads(line))
                except ValueError: pass
        threading.Thread(target=reader,daemon=True).start()
        def send(t,**fields):
            child.stdin.write(json.dumps({'type':t,**fields})+'\n');child.stdin.flush()
        def response(command):
            while True:
                item=pending.get(timeout=40)
                if item.get('command')==command and item.get('type')=='response':
                    assert item['success'],item
                    return item['data']
        def prompt(message):
            send('prompt',message=message)
            seen=[];answer=''
            while True:
                item=pending.get(timeout=270)
                if item.get('type')=='tool_execution_start':
                    seen.append({'name':item['toolName'],'args':item.get('args')})
                if item.get('type')=='message_end' and item['message'].get('role')=='assistant':
                    msg=item['message']
                    if msg.get('stopReason') in ('error','aborted'):raise RuntimeError(str(msg.get('errorMessage','Provider error'))[:1500])
                    answer=''.join(c['text'] for c in msg['content'] if c['type']=='text').strip()
                if item.get('type')=='agent_end':return answer,seen
        try:
            send('get_available_models')
            models=response('get_available_models')['models']
            assert any(m['provider']=='maya-local' and m['id']==MODEL and m['contextWindow']==131072 for m in models)
            send('get_state')
            state=response('get_state')
            assert state['model']['id']==MODEL, state['model']['id']
            print('Pi RPC selected '+proof['model'],flush=True)
            answer,_=prompt('What is 17 + 25? Reply with only the number.')
            assert answer=='42',repr(answer)
            print('Pi streamed the correct arithmetic answer.',flush=True)
            h=backend_get('/health');assert h['model']==MODEL and h['max_context']==131072
            proof['health']={k:h[k] for k in ('model','max_context','status')}
            code,tools=prompt('Use the read tool to open station.txt from the current directory. Reply only with the Cedar station code from that file.')
            assert code==nonce and any(t['name']=='read' for t in tools),(code,tools)
            proof.update(arithmetic=answer, tool='read', actual_tool_calls=tools, exact_file_answer=True)
            print('Pi completed an actual file-read tool call and returned the exact generated code.',flush=True)
            (Path(__file__).resolve().parent/'pi-smoke.json').write_text(json.dumps(proof,indent=2)+'\n')
        finally:
            child.terminate()
            try:child.wait(timeout=8)
            except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':main()

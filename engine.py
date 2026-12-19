"""Private, empty SolidCraft session. All operations use the installed native MCP server."""
from pathlib import Path
import subprocess as sp,sys,json,threading,time,shutil
import os
exe=Path(os.getenv('LOCALCAD_SOLIDCRAFT_CLI') or shutil.which('solidcraft-cli')
         or Path(os.getenv('ProgramFiles','C:/Program Files'))/'SolidCraft'/'solidcraft-cli.exe')
def save(p,o):p.write_text(json.dumps(o,indent=2,ensure_ascii=False),encoding='utf8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
class Engine:
    def __init__(self,d):
        self.d=d;self.i=0
        with (d/'engine.log').open('ab') as log:
            self.p=sp.Popen([str(exe.with_name('solidcraft.exe')),'--cli','mcp','--headless','--allow-path',str(d.resolve()),'--compact','--structured','--all-tools'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=log,cwd=d,creationflags=sp.CREATE_NO_WINDOW)
        self.send('initialize',dict(protocolVersion='2025-03-26',capabilities={},clientInfo=dict(name='HermesLocalCAD',version='1.0')))
        self.send('notifications/initialized',{},True)
        self.tools=self.send('tools/list',{})['tools']
        save(d/'native-tools.json',self.tools)
    def send(self,method,params,note=False):
        self.i+=1
        msg=dict(jsonrpc='2.0',method=method,params=params)
        if not note:msg['id']=self.i
        self.p.stdin.write((json.dumps(msg)+'\n').encode());self.p.stdin.flush()
        if note:return
        timer=threading.Timer(210,self.p.terminate);timer.start()
        try:
            while True:
                line=self.p.stdout.readline()
                if not line:raise RuntimeError('Native session ended. See engine.log')
                resp=json.loads(line)
                if resp.get('id')==self.i:
                    if 'error' in resp:raise ValueError(str(resp['error'])[:600])
                    return resp['result']
        finally:timer.cancel()
    def call(self,tool_name,/,**kw):return self.send('tools/call',dict(name=tool_name,arguments=kw))
    def close(self):
        try:self.p.stdin.close()
        except OSError:pass
        try:self.p.wait(timeout=6)
        except sp.TimeoutExpired:self.p.terminate();self.p.wait(timeout=6)
        finally:self.p.stdout.close()

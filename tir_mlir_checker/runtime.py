"""Snapshot verified input for an isolated official verifier."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from .trace_io import InputError


def request_verification(group, *, timeout, tir_backend, mlir_backend, ir_python=None, tir_python=None):
    if type(timeout) is not int or not 1 <= timeout <= 3600:
        raise InputError('timeout 必须是 1–3600 范围内的整数')
    with tempfile.TemporaryDirectory(prefix='tir-mlir-worker-') as directory:
        work=Path(directory)
        trace=work/'trace'
        trace.mkdir()
        stages=[]
        for record in group.stages:
            filename=record['id']+('.tir' if record['kind']=='tir' else '.mlir')
            raw=group.text[record['id']].encode()
            (trace/filename).write_bytes(raw)
            stages.append({'id':record['id'],'file':filename,'sha256':hashlib.sha256(raw).hexdigest(),
                           'bytes':len(raw),'lines':len(raw.splitlines())})
        objects = group.metadata.get('tir_objects',{})
        for entry in objects.values():
            (trace/entry['file']).parent.mkdir(parents=True,exist_ok=True)
            (trace/entry['file']).write_bytes((group.root/entry['file']).read_bytes())
        (trace/'manifest.json').write_text(json.dumps({'schema_version':1,'stages':stages,
            'tir_objects':objects,
            'mlir_environment':group.metadata.get('mlir_environment',{})}))
        request = {'trace': str(trace), 'tir_backend': tir_backend, 'mlir_backend': mlir_backend}
        request_file,response_file=work/'request.json',work/'response.json'
        request_file.write_text(json.dumps(request))
        env=dict(os.environ)
        package_root=str(Path(__file__).resolve().parent.parent)
        env['PYTHONPATH']=package_root+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        env['PYTHONDONTWRITEBYTECODE']='1'
        command=[str(ir_python or tir_python or sys.executable),'-B','-m','tir_mlir_checker.worker',str(request_file),str(response_file)]
        try:
            proc=subprocess.Popen(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                  start_new_session=True)
        except OSError as exc:
            return {'status':'unsupported','executed':False,'reason':f'配置的 Python 不可执行：{exc}',
                    'failure_kind':'python_unavailable'}
        try:
            stdout,stderr=proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            result = {'status':'error','executed':False,'reason':f'隔离结构校验超过 {timeout}s，子进程已终止',
                      'failure_kind':'timeout'}
        else:
            if proc.returncode!=0 or not response_file.is_file():
                result = {'status':'error','executed':False,'reason':'隔离结构校验进程异常退出，不能记为算子数值不一致',
                          'worker_returncode':proc.returncode,'stderr':stderr[-12000:]}
            else:
                result=json.loads(response_file.read_text())
            if stderr:
                result['worker_stderr']=stderr[-20000:]
            if stdout:
                result['worker_stdout']=stdout[-20000:]
        return result

"""Run only official structural verification in the selected Python process."""
import contextlib
import io
import json
from pathlib import Path
import sys
import traceback

from .trace_io import load_trace


def verify(request):
    group = load_trace(request['trace'])
    result = {}
    if request['tir_backend'] == 'tvm':
        from .tvm_frontend import verify_stages
        result['tir_verification'] = verify_stages(group)
    if request['mlir_backend'] == 'official':
        from .mlir_frontend import verify_stages
        result['mlir_python_verification'] = verify_stages(group)
    states = {record['status'] for record in result.values()}
    result['status'] = 'error' if 'error' in states else 'unsupported' if 'unsupported' in states else 'passed'
    return result


def main():
    request, response = map(Path, sys.argv[1:3])
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            result = verify(json.loads(request.read_text()))
    except (ImportError, OSError) as exc:
        result = {'status': 'unsupported', 'reason': str(exc)}
    except Exception as exc:
        result = {'status': 'error', 'reason': f'{type(exc).__name__}: {exc}',
                  'traceback': traceback.format_exc()}
    if log.getvalue():
        result['worker_log'] = log.getvalue()[-20000:]
    response.write_text(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

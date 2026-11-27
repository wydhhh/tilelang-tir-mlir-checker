"""Construct a hashed five-stage test fixture."""
import hashlib
import json

from tir_mlir_checker.trace_io import STAGES


def write_group(root,sources):
    root.mkdir()
    stages=[]
    for stage,source in zip(STAGES,sources):
        file=stage+('.tir' if stage in STAGES[:3] else '.mlir')
        raw=source.encode()
        (root/file).write_bytes(raw)
        stages.append({'id':stage,'file':file,'sha256':hashlib.sha256(raw).hexdigest(),
                       'bytes':len(raw),'lines':len(raw.splitlines())})
    (root/'manifest.json').write_text(json.dumps({'schema_version':1,'stages':stages}))
    return root

"""Assemble NTAS1 text into an NTMODULE-1 module accepted by ntruntime.Session."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'third_party/nutshellgpu/toolchain'))
from ntasm import assemble  # noqa: E402


def build(asm, params, out_dir, name):
    """params: [(name, type)], pointers are 8 bytes and use the runtime's ABI."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = assemble(asm)
    used = [int(r) for r in re.findall(r'\bR(\d+)\b', asm) if int(r) != 255]
    registers = max(used) + 1 if used else 1
    if registers > 254:
        raise ValueError('kernel uses more than 254 registers')
    plist, offset = [], 0
    for pname, ptype in params:
        size = 8 if ptype.endswith('*') else 4
        offset = (offset + size - 1)//size*size
        plist.append({'name': pname, 'type': ptype, 'offset': offset, 'size': size})
        offset += size
    code = out_dir/(name + '.ntas')
    code.write_bytes(binary)
    (out_dir/(name + '.ntasm')).write_text(asm, encoding='utf-8')
    meta = {'format': 'NTMODULE-1', 'isa': 'NTAS1', 'kernel': name, 'registers': registers,
            'parameter_size': offset, 'parameters': plist, 'code_file': code.name,
            'code_sha256': hashlib.sha256(binary).hexdigest(), 'instructions': len(binary)//8,
            'generator': 'competition/course_c3/batched/kernel.py'}
    path = out_dir/(name + '.ntm.json')
    path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return path

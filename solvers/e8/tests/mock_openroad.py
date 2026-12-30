#!/usr/bin/env python3
"""MOCK OpenROAD for testing integrated/*.tcl: a real Tcl 8.6 interpreter (libtcl via ctypes) with a small stand-in
for the odb commands the flow uses. `-version` says MOCK, so every report made with it is labelled as a script test.
The 'design' is an .e8n file (named .odb). global_placement = the CPU e8gp (E8_MOCK_GP); detailed_placement = its
legalizer. E8_MOCK_LIE=1 makes the ip-* solver log claim a CPU fallback;
E8_MOCK_GHOST=1 hides the last instance from getInsts; E8_MOCK_SPACE=1 puts a space into a name. dbInst has no getId. Contains the text GPL_IP_SOLVER on purpose."""
import ctypes
import ctypes.util
import os
import subprocess
import sys
from pathlib import Path

if sys.argv[1:] == ['-version']:
    print('MOCK-OpenROAD (test double)')
    sys.exit(0)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import e8_check as K  # noqa: E402

T = ctypes.CDLL('libtcl8.6.so.0')
T.Tcl_CreateInterp.restype = ctypes.c_void_p
T.Tcl_GetStringResult.restype = ctypes.c_char_p
T.Tcl_GetStringResult.argtypes = T.Tcl_Init.argtypes = [ctypes.c_void_p]
T.Tcl_Eval.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
T.Tcl_SetResult.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
T.Tcl_FindExecutable(None)
I = ctypes.c_void_p(T.Tcl_CreateInterp())
T.Tcl_Init(I)
D, pos, placed, keep = None, {}, set(), []


def rect(a, b, c, d):
    return f'rect:{a}:{b}:{c}:{d}'


def box(i):
    x, y = pos[i]
    return rect(x, y, x + int(D.w[i]), y + int(D.h[i]))


def call(obj, m, *a):
    kind, *f = obj.split(':')
    if kind == 'rect':
        return f[('xMin', 'yMin', 'xMax', 'yMax').index(m)]
    if kind == 'block':
        if m == 'findInst':
            return f'inst:{D.name.index(a[0])}' if a[0] in D.name else 'NULL'
        return dict(getCoreArea=lambda: rect(D.lx, D.ly, D.ux, D.uy), getRows=lambda: 'row:0', getInsts=lambda: ' '.join(f'inst:{i}' for i in range(len(D.w) - bool(os.environ.get('E8_MOCK_GHOST')))),
                    getNets=lambda: ' '.join(f'net:{e}' for e in range(len(D.nets) + 1)))[m]()
    if kind == 'row':
        return 'site:0'
    if kind == 'site':
        return str(dict(getWidth=D.site, getHeight=D.row)[m])
    if kind == 'net':
        e = int(f[0])
        if e == len(D.nets):                      # one power net that must be skipped
            return dict(getSigType='POWER', isSpecial='1', getName='VDD')[m]
        return dict(getSigType='SIGNAL', isSpecial='0', getName=f'net{e}', getITerms=' '.join(f'iterm:{e}:{k}' for k, p in enumerate(D.nets[e]) if p[0] >= 0),
                    getBTerms=' '.join(f'bterm:{e}:{k}' for k, p in enumerate(D.nets[e]) if p[0] < 0))[m]
    if kind in ('iterm', 'mterm', 'bterm'):
        i, dx, dy = D.nets[int(f[0])][int(f[1])]
        if kind == 'bterm':
            return f'1 {dx} {dy}'
        if kind == 'mterm':                       # pin box centred on the offset, in master coordinates
            cx, cy = int(D.w[i]) // 2 + dx, int(D.h[i]) // 2 + dy
            return rect(cx - 10, cy - 10, cx + 10, cy + 10)
        if m == 'getAvgXY':
            return f'1 {pos[i][0] + int(D.w[i]) // 2 + dx} {pos[i][1] + int(D.h[i]) // 2 + dy}.0'
        return f'inst:{i}' if m == 'getInst' else 'mterm:' + ':'.join(f)
    i = int(f[0])
    if m == 'getId':                              # as in OpenROAD b16bda7 (found by a probe on H20)
        raise ValueError('Invalid method: dbInst has no getId')
    if kind == 'master':
        return str(dict(getWidth=int(D.w[i]), getHeight=int(D.h[i]), isCoreAutoPlaceable=int(not D.fixed[i]))[m])
    if m == 'setLocation':
        pos[i] = (int(a[0]), int(a[1]))
        return ''
    if m == 'setPlacementStatus':
        placed.add(i)
        return ''
    return {'getMaster': f'master:{i}', 'isFixed': str(int(D.fixed[i])), 'isPlaced': str(int(i in placed or bool(D.fixed[i]))), 'getName': D.name[i], 'getBBox': box(i), 'setOrient': ''}[m]


def mov_files(name):
    for l in Path(os.environ['E8_OUT'], name).read_text().split('\n')[2:]:
        if l:
            x, y, n = l.split()
            pos[D.name.index(n)] = (int(x), int(y))
            placed.add(D.name.index(n))


def gp(final):
    out = Path(os.environ['E8_OUT']) / 'mock_gp'
    out.mkdir(exist_ok=True)
    if not (out / 'legal.e8pl').exists():
        subprocess.run([os.environ['E8_MOCK_GP'], '--arm', 'cpu', '--in', os.environ['E8_OUT'] + '/problem.e8n', '--out', str(out)], check=True, stdout=subprocess.DEVNULL)
    mov_files('mock_gp/' + final)


def command(w):
    global D
    if w[0] == 'read_db':
        print('MOCK read_db', flush=True)
        D = K.Design(w[1])
        for i in range(len(D.w)):
            pos[i] = (int(D.x0[i]), int(D.y0[i]))
        if os.environ.get('E8_MOCK_SPACE'):
            D.name[0] = 'a b'
        return ''
    if w[0] == 'ord::get_db_block':
        return 'block:0'
    if w[0] == 'global_placement':
        if w[1:] != ['-density', os.environ['E8_DENSITY'], '-overflow', os.environ['E8_OVERFLOW']]:
            raise ValueError('global_placement options ' + str(w))
        gp('global.e8pl')
        m = os.environ.get('GPL_IP_SOLVER')
        if m:
            print(f'[InitialPlace-solver] summary ip_call 1 requested {m} backend {"cpu" if os.environ.get("E8_MOCK_LIE") else m} fallback {"yes" if os.environ.get("E8_MOCK_LIE") else "no"} fallback_reason "" ip_iters 5 solves 10', flush=True)
        return ''
    if w[0] == 'detailed_placement':
        gp('legal.e8pl')
        return ''
    if w[0] == 'check_placement':
        return ''
    return call(w[0], *w[1:])


CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))


def cb(_, interp, n, argv):
    try:
        r, rc = command([argv[k].decode() for k in range(n)]), 0
    except Exception as e:  # noqa: BLE001
        r, rc = f'mock: {type(e).__name__} {e}', 1
    T.Tcl_SetResult(interp, r.encode(), ctypes.c_void_p(1))     # TCL_VOLATILE
    return rc


keep.append(CB(cb))
T.Tcl_CreateCommand.argtypes = [ctypes.c_void_p, ctypes.c_char_p, CB, ctypes.c_void_p, ctypes.c_void_p]
for c in ('read_db', 'global_placement', 'detailed_placement', 'check_placement', 'e8mock'):
    T.Tcl_CreateCommand(I, c.encode(), keep[0], None, None)
T.Tcl_Eval(I, b'namespace eval ord {}')
T.Tcl_CreateCommand(I, b'ord::get_db_block', keep[0], None, None)
# objects are called as commands ("$inst getName"): resolve unknown names with an object prefix
T.Tcl_CreateCommand(I, b'e8obj', CB(lambda a, i, n, v: 0), None, None)
for k in ('block', 'rect', 'row', 'site', 'inst', 'master', 'net', 'iterm', 'mterm', 'bterm'):
    pass


def unknown(_, interp, n, argv):
    w = [argv[k].decode() for k in range(1, n)]
    try:
        r, rc = call(*w), 0
    except Exception as e:  # noqa: BLE001
        r, rc = f'mock: {type(e).__name__} {e} in {w}', 1
    T.Tcl_SetResult(interp, r.encode(), ctypes.c_void_p(1))
    return rc


keep.append(CB(unknown))
T.Tcl_CreateCommand(I, b'unknown', keep[1], None, None)
if sys.argv[1] != '-exit' or len(sys.argv) != 3:
    sys.exit('mock: usage -exit FILE')
T.Tcl_Eval.restype = ctypes.c_int
# evaluated as text, not as a file: `info script` is empty, as a flow script sees it under `openroad -exit` (b16bda7, H20)
rc = T.Tcl_Eval(I, Path(sys.argv[2]).read_bytes())
if rc:
    print('Error:', T.Tcl_GetStringResult(I).decode(), file=sys.stderr)
T.Tcl_Eval(I, b'flush stdout')
sys.stdout.flush()
os._exit(1 if rc else 0)

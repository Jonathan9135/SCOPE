"""Rebuild the three archived Verilator designs or compare fresh logs with the archive.
Use --help for all options. No project directories outside this archive are required.
"""
import argparse,concurrent.futures,gzip,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
import audit
from audit import get,sha,ARMS,DIGEST,checkrecord
if not __debug__:raise ValueError('Enable assertions')
HERE=Path(__file__).resolve().parent
TRIAL=HERE/'trial01'
RTL=HERE/'reproduction/rtl'
STAGE=TRIAL/'setup'
SOURCES='fd4388d3aedd269bb349d40827394b58abd77e378f87d1acddff598e2219e8f6'

def validate():
    for name,h in json.loads(checkrecord(RTL/'digests.json',SOURCES)).items():
        assert Path(name).name==name
        checkrecord(RTL/name,h)
    return audit.validate(TRIAL)

def compile_rtl(opts):
    tool=shutil.which(opts.verilator)
    if not tool:raise SystemExit('Verilator not found. Pass --verilator.')
    tool=Path(tool).absolute()
    env=os.environ.copy()
    if opts.root:root=opts.root.resolve()
    elif env.get('VERILATOR_ROOT'):root=Path(env['VERILATOR_ROOT']).resolve()
    else:
        root=tool.parents[1]/'share/verilator'
        if not (root/'include/verilated.h').exists():
            info=subprocess.check_output([str(tool),'-V'],text=True)
            root=next((Path(p) for p in re.findall(r'VERILATOR_ROOT\s*=\s*(/\S+)',info) if (Path(p)/'include/verilated.h').is_file()),None)
    if root is None or not (root/'include/verilated.h').is_file():raise SystemExit('Pass --root with the Verilator include directory parent')
    env['VERILATOR_ROOT']=str(root)
    ver=subprocess.check_output([str(tool),'--version'],env=env,text=True).strip()
    assert ver.startswith('Verilator 5.054 '),ver
    folder=opts.build.resolve()
    if not re.fullmatch(r'[a-zA-Z0-9_./-]+',str(folder)):raise SystemExit('Use a new ASCII build path without spaces.')
    folder.mkdir(parents=True)
    compiler=shutil.which(opts.cxx)
    if not compiler:raise SystemExit('Pass --cxx with a C++20 compiler.')
    meta={'version':ver,'lock':DIGEST,'common_sources':SOURCES,'sha256':{}}
    args=get(RTL/'generate.json')
    assert args[args.index('-Mdir')+1]=='$WORK/anchor_v2/obj'
    for arm in ARMS:
        work=folder/arm
        obj=work/'anchor_v2/obj';obj.mkdir(parents=True)
        index=get(RTL/(arm+'_sources.json'))
        def expand(s):
            return s.replace('$WORK/verilator/5.054/share/verilator',str(root)).replace('$WORK',str(work))
        for s in args:
            if not s.endswith(('.sv','.cpp')):continue
            dest=Path(expand(s))
            assert work in dest.resolve().parents
            name=dest.name
            orig=STAGE/(arm+'_'+name)if name in ('menu_dispatch.sv','trace.sv')else RTL/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(checkrecord(orig,index[name]))
        log=work/'build.log'
        def command(run):
            with log.open('ab')as stream:
                proc=subprocess.run(run,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if proc.returncode:
                print(log.read_text(errors='replace')[-1800:],file=sys.stderr)
                raise RuntimeError(('Build failed',arm,proc.returncode))
        command([str(tool)]+[expand(t)for t in args[1:]])
        command(['make','-C',str(obj),'-f','Vgridsim_top.mk','-j'+str(opts.jobs),'CXX='+compiler,'LINK='+compiler,'OPT_FAST=-O3'])
        profile=work/'anchor_v2_profile'
        profile.mkdir()
        (profile/'scope_main.cpp').write_bytes(checkrecord(STAGE/(arm+'_profile_scope_main.cpp'),index['profiled']))
        link=[expand(x)for x in get(RTL/'profile.json')]
        link[0]=compiler
        if sys.platform!='darwin':link=[x for x in link if not x.startswith('-Wl,-U,')]
        command(link)
        exe=profile/'Vgridsim'
        meta['sha256'][arm]=sha(exe.read_bytes())
        print('Rebuilt',arm,meta['sha256'][arm],flush=True)
    (folder/'rebuilt.json').write_bytes(audit.as_json(meta))
def block(first,ctx,exes,launch,out,expected):
    configs,imgs,labels,pred,ref,weights,lut=ctx
    base=TRIAL/'blocks'/('%05d'%first)
    packet,truth,flags,replies=audit.tensors(imgs[first:first+4],weights,lut)
    present=json.loads(checkrecord(base/'complete.json',expected))
    assert present['first']==first and present['lock']==DIGEST
    for k,digest in present['files'].items():checkrecord(base/k,digest)
    env={k:v for k,v in os.environ.items() if not k.startswith(('SCOPE_','GRIDSIM_'))}
    matches=[]
    for arm in ARMS:
        plan=configs['none' if arm=='static' else 'one_location']
        req=[]
        for j in range(96):
            word,order,obs=audit.decide(plan,flags[j],replies[j],arm)
            req.append(bytes([word,10])+packet[j].tobytes())
        for key,data in [('f',req),('r',req[::-1])]:
            buf=b''.join(data); assert len(buf)==96*770
            meta=get(base/'runs.json')[arm][int(key=='r')]
            assert sha(buf)==meta['input_hash']
            with tempfile.TemporaryDirectory(dir=out)as d:
                d=Path(d)
                (d/'stream.bin').write_bytes(buf)
                (d/'plan').write_text(launch['plan'])
                shutil.copyfile(STAGE/'program.hex',d/'program.hex')
                p=subprocess.run([str(exes[arm]),'--plan','plan','--out','out.bin',*launch['args']],
                    cwd=d,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
                actual=(d/'out.bin').read_bytes()if (d/'out.bin').exists()else b''
                if p.returncode or p.stdout!=gzip.decompress((base/arm/(key+'.log.gz')).read_bytes()) or actual!=gzip.decompress((base/arm/(key+'.out.gz')).read_bytes()):
                    fail=out/f'failure_{first:05d}_{arm}_{key}'
                    shutil.copytree(d,fail)
                    (fail/'trace.log').write_bytes(p.stdout)
                    raise RuntimeError(('Fresh replay mismatch',first,arm,key,p.returncode,fail))
                assert meta['log_hash']==sha(p.stdout) and meta['output_hash']==sha(actual)
                normalized=b''.join(actual[b:b+72]for b in range(len(actual)-72,-1,-72)) if key=='r'else actual
                assert normalized==truth
                scores,labels0=audit.classify(normalized,weights)
                assert scores.tobytes()==ref[first:first+4].tobytes() and (labels0==pred[first:first+4]).all()
                matches.append(meta)
    return first,sha(audit.as_json(matches))

def simulate(opts,context):
    work=opts.build.resolve()
    meta=get(work/'rebuilt.json')
    assert (meta['lock'],meta['common_sources'])==(DIGEST,SOURCES)
    exes={a:work/a/'anchor_v2_profile/Vgridsim' for a in ARMS}
    for a,e in exes.items():checkrecord(e,meta['sha256'][a])
    n=opts.count;first=opts.first
    assert 0<=first<10000 and n>0 and first+n<=10000 and first%4==n%4==0
    stage=next((k for k in (256,1024,5000,10000) if k>=first+n and (TRIAL/('verified_%05d.json'%k)).is_file()),None)
    if stage is None:raise SystemExit('Select a complete archived interval.')
    chk=TRIAL/('verified_%05d.json'%stage)
    control=get(chk)
    assert control['images']==stage and control['lock']==DIGEST
    assert ('CHECKPOINT %d %s'%(stage,sha(chk.read_bytes()))) in (TRIAL/'events.log').read_text()
    dest=opts.out.resolve()
    dest.mkdir(parents=True)
    launch=get(RTL/'execution.json')
    verify={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs)as pool:
        calls=[pool.submit(block,idx,context,exes,launch,dest,control['blocks'][idx//4])for idx in range(first,first+n,4)]
        for task in concurrent.futures.as_completed(calls):
            i,d=task.result();verify[i]=d
            if len(verify)%25==0:print(len(verify)*4,'images passed',flush=True)
    assert len(verify)==n//4
    result=dict(images=n,first=first,primary=72*n,reverse=72*n,all_outputs_and_events_equal=True,build=meta,blocks=verify)
    (dest/'replayed.json').write_bytes(audit.as_json(result))
    print('PASS',n,'images,',72*n,'primary and',72*n,'reverse. All logs, convolution bytes, scores and classes agree.')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('build','replay'))
    ap.add_argument('build',type=Path)
    ap.add_argument('--verilator',default='verilator')
    ap.add_argument('--root',type=Path)
    ap.add_argument('--cxx',default='clang++')
    ap.add_argument('-j','--jobs',type=int,default=1)
    ap.add_argument('--out',type=Path,default=Path('fresh_output'))
    ap.add_argument('--first',type=int,default=0)
    ap.add_argument('--count',type=int,default=4)
    args=ap.parse_args()
    assert 1<=args.jobs<=64
    context=validate()
    if args.action=='build':compile_rtl(args)
    else:simulate(args,context)
if __name__=='__main__':main()

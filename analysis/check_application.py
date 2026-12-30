"""Recompute H3 and course tables from compact archived measurements.
The raw-log and binary32 recheck is separate. See README.md for the distinction.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from statistics import median
import csv, gzip, hashlib, json, struct
from h3_images import timing, certify, state, read_rows
if not __debug__: raise ValueError("Enable assertions")
A=Path(__file__).resolve().parent/'data'/'application'
ARMS=['fixed','muted','static']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h):
    assert digest(p)==h,p
    return p
def key(p):return json.loads(p.read_bytes())
def course(root=A):
    e=check(root/'rtl.txt','645b364f78f960b3cd009468e6924c067047e796b9de1966b17d852cba896ba8')
    q=[row.strip('|').split('|')for row in e.read_text().splitlines()]
    assert [r[:3]for r in q]==[[chr(i+65),['serial','overlap'][i%2],str(i//2)]for i in range(4)]
    a,b,c,d=[int(r[3]) for r in q]
    inst=[int(r[4])for r in q]
    assert inst[0]==inst[2] and inst[1]==inst[3]
    rtl=dict(ticks=[a,b,c,d],inst=inst,inst_delta=inst[0]-inst[1],serial_difference=a-b,async_difference=c-d,
        interaction=(c-d)-(a-b),ratio=a/d,pct=(a-d)*100/a)
    v=read_rows(check(root/'simulator.csv','0361fb421319f73642da1b43d7ac122b77d988a8ad7b3f4643de8c30beb4ef5d'))
    assert [(r['mode'],int(r['round'])) for r in v]==[(m,i)for i in range(5)for m in ('serial','overlap')]
    x,y=[median(int(r['cycles'])for r in v[j::2])for j in (0,1)]
    orig,batched=key(root/'history.json')
    assert orig['variant']=='tile_native' and batched['batch']==16 and batched['emit_logits']==False
    assert orig['bitwise_logits_equal_reference'] and orig['ntsim_sha256']!=batched['ntsim_sha256']
    assert y==batched['total_cycles']
    for k in ('architecture','parameters','count','offset','images_sha256','labels_sha256','reference_sha256','model_sha256','accuracy','prediction_agreement'):
        assert orig[k]==batched[k]
    assert orig['count']==10000 and orig['accuracy']==.963 and orig['prediction_agreement']==1.0
    sim=dict(serial=x,overlap=y,ratio=x/y,historical_cycles=orig['total_cycles'],historical_ratio=orig['total_cycles']/batched['total_cycles'])
    v=read_rows(check(root/'offline.csv','f63587876edeae70c92cd1ab6257eb2b193a6695d906125f1ec33e97367ee2c4'))
    assert len(set(r['system']for r in v))==len(v)==10
    h={}
    for mode,cpu in [('original','cpu_orig'),('graph','cpu_graph'),('fused','cpu_fused')]:
        mg=lambda r,q:median(float(r[q+str(j)])for j in range(3))
        ms=[mg(r,mode)for r in v]
        rates=[float(r[cpu])/t for r,t in zip(v,ms)]
        h[mode]=dict(ms=median(ms),vs_original=median(mg(r,'original')/t for r,t in zip(v,ms)),
             vs_cpu=median(rates),faster=sum(t>1 for t in rates))
    timing_rows=read_rows(check(root/'placement.csv','df2174cbf62faba9881eb2093fe0119528b491dc264cdbd55f74c02d2ec1c6fe'))
    assert all(r['legal']=='true' for r in timing_rows)
    assert len({r['legal_hpwl_dbu']for r in timing_rows[1:]})==1
    pl={r['arm']:float(r['wall_s']) for r in timing_rows}
    return dict(original_rtl=rtl,simulation=sim,pcg=h,placement_s=pl)

def decide(tab,x,reply):
    code=tab['sender']
    while type(code)==list:code=code[1+int(x[code[0]])]
    row=tab['receiver'][code]
    if type(row)==list:
        assert row[:2]==[2,1] and reply in (0,1)
        return code,row[2+reply]
    return code,row
@lru_cache(None)
def limits(rank):return timing(rank)
def measured(n,L,U):
    assert 0<L<=U<=n
    return state(100*n-102*U,100*n-102*L)
def compare(root=A):
    st=key(root/'statistics.json')
    assert st['source_lock']=='09b2f0dd17ac3dcfb6a6ad5251d182399ff87b6444a0fdebe66395b02d1701cc'
    for f,h in st['derived_files'].items():check(root/f,h)
    programs=key(check(root/'programs.json','86253cb1ace14f1e5ea9c6256c521c6b96d351413b8cfd7bf55005abffa307a4'))
    bounds=read_rows(check(root/'H3-bounds.csv','95afc19b2e30fd444d2b429e9f67fbe0dcb166722d304d04bb971f5681d85ad6'))
    cert,coarse=certify(bounds)
    rules={}
    for i,r in enumerate(bounds):
        mask=r['support']
        for mode in ('fixed','muted'):
            word,row=decide(programs['one_location'],mask,int(r['overlap']) if mode=='fixed'else 0)
            assert row==r[mode+'_order'] and word==int(r['hint'])
        rule=(mask,r['fixed_order'],r['muted_order'])
        assert rules.setdefault(rule,cert[i])==cert[i]
    n=st['images']
    assert 72*n==st['primary']==st['repeat']==st['verified_forward_reverse']
    assert st['matched_sites']==24*n and st['bitwise_conv_values_per_arm']==432*n and st['bitwise_logits_per_arm']==10*n
    assert st['matched_predictions_per_arm']==n
    images=read_rows(root/'images.csv')
    analysis=read_rows(root/'H3-image-bounds.csv')
    assert len(images)==len(analysis)==n
    records=key(root/'e3-comparison.json')
    assert records['images']==n
    assert records['recorded_e3_reference_sha256']=='2f1dfc01c89a1d1df15a0a2577b83ce0e596e6ecae01b409a1ccb9080cface73'
    packed=check(root/'e3-output.bin',records['reference_cohort_sha256']).read_bytes()
    assert len(packed)==41*n and (n!=10000 or records['reference_cohort_sha256']==records['recorded_e3_reference_sha256'])
    assert hashlib.sha256(packed[:656]).hexdigest()=='c9e56a18454c29998d8a7d107182b1f27dedd80795c43e035834eac7e7a211a0'
    scores=bytearray()
    for i in range(0,n,16):
        count=min(n-i,16)
        data=packed[41*i:41*(i+count)]
        scores.extend(data[count:])
        for j in range(count):
            values=struct.unpack_from('<10f',data,count+40*j)
            assert int(images[i+j]['prediction'])==data[j]==values.index(max(values))
    assert hashlib.sha256(scores).hexdigest()==st['fp32_scores_sha256']
    for arm in ARMS:
        assert records['arms'][arm]['repacked_sha256']==records['reference_cohort_sha256']
        assert records['arms'][arm]['mismatched_bytes']==0
    pairs=key(check(root/'sevens.json','bd6937a55ef66ed718f5cc89de33c99e3ed44ec476cbb577f131323ac1b41386'))
    seven={r['image']:r for r in pairs}
    assert set(seven)=={111,124}
    for i,y in seven.items():
        x=images[i]
        assert x['label']==x['prediction']=='7'
        assert int(x['fixed'])==y['fixed'] and int(x['muted'])==y['muted'] and y['muted']-y['fixed']==6656
        assert y['verdict']==x['muted_status']
        assert [102*int(x[k])//100-y['fixed'] for k in ('lo','hi')]==[y['allowance_lo'],y['allowance_hi']]
    gained=Counter()
    correct=0
    class_counts=Counter(); events=Counter(); changed=Counter(); win=Counter(); total=Counter(); split=Counter()
    with gzip.open(root/'sites.csv.gz','rt',encoding='ascii')as tool:
        all_sites=csv.DictReader(tool)
        for i,(x,y) in enumerate(zip(images,analysis)):
            assert int(x['image'])==int(y['image'])==i
            assert int(x['correct'])==int(x['label']==x['prediction'])
            correct+=int(x['correct'])
            counts=Counter()
            for j in range(24):
                r=next(all_sites)
                assert int(r['image'])==i and int(r['site'])==j
                mask=r['support']
                assert int(r['commits'])==174+276*mask.count('1')
                assert r['fixed_hint']==r['muted_hint']
                optimum=''.join(sorted(mask,reverse=True))
                lower,upper=limits(optimum)
                for arm in ARMS:
                    hint=int(r[arm+'_hint'])
                    order=r[arm+'_order']
                    obs=int(r['observed']) if arm=='fixed' else 0
                    assert decide(programs['none' if arm=='static' else 'one_location'],mask,obs)==(hint,order)
                    rank=''.join(mask[int(q)]for q in order)
                    assert rank==r[arm+'_rank'] and (arm=='muted' or rank==optimum)
                    lo,hi=limits(rank); val=int(r[arm])
                    assert lo<=val<=hi
                    upper=min(upper,val)
                    counts[arm]+=val
                    total[arm]+=val
                assert (lower,upper)==(int(r['lo']),int(r['hi']))
                counts['lo']+=lower; counts['hi']+=upper
                for arm in ARMS:
                    s=measured(int(r[arm]),lower,upper)
                    assert r[arm+'_status']==s
                    class_counts[arm,'site',s]+=1
                    counts[arm,s]+=1
                lower0,upper0,outcome=rules[mask,r['fixed_order'],r['muted_order']]
                assert r['muted_status']==outcome
                counts['lower0']+=lower0;counts['upper0']+=upper0
                delta=int(r['muted'])-int(r['fixed'])
                assert delta>=0 and (delta>0)==(outcome=='miss')
                if delta>0:
                    gained.update(sites=1,muted=int(r['muted']),fixed=int(r['fixed']))
                if i in seven:
                    if j in seven[i]['changed']:
                        assert delta==1664 and r['fixed_order']=='021345' and r['muted_order']=='023145'
                    else:assert delta==0
                assert int(r['muted_minus_fixed'])==delta
                assert int(r['static'])-int(r['fixed'])==int(r['static_minus_fixed'])==0
                events[r['muted_rank'],delta]+=1
                for what in ('order','rank'):counts[what]+=r['fixed_'+what]!=r['muted_'+what]
                if i==0 and j==19:
                    assert (r['fixed_order'],r['muted_order'],int(r['fixed']),int(r['muted']))==('021345','023145',11909,13573)
            for k in (*ARMS,'lo','hi'):
                assert counts[k]==int(x[k])
            for arm in ARMS:
                result=measured(counts[arm],counts['lo'],counts['hi'])
                assert x[arm+'_status']==result
                class_counts[arm,'image',result]+=1
                assert counts[arm,'miss']==int(x[arm+'_site_misses'])
                assert counts[arm,'unresolved']==int(x[arm+'_site_unresolved'])
            for what in ('order','rank'):
                assert counts[what]==int(x[what+'_changes'])
                changed[what]+=counts[what]
            for a in ARMS[1:]:
                t=counts[a]-counts['fixed']
                assert int(x[a+'_minus_fixed'])==t
                win[a,'faster'if t>0 else 'slower' if t<0 else 'tie']+=1
            k=counts['muted','miss']
            u=state(counts['lower0'],counts['upper0'])
            assert int(y['site_misses'])==k and y['count_bound']==coarse[k]['state']
            assert (int(y['input_lo']),int(y['input_hi']))==(counts['lower0'],counts['upper0'])
            assert u==y['input_bound'] and u in ('unresolved',x['muted_status'])
            split[u,x['muted_status']]+=1
        assert next(all_sites,None) is None
    assert correct==st['correct']
    for kind in changed:assert changed[kind]==st[kind+'_changes']
    for arm in ARMS:
        orig=st['arms'][arm]
        assert total[arm]==orig['ticks']
        for scope in ('site','image'):
            for name,amount in orig[scope].items():assert class_counts[arm,scope,name]==amount
        if arm!='fixed':
            for key0 in ('faster','slower','tie'):assert win[arm,key0]==st['comparisons'][arm]['images'][key0]
            assert total[arm]/total['fixed']==st['comparisons'][arm]['ratio']
    assert events==Counter({(m['muted_rank'],int(m['delta'])):int(m['sites'])for m in read_rows(root/'H3-outcomes.csv')})
    cross=read_rows(root/'H3-confusion.csv')
    for r in cross:
        for q in ('pass','miss','unresolved'):assert int(r['rtl_'+q])==split[r['input_bound'],q]
    assert gained['muted']-gained['fixed']==total['muted']-total['fixed']
    assert gained['sites']==st['arms']['muted']['site']['miss']
    assert (gained['sites'],gained['muted'],gained['fixed'])==(20106,273175065,239440639)
    gained.update(tied=st['matched_sites']-gained['sites'])
    gained['share']=gained['sites']/st['matched_sites']
    gained['cycle_share']=gained['muted']/total['muted']
    gained['speedup']=gained['muted']/gained['fixed']
    return dict(improved_sites=gained,images=n,correct=correct,ticks=total,order_and_rank_changes=changed,extra_ticks_muted=total['muted']-total['fixed'],
        site_misses={a:class_counts[a,'site','miss'] for a in ARMS},
        image_misses={a:class_counts[a,'image','miss'] for a in ARMS},
        image_unresolved={a:class_counts[a,'image','unresolved'] for a in ARMS},input_only=cross,
        muted_over_fixed=total['muted']/total['fixed'],static_over_fixed=total['static']/total['fixed'])
if __name__=='__main__':
    print(json.dumps(dict(application=compare(),course=course()),indent=2,sort_keys=True))

"""Post hoc H3 image certificates. Bounds use the test image and frozen rules only.
With the optional --compare flag, confront predictions with audited primary RTL logs.
No measured cycle enters classify_input or its input tables.
"""
from collections import Counter
import argparse,csv,gzip,hashlib,io,json,struct
from pathlib import Path

if not __debug__:raise ValueError("Assertions must be enabled")
def digest(x):return hashlib.sha256(x).hexdigest()
def read_rows(path):
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="ascii"))))
def freeze(path,records):
    if isinstance(records,dict):
        block=json.dumps(records,indent=2,sort_keys=True,ensure_ascii=True)+'\n'
    else:
        x=io.StringIO(newline='')
        w=csv.DictWriter(x,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader();w.writerows(records)
        block=x.getvalue()
    b=block.encode('ascii')
    if path.exists():assert path.read_bytes()==b, path
    else:path.write_bytes(b)
def state(lo,hi):
    assert lo <= hi
    return 'miss' if lo>0 else ('pass' if hi<=0 else 'unresolved')
def margin(rows):
    return (min(x[0] for x in rows),max(x[1] for x in rows))
def timing(word):
    # H3 has S_1=857, V=306. Use the guarded form of the work/release lemma.
    assert len(word)==6
    jobs=[3025 if v=='1' else 70 for v in word]
    totals=[sum(jobs[i:])+q for i,q in enumerate([857,3449,6041,8633,9177,9721])]
    work=830+sum(jobs)
    low=1767+max([work]+[v-3*i for i,v in enumerate(totals)])
    high=1767+max([work+20]+[v+3+11*max(0,i-1) for i,v in enumerate(totals)])
    return low,high
def certify(bounds):
    budget={}
    for i,r in enumerate(bounds):
        assert int(r['signature'])==i
        cls=''.join(str(int(bool(i&(3<<j)))) for j in range(6))
        assert cls==r['support'] and int(r['overlap'])==(i>>2)&1
        assert r['fixed_rank']==''.join(sorted(cls,reverse=True))
        f0,f1=timing(r['fixed_rank'])
        m0,m1=timing(r['muted_rank'])
        assert [f0,f1,m0,m1]==[int(r[k]) for k in ('fixed_lo','fixed_hi','muted_lo','muted_hi')]
        assert 100*f1<=102*f0
        low,high=100*m0-102*f1,100*m1-102*f0
        mode=state(low,high)
        assert mode==r['muted_status'] and mode!='unresolved'
        budget[i]=(low,high,mode)
    assert set(budget)==set(range(128))
    robust={}
    for m in ('pass','miss'):
        robust[m]=margin([x for x in budget.values() if x[2]==m])
    assert robust=={'pass':(-41854,-16886),'miss':(140576,230114)}
    by_count=[]
    for k in range(25):
        lo,hi=[k*robust['miss'][i]+(24-k)*robust['pass'][i] for i in [0,1]]
        by_count.append(dict(missed_sites=k,lo=lo,hi=hi,state=state(lo,hi)))
    assert [z['state'] for z in by_count]==['pass']*2+['unresolved']*4+['miss']*19
    return budget,by_count
def classify_input(images,n,budget,by_count):
    # Reading the IDX bytes left to right avoids dependence on the RTL log data.
    assert digest(images)=='0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7'
    assert struct.unpack_from('>4I',images)==(2051,10000,28,28)
    assert len(images)==16+10000*784
    rows=[]
    for i in range(n):
        base=16+i*784
        low=high=k=0
        for step in range(24):
            start=base+56*(step//2)+12*(step%2)
            active=0
            for j in range(5):
                b=start+28*j
                active|=sum(1<<k0 for k0,v in enumerate(images[b:b+15]) if v)
            sig=sum(1<<j for j,w in enumerate((3,28,112,448,1792,7168,24576)) if active&w)
            l,h,m=budget[sig]
            low+=l;high+=h;k+=m=='miss'
        coarse=by_count[k]
        assert coarse['lo']<=low<=high<=coarse['hi']
        value=state(low,high)
        assert coarse['state'] in ('unresolved',value)
        rows.append(dict(image=i,site_misses=k,count_bound=coarse['state'],input_lo=low,input_hi=high,input_bound=value))
    return rows
def verify(folder):
    pred=read_rows(folder/'H3-image-bounds.csv')
    obs=read_rows(folder/'images.csv')
    s=json.loads((folder/'statistics.json').read_bytes())
    assert digest((folder/'images.csv').read_bytes())==s['derived_files']['images.csv']
    assert len(pred)==len(obs)==s['images']
    states=('pass','miss','unresolved')
    counts=Counter()
    paired=Counter()
    for i,(r,t)in enumerate(zip(pred,obs)):
        assert int(t['image'])==int(r['image'])==i
        assert int(t['muted_site_misses'])==int(r['site_misses'])
        k=int(r['site_misses'])
        c,m=int(t['fixed']),int(t['muted'])
        lower=100*m-102*int(t['hi'])
        upper=100*m-102*int(t['lo'])
        assert int(r['input_lo'])<=lower<=upper<=int(r['input_hi'])
        observed=state(lower,upper)
        assert observed==t['muted_status']
        assert t['fixed_status']==t['static_status']=='pass' and c==int(t['static'])
        assert r['input_bound'] in (observed,'unresolved')
        assert r['count_bound'] in (r['input_bound'],'unresolved')
        counts[(k,'rtl',observed)]+=1
        counts[(k,'bounds',r['input_bound'])]+=1
        paired[r['input_bound'],observed]+=1
    panel=[dict(site_misses=k,**{kind+'_'+v:counts[k,kind,v] for kind in ['bounds','rtl']for v in states})for k in range(25)]
    cross=[dict(input_bound=b,**{'rtl_'+v:paired[b,v]for v in states})for b in states]
    freeze(folder/'H3-image-counts.csv',panel)
    freeze(folder/'H3-confusion.csv',cross)
    return cross

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('idx',type=Path,help='Compressed MNIST IDX images')
    p.add_argument('bounds',type=Path)
    p.add_argument('n',type=int,choices=(256,1024,5000,10000))
    p.add_argument('dest',type=Path)
    p.add_argument('--compare',action='store_true')
    a=p.parse_args()
    assert digest(a.bounds.read_bytes())=='95afc19b2e30fd444d2b429e9f67fbe0dcb166722d304d04bb971f5681d85ad6'
    cert,coarse=certify(read_rows(a.bounds))
    pred=classify_input(gzip.decompress(a.idx.read_bytes()),a.n,cert,coarse)
    a.dest.mkdir(exist_ok=True,parents=True)
    freeze(a.dest/'H3-count-bounds.csv',coarse)
    freeze(a.dest/'H3-image-bounds.csv',pred)
    print(a.n,'images. Input-only interval decisions:',dict(Counter(r['input_bound'] for r in pred)))
    if a.compare: print(verify(a.dest))

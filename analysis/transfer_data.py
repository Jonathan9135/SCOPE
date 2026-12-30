"""Build the numeric exhibits from the checked transfer supplement, using only Python."""
import argparse,csv,gzip,json,hashlib
from pathlib import Path
from collections import Counter
from decimal import Decimal,ROUND_HALF_UP
if not __debug__:raise RuntimeError('Run with assertions enabled')
D=Path(__file__).resolve().parent
config=['single_uncached','single_cached','dual_uncached','dual_cached']
order=[3,1,2,0]
arms=['reply','muted','static']
def table(f):
    with (gzip.open(f,'rt',encoding='ascii') if f.suffix=='.gz' else f.open(encoding='utf8'))as h:
        yield from csv.DictReader(h)
def number(a):return format(a,',').replace(',','{,}')
def integer(a,sign=False):
    return '$'+('+'if sign and a>0 else '')+number(a)+'$'
def pct(a,b,places=3):
    v=(100*Decimal(a)/Decimal(b)).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    if a and not v:
        v=100*Decimal(a)/Decimal(b)
        v=v.quantize(Decimal(1).scaleb(v.adjusted()-1),rounding=ROUND_HALF_UP)
    return '$'+('+'if v>0 else '')+str(v)+'$'
def read(f):return json.loads(f.read_bytes())
def only(rows,**fields):
    items=(r for r in rows if all(r[k]==v for k,v in fields.items()))
    q=next(items)
    assert next(items,None)is None
    return q
def pair(xs,ys):
    n=len(xs)
    assert len(ys)==n and min(ys)>0 and min(xs)>0
    d=[x-y for x,y in zip(xs,ys)]
    index=max(range(n),key=lambda i:xs[i]/ys[i])
    assert all(xs[i]*ys[index]<=xs[index]*ys[i]for i in range(n))
    return dict(n=n,x=sum(xs),y=sum(ys),delta=sum(d),faster=sum(v<0 for v in d),ties=d.count(0),
                slower=sum(v>0 for v in d),over=sum(100*x>102*y for x,y in zip(xs,ys)),
                low=min(d),high=max(d),max_num=xs[index],max_den=ys[index],worst_at=index)
def digest_one(c,r,out):
    conf=config[c]
    rows=list(table(r/f'c{c}.csv.gz'))
    assert len(rows)==57600
    raw={k:[int(x[k])for x in rows] for k in ['support','best','worst','reply_gate_delta','muted_gate_delta',
        'answer','reply_hits','reply_misses','reply_merges','reply_two_pending']+
        [a+'_'+z for a in arms for z in ['grid','inclusive','producer','direct']]}
    raw['ungated_grid']=raw['muted_direct']
    raw['ungated_inclusive']=[x+y for x,y in zip(raw['ungated_grid'],raw['muted_producer'])]
    sums=lambda xs:[sum(xs[i:i+5760])for i in range(0,len(xs),5760)]
    outp={}
    for a in arms+['ungated']:
        outp[a+'_best']=pair(raw[a+'_grid'],raw['best'])
    for a,b in [('reply','static'),('reply','muted'),('muted','ungated'),('reply','ungated'),('ungated','static')]:
        for m in ['grid','inclusive']:
            x=raw[a+'_'+m];y=raw[b+'_'+m]
            k=a+'_'+b+'_'+m
            outp[k]=pair(x,y)
            outp[k+'_image']=pair(sums(x),sums(y))
    grid=outp['reply_static_grid']['delta'];inclusive=outp['reply_static_inclusive']['delta']
    outp['decomposition']=dict(order=sum(raw['reply_direct'])-sum(raw['static_direct']),
        gate=sum(raw['reply_gate_delta']),producer=sum(raw['reply_producer'])-sum(raw['static_producer']))
    q=outp['decomposition']
    assert q['gate']+q['order']==grid and grid+q['producer']==inclusive
    assert outp['reply_muted_grid']['delta']+outp['muted_ungated_grid']['delta']==outp['reply_ungated_grid']['delta']
    outp['memory']={k:sum(raw['reply_'+k])for k in ['hits','misses','merges','two_pending']}
    outp['answers']=dict(read=sum(t>=0 for t in raw['answer']),positive=raw['answer'].count(1))
    outp['all_active']=raw['support'].count(63)
    outp['all_blank']=raw['support'].count(0)
    outp['all_order_ties']=sum(a==b for a,b in zip(raw['worst'],raw['best']))
    outp['all_active_delta']=sum(x-y for s,x,y in zip(raw['support'],raw['reply_grid'],raw['static_grid'])if s==63)
    outp['all_active_answer']=sum(x-y for s,x,y in zip(raw['support'],raw['reply_grid'],raw['muted_grid'])if s==63)
    del rows
    for category,location in [('observed','fixed/bounds.json'),('full','expansion/all_feasible.json')]:
        b=read(out/location)[conf]
        outp[category]=dict(constants=b['qualifying_constant_orders'],words=b['bank']['words'],bits=b['bank'].get('bits'),
            classes=b['observed_classes'],identity=b['public_identity'],fitted=b['best_constant'],worst=b['worst_constant'])
    idx=list(table(out/'expansion/indexed_pairs.csv'))
    def obs(a,b,m,u):
        q=only(idx,configuration=conf,candidate=a,comparator=b,measure=m,unit=u)
        keys=['candidate_ticks','comparator_ticks','difference','n','faster','tied','slower','over_102']
        return {k:int(q[k])for k in keys}
    outp['indexed']={a+'_'+b+'_'+m+'_'+u:obs(a,b,m,u)
        for a,b in [('reply','static'),('reply','muted'),('reply','order_min'),('static','order_min'),('identity','order_min')]
        for m in (['grid']if b=='order_min' else ['grid','inclusive']) for u in ['image','site']}
    prices=list(table(out/'bypass/costs.csv'))
    for panel in ['primary','indexed']:
        p=only(prices,panel=panel,configuration=conf,cohort='all')
        fields=['using_reply','reservation','net','ungated_grid','ungated_inclusive']
        cost=outp[panel+'_bypass']={k:int(p[k])for k in fields}
        assert cost['using_reply']+cost['reservation']==cost['net']
        if panel=='primary':
            assert cost['net']==outp['reply_ungated_grid']['delta']
            assert cost['reservation']==outp['muted_ungated_grid']['delta']
        else:assert cost['using_reply']==outp['indexed']['reply_muted_grid_site']['difference']
    entries=list(table(out/'expansion'/f'c{c}.state_costs.csv'))
    assert len(entries)==384 and sum(int(v['additional_sites'])for v in entries)==22550400
    data={k:[int(v[k])for v in entries]for k in ['reply_grid','muted_grid','static_grid','muted_order_cost','order_min_grid','identity_grid']}
    outp['states']={a:pair(values,data['order_min_grid']) for a,values in data.items()if a!='order_min_grid'}
    outp['states']['reservation']=pair(data['muted_grid'],data['muted_order_cost'])
    if (out/'paired.csv').exists():
        evidence=list(table(out/'paired.csv'))
        for a,b,key in [('reply','static','reply_static_grid'),('reply','muted','reply_muted_grid'),('reply','order_min','reply_best'),('static','order_min','static_best')]:
            row=only(evidence,configuration=conf,unit='site',measure='grid',candidate=a,comparator=b)
            assert (int(row['over_102']),int(row['difference']))==(outp[key]['over'],outp[key]['delta'])
    return outp
def collect(root):
    r=root/'records';out=root/'results'
    data={name:digest_one(c,r,out)for c in order for name in [config[c]]}
    joint={}
    for k,name in [('observed','fixed/bounds.json'),('full','expansion/all_feasible.json')]:
        b=read(out/name)['joint']
        joint[k]=dict(constants=b['qualifying_constant_orders'],classes=b['observed_classes'],words=b['bank']['words'],
            bits=b['bank'].get('bits'),orders=b['bank'].get('orders'))
    data['joint']=joint
    assert (joint['observed']['classes'],joint['full']['classes'])==(324,334)
    assert joint['full']['words']==11 and joint['full']['bits']==4
    assert [data[config[c]]['full']['words']for c in order]==[1,2,11,6]
    assert [data[config[c]]['full']['constants']for c in order]==[720,0,0,0]
    assert all(not data[config[c]]['states']['static_grid']['over']for c in order)
    assert data[config[0]]['reply_best']['ties']==data[config[0]]['static_best']['ties']==57600
    assert data[config[0]]['muted_best']['over']==data[config[0]]['ungated_best']['over']==1108
    for c in order:
        x=data[config[c]]
        m=x['memory']
        if c%2:
            assert m['misses']==2400*55 and m['merges']==(15010 if c==3 else 0)
            assert m['hits']+m['misses']+m['merges']==57600*6*32
        else:
            assert m['hits']==m['misses']==m['merges']==0
    return data

def display(data):
    core=[];gate=[];expanded=[];reference=[]
    for c in order:
        label=f'{1+c//2} & '+('Yes'if c%2 else 'No')
        d=data[config[c]]
        row=[integer(d['reply_static_'+m]['delta'],True) for m in ['grid','inclusive']]
        row+=[integer(d[a+'_best']['over'])for a in ['reply','static']]
        core.append(' & '.join([label]+row))
        row=[integer(d['primary_bypass'][k],True) for k in ['using_reply','reservation','net']]
        gate.append(' & '.join([label]+row))
        ix=d['indexed'];g=ix['reply_static_grid_site'];i=ix['reply_static_inclusive_site'];q=ix['reply_static_inclusive_image']
        row=[pct(t['difference'],t['comparator_ticks'])for t in (g,i)]
        row+=[integer(q['slower']),integer(ix['reply_order_min_grid_site']['over_102'])]
        expanded.append(' & '.join([label]+row))
        grid=d['reply_static_grid'];total=d['reply_static_inclusive'];full=d['full']
        assert grid['over']==total['over']
        assert (total['x']-grid['x'],total['y']-grid['y'])==(4662797,4713770)
        row=[integer(k)for k in (grid['y'],grid['over'],full['constants'],full['words'])]
        reference.append(' & '.join([label]+row))
    return {k:((' '+chr(92)*2+chr(10)).join(v)+chr(10)).encode() for k,v in
        [('depth-primary.tex',core),('depth-gate.tex',gate),('depth-indexed.tex',expanded),('depth-reference.tex',reference)]}
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path)
    p.add_argument('--export',action='store_true')
    a=p.parse_args()
    location=D/'data/transfer.json'
    data=collect(a.study)if a.study else read(location)
    if a.export:
        assert a.study
        location.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    assert read(location)==data
    for name,text in display(data).items():
        if name != 'depth-primary.tex': continue
        if a.export:(D/name).write_bytes(text)
        assert (D/name).read_bytes()==text,name
    print('PASS primary table and the paired snapshot'+(' from raw study reports'if a.study else ' using bundled data'))
if __name__=='__main__':main()

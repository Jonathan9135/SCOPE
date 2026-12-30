"""Independent integer checks for the single-outstanding case, separate from depthwise timing."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import argparse,csv,json,hashlib
from fixed import fixed,evaluate
if not __debug__:raise RuntimeError('Enable assertions.')
P=Path(__file__).resolve().parent

def bounds(k,active):
    services=[857]+[2528]*k+[544]*(5-k)
    body=[3025 if j in active else 70 for j in range(6)]
    base=64*6+2+166+60+6*141+18*17+3
    work=830+sum(body)
    assert base==1767
    lower=[work];upper=[work+20]
    for i in range(1,7):
        cut=sum(services[:i])+sum(body[i-1:])
        lower.append(cut-3*(i-1))
        upper.append(cut+3+11*max(0,i-2))
    return base+max(lower),base+max(upper)

def witness():
    found=[]
    for k in range(1,6):
        sorted_set=tuple(range(k))
        lo,hi=bounds(k,sorted_set)
        wrong=min(bounds(k,v)[0]for v in combinations(range(6),k)if v!=sorted_set)
        assert 100*wrong>102*hi
        found.append((k,lo,hi,wrong))
    text=(P/'timing.tex').read_text().replace(',','')
    for row in found:assert '&'.join(str(x)for x in row)in text,row
    assert 100*(5083+76)<102*5083
    print('PASS five service witnesses over all 62 nontrivial class strings and the 76-tick gap.')

def records(base):
    p=base/'whole/singleton'
    lock=(p/'lock.json').read_bytes()
    h=hashlib.sha256
    assert h(lock).hexdigest()=='03ec89604d7d90646684e1924b9ad35d5996b153df9f4399b1734e4a1402c5ff'
    assert json.loads(lock)['calendars'][10]==[857,2592,2592,2592,544,544]
    assert h((p/'records.csv').read_bytes()).hexdigest()=='792063987688612a135989b065e3104df21c77eb44c41d5c6f6a696028e63891'
    with (p/'records.csv').open()as fp:rows=list(csv.DictReader(fp))
    assert len(rows)==9204
    source=(base/'extended/read_trade/programs.json').read_bytes()
    assert h(source).hexdigest()=='86253cb1ace14f1e5ea9c6256c521c6b96d351413b8cfd7bf55005abffa307a4'
    bank=json.loads(source)
    count=Counter();size=Counter();times=Counter();muted=Counter();passed=Counter()
    per=Counter();fail=Counter();distinct=set();canonical=set();deltas=Counter()
    for j in range(0,len(rows),3):
        pack=rows[j:j+3]
        a,b,s=pack
        assert [x['arm'] for x in pack]==['fixed','muted','static']
        assert all(len({x[k]for x in pack})==1 for k in ('case','variant','site','profile','group','support','signature','input_hash','output_hash','commits','floor','feasible'))
        assert int(a['case'])==j//3
        sig=int(a['signature'])
        mask=fixed(sig)
        distinct.add(a['input_hash'])
        assert a['support']==format(mask,'06b')[::-1]
        group=a['group'];size[group]+=1
        if group=='canonical':canonical.add((sig,int(a['profile'])))
        natural=group!='canonical' and a['profile']=='10'
        if natural:
            dataset=a['variant'].split('_')[0]
            if dataset in ('test','train'):dataset='k49'
            per[dataset]+=1
        lo=int(a['floor']);hi=min([int(a['feasible'])]+[int(r['cycles'])for r in pack])
        assert lo<=hi
        for item in pack:
            arm=item['arm']
            program=bank['none' if arm=='static' else 'one_location']
            word,_=evaluate(program['sender'],mask)
            assert int(item['launch'])==word
            order=program['receiver'][word]
            if not isinstance(order,str):
                answer=(sig>>2)&1
                assert order[:2]==[2,1]and int(item['observation'])==answer
                order=order[2+answer*(arm=='fixed')]
            assert order==item['order']
            assert ''.join(item['support'][int(k)]for k in order)==item['rank']
            if arm!='muted':assert item['rank']==''.join(sorted(item['support'],reverse=True))
            cost=int(item['cycles'])
            times[arm]+=cost
            if 100*cost<=102*lo:passed[arm]+=1
            else:
                assert 100*cost>102*hi and arm=='muted'
                muted[group]+=1
                if natural:fail[dataset]+=1
        deltas[int(s['cycles'])-int(a['cycles'])]+=1
        count['reads']+=a['observation']!='-1';count['ones']+=a['observation']=='1'
    assert len(canonical)==1920 and len(distinct)==1241
    assert size=={'canonical':1920,'pair':30,'natural':1118}
    assert count=={'reads':2423,'ones':1220}
    assert times=={'fixed':45934746,'muted':46972346,'static':45934786}
    assert passed=={'fixed':3068,'muted':2557,'static':3068}and deltas=={0:3060,5:8}
    assert muted=={'canonical':78,'pair':8,'natural':425}
    assert per=={'mnist':124,'fashion':97,'kmnist':192,'k49':707}
    assert fail=={'mnist':51,'fashion':35,'kmnist':68,'k49':272}
    assert sum(per.values())==1120 and sum(fail.values())==426
    print('PASS 3068 matched triples, 511 muted failures including 426 of 1120 natural positions at profile 10.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--artifact',type=Path)
    a=p.parse_args();witness()
    if a.artifact:records(a.artifact)

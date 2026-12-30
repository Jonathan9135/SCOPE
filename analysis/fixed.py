"""Independent finite proof check for the fixed-observation result. No solver needed."""
from itertools import combinations
from pathlib import Path
import json,csv,hashlib,argparse
P=Path(__file__).resolve().parent
if not __debug__:raise ValueError('Run with assertions enabled.')
def head(p):
    return sum(1<<w for w in p)
def observed(owner,nbr,e):
    return (e>>max(owner,nbr))&1
def fixed(e):
    return (e|(e>>1))&63
def evaluate(tab,x):
    n=0
    while type(tab)!=int:
        n+=1
        tab=tab[1+((x>>tab[0])&1)]
    return tab,n
def mirror(x,n):
    return int(format(x,'0%db'%n)[::-1],2)
def verify(out=None,base=None):
    # The bit of lowest significance denotes the leftmost region or warp.
    grouped={}
    seen=set()
    for w in range(1<<15):
        v=[(w>>(2*i))&31 for i in range(6)]
        x=sum((q!=0)<<i for i,q in enumerate(v))
        f=[int(bool(w&3))]+[int(bool((w>>(2*i))&7))for i in range(1,6)]+[int(bool(w>>13))]
        e=sum(t<<i for i,t in enumerate(f))
        assert fixed(e)==x
        seen.add(e)
        grouped.setdefault(x,set()).add(e)
    assert seen==set(range(128)) and len(grouped)==37
    bank=[('234015','213405'),('345012',),('340125',),('542301','542130'),
          ('504123',),('015234',),('023145','021345'),('253014','215304')]
    left=[5,[0,0,[2,5,6]],[1,[2,4,7],[0,7,5]]]
    right=[3,[0,3,4],[2,[5,2,1],[5,0,3]]]
    sender=[4,left,right]
    grid={}
    if base:
        b=(base/'extended/read_trade/programs.json').read_bytes()
        assert hashlib.sha256(b).hexdigest()=='86253cb1ace14f1e5ea9c6256c521c6b96d351413b8cfd7bf55005abffa307a4'
        prog=json.loads(b)['one_location']
        assert sender==prog['sender']
        assert prog['receiver']==[row[0]if len(row)==1 else [2,1,*row]for row in bank]
        dirs=base/'extended/read_trade/directions.csv'
        if dirs.is_file():
            grid={r['directions']:int(r['minimum'])for r in csv.DictReader(dirs.open())if r['count']=='1'}
    for possible in bank:
        assert all(''.join(sorted(r))=='012345'for r in possible)
        if len(possible)==2:
            j=possible[0].index('2')+1
            assert possible[0][:j]==possible[1][:j] and possible[0][j]!=possible[1][j]
    allcodes=set()
    for e in range(128):
        x=fixed(e)
        for side in [0,1]:
            m,q=evaluate(sender,x if not side else mirror(x,6))
            allcodes.add(m)
            assert q in (3,4)
            row=bank[m]
            reply=observed(2,1,e) if not side else observed(3,4,e)
            order=list(map(int,row[0 if len(row)==1 else reply]))
            if side:order=[5-i for i in order]
            assert head(order[:bin(x).count("1")])==x
    assert allcodes==set(range(8))
    results=[]
    for k in range(7):
        G=[x for x in sorted(grouped)if bin(x).count("1")==k]
        for owner in range(6):
            for nbr in [owner-1,owner+1]:
                if not 0<=nbr<6:continue
                allowed={x:set(observed(owner,nbr,e)for e in grouped[x])for x in G}
                z,u=([x for x in G if (x>>owner)&1 and allowed[x]=={b}]for b in (0,1))
                # Exhaust every pair, independent of the count formula.
                pairs={tuple(sorted((a,b)))for a,b in combinations(G,2)
                         if ((a&b)>>owner)&1 and not (allowed[a]&allowed[b])}
                assert pairs=={tuple(sorted((x,y)))for x in z for y in u}
                # The fixed-weight bound is attained by a matching and singleton rows.
                m=len(G)-min(len(z),len(u)); matched=set()
                for a,b in zip(z,u):
                    matched.update([a,b])
                    for x in (a,b):
                        choose=[owner]+[j for j in range(6) if j!=owner and (x>>j)&1]
                        assert len(choose)==k and head(choose)==x
                assert len(matched)//2+len(set(G)-matched)==m
                if k==4 and grid:assert m==grid[f'{owner}>{nbr}']
                results.append(dict(weight=k,owner=owner,neighbor=nbr,supports=len(G),
                    forced_miss=len(z),forced_hit=len(u),messages=m,
                    zero=' '.join(format(x,'06b')[::-1]for x in z),one=' '.join(format(x,'06b')[::-1]for x in u)))
    assert [(t['forced_miss'],t['forced_hit']) for t in results if t['weight']==4]==[(3,2),(3,2),(2,4),(3,4),(2,5),(2,5),(3,4),(2,4),(3,2),(3,2)]
    if out:
        with out.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n');w.writeheader();w.writerows(results)
    elif (P/'data/fixed.csv').exists():
        assert list(csv.DictReader((P/'data/fixed.csv').open()))==[{k:str(v)for k,v in a.items()}for a in results]
    print('PASS 32768 column patterns, 128 signatures, 37 supports, 70 fixed-weight minima and both 8-row orientations.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',type=Path)
    parser.add_argument('--artifact',type=Path)
    a=parser.parse_args();verify(a.export,a.artifact)

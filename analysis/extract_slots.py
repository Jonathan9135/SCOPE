"""Check both replay directions and extract the designated site for the timing plot."""
import hashlib,json,csv,gzip,io,sys
if not __debug__:raise SystemExit("Use Python without -O")
from pathlib import Path
here=Path(__file__).resolve().parent
original=Path(sys.argv[1]).resolve()
check=original/'checks/alignment'
raw=check/'observations.csv.gz'
def sha(b):
    return hashlib.sha256(b).hexdigest()
assert sha(raw.read_bytes())=='59661bdaf6d488eafc8e1c2a35c5e532b0629f60719dfa62059706ee8ac3a89c'
cert=json.loads((check/'certificate.json').read_text())
assert sha(gzip.decompress(raw.read_bytes()))==json.loads((check/'run.json').read_text())['trace_sha256']
best={}
with (original/'records/c2.classes.csv').open() as f:
    for r in csv.DictReader(f):
        x=int(r['support'])
        assert r['key']=='0' and r['representatives']=='2' and x not in best
        best[x]=int(r['best'])
        assert best[x]==cert['c2_tail'][bin(x).count("1")]['best']
assert len(best)==37
pairs={}
with gzip.open(raw,'rt') as fp:
    for line,r in enumerate(csv.DictReader(fp),1):
        rev,e,v,pos=[int(r[f]) for f in ['reverse','target','variant','pos']]
        assert 0<=e<128 and 240<=pos<264 and rev in (0,1) and v in (0,1)
        key=(e,v,pos)
        del r['reverse']
        assert rev==(key in pairs)
        if rev:assert r==pairs[key]
        else:pairs[key]=r
assert line==12288==cert['raw_replays'] and len(pairs)==6144
keep=['target','variant','pos','signature','support','word','answer','order','grid','best','paid','next_grant']+[k+str(i)for k in ('grant','done','y')for i in range(6)]
s=io.StringIO()
w=csv.DictWriter(s,fieldnames=keep,lineterminator='\n')
w.writeheader()
miss=[0,0]
for e in range(128):
    for site in range(240,264):
        a,b=(pairs[e,v,site] for v in range(2))
        assert all(a[k]==b[k]for k in ['support','word','queries','signature','answer','producer']+['y'+str(i) for i in range(6)])
        if int(a['word'])not in (0,3,7):assert all(a[k]==b[k]for k in a if k!='variant')
        if site!=261:continue
        for v,r in enumerate([a,b]):
            assert int(r['signature'])==e
            r['best']=best[int(r['support'])]
            miss[v]+=int(r['grid'])*100>102*r['best']
            w.writerow({k:r[k]for k in keep})
assert miss==[cert['target']['original_fail'],cert['target']['aligned_fail']]==[76,0]
dest=here/'data/slot-replay.csv'
assert dest.read_bytes()==s.getvalue().encode()
print('All forward/reverse traces agree. Paired deadline misses:',miss,sha(dest.read_bytes()))
print(s.getvalue().splitlines()[9:11])

"""Check the training-only H3 fit and Table 8. Python 3.9+, no dependencies.
Optionally supply the original MNIST training image IDX file (raw or gzip).
The fitted static comparison uses timing bounds. No RTL measurements are added.
"""
from pathlib import Path
from collections import Counter
from itertools import accumulate, combinations, product
from decimal import Decimal
import csv, gzip, hashlib, json, struct, sys

assert __debug__
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TRAIN_SHA = 'ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db'
H3 = (857,2592,2592,2592,544,544)
Q = tuple(accumulate(H3))

def raw_histogram(path):
    raw = Path(path).read_bytes()
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    assert hashlib.sha256(raw).hexdigest() == TRAIN_SHA
    assert struct.unpack_from('>4I',raw) == (2051,60000,28,28)
    # A nonzero byte anywhere in each 5 x 5 window marks the warp active.
    windows = [(2**40-1) << (16*j) for j in range(12)]
    histogram = Counter()
    content = memoryview(raw)
    for i in range(60000):
        for y in range(0,24,2):
            bitmap = 0
            for row in range(y,y+5):
                start = 16+784*i+28*row
                bitmap |= int.from_bytes(content[start:start+28],'little')
            x = ''.join('1' if bitmap & mask else '0' for mask in windows)
            histogram[x[:6]] += 1
            histogram[x[6:]] += 1
    return dict(sorted(histogram.items()))

def limits(z):
    body = [70+2955*int(a) for a in z]
    w = 830+sum(body)
    cuts = [q+sum(body[j:]) for j,q in enumerate(Q)]
    return (1767+max([w]+[t-3*j for j,t in enumerate(cuts)]),
            1767+max([w+20]+[t+3+11*max(0,j-1) for j,t in enumerate(cuts)]))

def fit(freq):
    space = sorted({''.join(str(a|b) for a,b in zip(e,e[1:]))
                    for e in product((0,1),repeat=7)})
    assert len(space)==37 and set(freq)<=set(space)
    triples = [i for i in range(64) if bin(i).count('1')==3]
    cover = {t:sum(1<<i for i,m in enumerate(space)
                   if bin(int(m,2)&t).count('1')==min(m.count('1'),3)) for t in triples}
    best, nbest, examined = sum(freq.values())+1, 0, 0
    for bank in combinations(triples,8):
        examined += 1
        union = 0
        for t in bank:
            union |= cover[t]
        missing = ((1<<len(space))-1) ^ union
        loss = 0
        while missing and loss<=best:
            bit = missing & -missing
            loss += freq.get(space[bit.bit_length()-1],0)
            missing ^= bit
        if loss<best:
            first, best, nbest = bank, loss, 0
        if loss==best:
            nbest += 1
    assert (examined,nbest,best)==(125970,1,64)
    orders = [''.join(str(j) for b in '10' for j,v in enumerate(format(t,'06b')) if v==b)
              for t in first]
    policy = {}
    for m in space:
        optlo,opthi = limits(sorted(m,reverse=True))
        candidates = []
        for j,order in enumerate(orders):
            lo,hi = limits([m[int(i)] for i in order])
            candidates.append((hi,j,lo))
        hi,j,lo = min(candidates)
        late = 100*lo>102*opthi
        assert late != (100*hi<=102*optlo)
        policy[m] = (late,lo,hi,optlo,j)
    assert sum(n for m,n in freq.items() if policy[m][0])==best
    return orders,policy,dict(candidates=examined, optima=nbest, train_misses=best, orders=orders)

def test(orders,policy):
    # No test image, measured cycle, or post hoc bank is used to select rows.
    hist = Counter()
    images_with_miss = passes = lo_sum = hi_sum = 0
    ratios = []
    with gzip.open(DATA/'application/sites.csv.gz','rt') as f:
        stream = csv.DictReader(f)
        for image in range(10000):
            missed = opt = bound = 0
            for site in range(24):
                r = next(stream)
                assert (int(r['image']),int(r['site']))==(image,site)
                m = r['support']
                late,lo,hi,optlo,j = policy[m]
                if late:
                    hist[m] += 1
                    missed += 1
                assert optlo==int(r['lo'])
                lo_sum += lo
                hi_sum += hi
                opt += optlo
                bound += hi
            images_with_miss += bool(missed)
            passes += 100*bound<=102*opt
            ratios.append(bound/opt)
        assert next(stream,None) is None
    assert hist=={'100110':2,'101100':3,'110110':5}
    assert (images_with_miss,passes)==(9,10000)
    assert (lo_sum,hi_sum)==(3512409078,3516733226)
    assert max(ratios)<1.0105
    original = json.loads((DATA/'static-fit.json').read_text())
    assert orders==original['eight_orders']
    assert original['static_banks'][0]['optimal_triple_sets']==1
    assert all(policy[x][4]==r['hint'] for x,r in original['assignment_for_observed_supports'].items())
    return dict(late_sites=sum(hist.values()), late_by_support=hist, affected_images=images_with_miss,
                certified_images=passes, highest_image_bound_ratio=max(ratios), lower_ticks=lo_sum, upper_ticks=hi_sum)

def area():
    with (DATA/'bank.csv').open() as f:
        rows = {(r['family'],int(r['depth']),r['design']):r for r in csv.DictReader(f)}
    tex = (ROOT/'cost.tex').read_text()
    for label,key in [('Mask (6)','direct6'),('Static (4)','static11_case'),('SCOPE (3)','one_location')]:
        alone = rows['field',0,key]
        values = [f"{Decimal(rows[family,depth,key]['area_um2']):,.2f}"
                  for family,depth in [('field',0),('field',24),('readback8',24)]]
        values.extend([f"{Decimal(alone['setup_ns_20']):.2f}",f"{Decimal(alone['hold_ns']):.3f}"])
        assert ' & '.join([label,*values]) in tex
    comparisons = {}
    for family,depth,baseline,expected in [
        ('field',0,'static11_case','14.91'),('field',24,'static11_case','-11.09'),
        ('field',24,'direct6','-31.86'),('readback8',24,'static11_case','2.70'),
        ('readback8',24,'direct6','4.32')]:
        a,b = (Decimal(rows[family,depth,k]['area_um2']) for k in ('one_location',baseline))
        assert f'{100*(a/b-1):.2f}'==expected
        assert expected.lstrip('-')+r'\%' in tex
        comparisons[f'{family}_{depth}_vs_{baseline}'] = float(f'{100*(a/b-1):.2f}')
    return comparisons

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="?", help="raw or gzipped MNIST training IDX")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    counts = json.loads((DATA/'training-supports.json').read_text())
    assert sum(counts.values())==1440000 and len(counts)==36
    if args.images:
        assert raw_histogram(args.images)==counts
    orders,policy,train = fit(counts)
    test_result = test(orders,policy)
    ratios = area()
    if args.json:
        print(json.dumps(dict(input_sites=sum(counts.values()), raw_idx_verified=bool(args.images),
                              train=train, test_bounds=test_result, area_change_percent=ratios), indent=2))
    else:
        if args.images:
            print("All training frequencies match the original MNIST images.")
        print("Training-only choice matched the retrospective choice. Ten late sites in nine test images. All 10000 image bounds pass.")
        print("Table 8 and all five area changes match the queue sweep.")

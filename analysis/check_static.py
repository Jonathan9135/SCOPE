"""One H3 trace only. Audit actual cycles and bound static lookup tables after observation.

Run under normal Python 3.9+ from anywhere. The static comparator is a model
calculation on these test supports, not another RTL replay or a held-out result.
Only fixed-work, single-outstanding-load, independent launches are compared.
"""
import csv, gzip, hashlib, itertools, json, math
from collections import Counter
from functools import lru_cache
from pathlib import Path

assert __debug__
D = Path(__file__).resolve().parent / 'data' / 'application'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(D/'statistics.json') == 'aa88ca02807cf5d79da9c80162d70b67a6632ce3051069489ab63b14af498235'
data = json.loads((D/'statistics.json').read_bytes())
for name, digest in data['derived_files'].items():
    assert sha(D/name) == digest
S = (857, 2592, 2592, 2592, 544, 544)
assert tuple(data['launch_service']) == S
Q = tuple(itertools.accumulate(S))

@lru_cache(None)
def bounds(z):
    # Work and release lemma, zero-based claim positions and minimum stores.
    body = [3025 if x == '1' else 70 for x in z]
    k = 64*6 + 2 + 166 + 60 + 6*141 + 306 + 3
    work = 5*166 + sum(body)
    cuts = [q + sum(body[i:]) for i, q in enumerate(Q)]
    lo = k + max([work] + [v - 3*i for i,v in enumerate(cuts)])
    hi = k + max([work+20] + [v + 3 + 11*max(0,i-1) for i,v in enumerate(cuts)])
    return lo, hi

# Check every one of the 64 possible rank strings. For H3, the first three
# claims must contain exactly min(3, number of active warps) active warps.
for word in itertools.product('01', repeat=6):
    z = ''.join(word)
    opt_lo, opt_hi = bounds(''.join(sorted(z, reverse=True)))
    lo, hi = bounds(z)
    if z[:3].count('1') == min(3,z.count('1')):
        assert 100*hi <= 102*opt_lo
    else:
        assert 100*lo > 102*opt_hi

masks = Counter()
affected = Counter()
sums = Counter()
per_image = []
with gzip.open(D/'sites.csv.gz', 'rt') as fp, (D/'images.csv').open() as fi:
    stream = csv.DictReader(fp)
    for index, image in enumerate(csv.DictReader(fi)):
        assert int(image['image']) == index
        batch, values = [], Counter()
        for j in range(24):
            row = next(stream)
            assert (int(row['image']), int(row['site'])) == (index, j)
            m = row['support']
            batch.append(m)
            masks[m] += 1
            floor = bounds(''.join(sorted(m, reverse=True)))[0]
            assert floor == int(row['lo'])
            f, u, b = (int(row[a]) for a in ('fixed','muted','static'))
            assert floor <= f == b <= u
            assert (u > f) == (row['muted_status'] == 'miss')
            assert row['fixed_status'] == row['static_status'] == 'pass'
            values.update(fixed=f, muted=u, static=b, lo=floor)
            if u > f:
                affected.update(sites=1, fixed=f, muted=u)
        assert all(v == int(image[k]) for k,v in values.items())
        sums.update(values)
        per_image.append(batch)
    assert next(stream, None) is None and len(per_image) == 10000
assert all(sums[k] == data['arms'][k]['ticks'] for k in ('muted','fixed','static'))
assert affected['muted'] - affected['fixed'] == sums['muted'] - sums['fixed']
u, f, floor = (sums[k] for k in ('muted','fixed','lo'))

# For single-site guarantees, the 720 static orders collapse to 20 triples.
# A support-aware sender can choose any one of the entries by support.
triples = [format(x,'06b') for x in range(64) if bin(x).count("1") == 3]
def serves(m,t):
    return bin(int(m,2) & int(t,2)).count("1") == min(m.count('1'),3)
alphabet = sorted(masks)
cover = {t:sum(1<<j for j,m in enumerate(alphabet) if serves(m,t)) for t in triples}
def best_bank(k):
    best, num, first = 240001, 0, None
    for bank in itertools.combinations(triples,k):
        ok = 0
        for t in bank:
            ok |= cover[t]
        lost = ((1<<len(masks))-1) ^ ok
        cost = 0
        while lost and cost <= best:
            bit = lost & -lost
            cost += masks[alphabet[bit.bit_length()-1]]
            lost ^= bit
        if cost < best:
            best, num, first = cost, 0, bank
        if cost == best:
            num += 1
    return dict(entries=k, tables_examined=math.comb(len(triples),k),
                fewest_late_sites=best, optimal_triple_sets=num, one_bank=first)

banks = [best_bank(k) for k in [8,9,10]]
def realize(t):
    return ''.join(str(i) for b in '10' for i,x in enumerate(t) if x==b)
orders = [realize(t) for t in banks[0]['one_bank']]
def assignment(m):
    ranks = [''.join(m[int(x)] for x in order) for order in orders]
    opt_lo = bounds(''.join(sorted(m,reverse=True)))[0]
    hi,j = min((bounds(z)[1],j) for j,z in enumerate(ranks))
    return dict(hint=j, lo=opt_lo, static_upper=hi, site_pass=(100*hi <= 102*opt_lo))
mapping = {m:assignment(m) for m in masks}
miss = {m:masks[m] for m,x in mapping.items() if not x['site_pass']}
assert sum(miss.values()) == banks[0]['fewest_late_sites']
upper = [sum(mapping[m]['static_upper'] for m in a) for a in per_image]
lower = [sum(mapping[m]['lo'] for m in a) for a in per_image]
assert sum(lower)==floor
out = dict(scope='Post hoc H3, observed supports, minimum stores. Static comparator is analytical only.',
           rtl_ticks=sums, changed_sites=affected,
           changed_site_fraction=affected['sites']/240000,
           changed_baseline_cycle_fraction=affected['muted']/u,
           changed_site_speedup=affected['muted']/affected['fixed'],
           total_speedup=u/f, total_cycles_saved=u-f, reduction=(u-f)/u,
           muted_to_oracle_speedup_upper=u/floor, fixed_to_oracle_speedup_upper=f/floor,
           captured_savings_lower=(u-f)/(u-floor), support_count=len(masks),
           static_banks=banks, eight_orders=orders, missed_supports=miss,
           images_with_local_miss=sum(any(m in miss for m in a) for a in per_image),
           certified_image_passes=sum(100*v <= 102*w for v,w in zip(upper,lower)),
           worst_image_vs_opt_upper=max(v/w for v,w in zip(upper,lower)),
           eight_order_sum_upper=sum(upper), eight_order_over_fixed_upper=sum(upper)/f,
           assignment_for_observed_supports=mapping)
assert (json.dumps(out,sort_keys=True,indent=2)+'\n').encode()==(D.parent/'static-fit.json').read_bytes()
print('Verified three static bank minima, upper bounds and paired gains.')

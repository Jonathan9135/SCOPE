#!/usr/bin/env python3
"""Standalone reanalysis. NumPy for independent FP32 CNN, no project imports."""
import argparse,csv,datetime,gzip,hashlib,io,json,math,re,struct
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
if not __debug__: raise RuntimeError("Assertions must be enabled")
ARMS=('fixed','muted','static')
DIGEST='09b2f0dd17ac3dcfb6a6ad5251d182399ff87b6444a0fdebe66395b02d1701cc'
READ=(857,2592,2592,2592,544,544)
LAT=([81]*4+[74]+[17]*27)+[81]*96+[17]*64
assert tuple(sum(LAT[i:i+32])for i in range(0,192,32))==READ
def sha(b):return hashlib.sha256(b).hexdigest()
def get(p):return json.loads(p.read_bytes())
def as_json(v):return (json.dumps(v,indent=2,sort_keys=True,ensure_ascii=True)+'\n').encode()
def parse(b):return list(csv.DictReader(io.StringIO(b.decode('ascii'))))
def csvbytes(rows):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows);return out.getvalue().encode('ascii')
def checkrecord(path,digest):
    b=path.read_bytes()
    assert sha(b)==digest, path
    return b
def validate(root):
    info=json.loads(checkrecord(root/'lock.json',DIGEST))
    assert tuple(info['arms'])==ARMS and tuple(info['read_ticks'])==READ and info['profile']==10
    base=root/'setup'
    programs=json.loads(checkrecord(base/'programs.json',info['programs']))
    checkrecord(base/'program.hex',info['firmware'])
    for arm,d in info['models'].items():
        for key,h in d['files'].items():checkrecord(base/(arm+'_'+key),h)
    data={}
    for name,h in info['files'].items():
        data[name]=gzip.decompress((base/(name+'.gz')).read_bytes())
        assert sha(data[name])==h
    u8=np.frombuffer(data['t10k-images-idx3-ubyte'],np.uint8,offset=16).reshape(10000,28,28)
    gt=np.frombuffer(data['t10k-labels-idx1-ubyte'],np.uint8,offset=8)
    pred=np.fromstring(data['basic-predictions.txt'].decode('ascii'),sep=' ',dtype=np.int32)
    reference=np.frombuffer(data['reference-logits.bin'],'<f4').reshape(10000,10)
    assert gt.shape==pred.shape==(10000,) and np.array_equal(pred,reference.argmax(1))
    model=data['model.bin']
    assert len(model)==4748 and model[:8]==b'SCNNA001'
    w=np.frombuffer(model,'<f4',offset=76)
    mean,scale=np.frombuffer(model,'<f4',count=2,offset=52)
    lut=(np.arange(256,dtype=np.float32)/np.float32(255)-mean)*scale
    assert lut.dtype==np.float32 and lut.view('<u4')[0]==0xbed920e7
    return programs,u8,gt,pred,reference,w,lut
def tensors(raw,w,lut):
    # Derive six 5x5 windows per site by striding the actual input, no ranking lookup.
    pix=np.lib.stride_tricks.sliding_window_view(raw,(5,5),axis=(1,2))[:,::2,::2].copy()
    assert pix.shape==(4,12,12,5,5)
    words=lut[pix].reshape(96,6,25)
    records=np.full((96,6,32),lut[0],dtype='<f4')
    records[:,:,:25]=words
    values=np.broadcast_to(w[75:78],(96,6,3)).copy()
    kernels=w[:75].reshape(3,25)
    for k in range(25):
        prod=np.multiply(words[:,:,k,None],kernels[:,k])
        np.add(values,prod,out=values)
    flags=(pix.reshape(96,6,25)!=0).any(axis=2)
    responses=(pix.reshape(96,6,5,5)[:,2,:,:3]!=0).any(axis=(1,2))
    return records,values.tobytes(),flags,responses
def classify(raw,w):
    c=np.frombuffer(raw,'<f4').reshape(4,12,12,3)
    p=np.maximum(c,np.float32(0)).reshape(4,6,2,6,2,3).max(axis=(2,4))
    fc=p.transpose(0,3,1,2).reshape(4,108)
    z=np.broadcast_to(w[1158:],(4,10)).copy()
    weights=w[78:1158].reshape(10,108)
    for k in range(108):
        prod=np.multiply(fc[:,k,None],weights[:,k])
        np.add(z,prod,out=z)
    return z,z.argmax(1)
@lru_cache(None)
def bounds(rank):
    # Guarded S1 >= 857 version of the work / release lemma, zero-based claim positions.
    suffix=[70*len(rank[j:])+2955*rank[j:].count('1') for j in range(6)]
    lo=830+suffix[0]
    hi=lo+20
    for j,t in enumerate(suffix):
        q=sum(READ[:j+1])
        lo=max(lo,q+t-3*j)
        hi=max(hi,q+t+3+11*max(j-1,0))
    return 1767+lo,1767+hi
def verdict(ticks,L,U):
    assert 0<L<=U<=ticks
    if 100*ticks<=102*L:return 'pass'
    if 100*ticks>102*U:return 'miss'
    return 'unresolved'
def decide(tree,active,reply,arm):
    q=tree['sender']
    while isinstance(q,list):q=q[1+int(active[q[0]])]
    cell=tree['receiver'][q]
    if isinstance(cell,list):
        assert cell[:2]==[2,1] and arm!='static'
        return q,cell[2+int(reply and arm=='fixed')],int(reply)
    return q,cell,-1
def frames(log):
    end=b'BATCH_PASS 96\nGRIDSIM_DONE grids=1 nsm=1\n'
    assert log.endswith(end)
    raw=log[:-len(end)].split(b'FRAME ')
    assert len(raw)==97 and raw[0]==b''
    out=[]
    for idx,body in enumerate(raw[1:]):
        n,text=body.split(b' ',1)
        assert int(n)==idx
        out.append(text)
    return out
def logmetric(lines,key):
    val,=[v for v in lines if v.startswith(key+b' ')]
    return {k:int(v)for k,v in re.findall(rb'([a-z0-9_]+)=([0-9]+)(?= |$)',val)}
def event(text,word,order,obs,expected_work):
    lines=text.splitlines()
    assert lines[:3]==[('%d 10'%word).encode(),('LAUNCH_HINT %d'%word).encode(),('PIN_CHANGED %d'%(255-word)).encode()]
    def numbers(k): return [tuple(map(int,l.split()[1:])) for l in lines if l.startswith(k+b' ')]
    claims=numbers(b'CLMX');grants=numbers(b'READ_AT')
    assert len(claims)==len(grants)==6
    starts=[]
    for j,(c,g)in enumerate(zip(claims,grants)):
        start=c[0]-3
        assert c[1:]==(int(order[j]),int(order[j]),96)
        assert g==(j,int(order[j]),start+14+LAT[32*j])
        starts.append(start)
    paid=numbers(b'PAID')
    if obs==-1:assert not paid
    else:
        j=order.index('2')
        assert paid==[(starts[j]+8+sum(LAT[32*j:32*j+25]),1,2,24,obs)]
    grid=logmetric(lines,b'GRIDSIM')
    phase=logmetric(lines,b'E6PHASE')
    bonus=logmetric(lines,b'BONUSSTAT')
    seq=logmetric(lines,b'E5SEQ')
    clk=grid[b'cycles']
    assert grid[b'seed']==518106101 and grid[b'start']==571
    assert clk==phase[b'end']-phase[b'start']==seq[b'cycles']+1==bonus[b'cycles']+1
    assert phase[b'start']==566 and phase[b'gacc']==210 and phase[b'gwait']==sum(READ)+306-210
    assert seq[b'err']==bonus[b'err']==0
    assert seq[b'inst']==bonus[b'inst']==expected_work==bonus[b'picks']-bonus[b'replays']
    assert (b'grid issued 1 peak 1 used 0001 retired 0001 cycles %d instructions %d'%(clk,expected_work))in lines
    return clk,bonus[b'replays'],' '.join(map(str,starts))
def read_block(root,index,blockhash,ctx):
    programs,imgs,labels,preds,reference,w,lut=ctx
    folder=root/'blocks'/('%05d'%index)
    block=json.loads(checkrecord(folder/'complete.json',blockhash))
    assert block['first']==index and block['lock']==DIGEST and len(block['files'])==16
    data={k:checkrecord(folder/k,h) for k,h in block['files'].items()}
    packed,desired,flags,obs=tensors(imgs[index:index+4],w,lut)
    summary=parse(data['images.csv'])
    metadata=json.loads(data['runs.json'])
    rec=parse(gzip.decompress(data['records.csv.gz']))
    assert len(summary)==12 and len(rec)==288
    details=[dict(image=index+k//24,site=k%24) for k in range(96)]
    rows=[dict(image=i,label=int(labels[i]),prediction=int(preds[i]),correct=int(labels[i]==preds[i]))for i in range(index,index+4)]
    for ai,arm in enumerate(ARMS):
        tree=programs['none' if arm=='static'else 'one_location']
        log,backlog,y,back=[gzip.decompress(data[arm+'/'+key+'.gz'])for key in ('f.log','r.log','f.out','r.out')]
        assert y==desired==np.frombuffer(back,'<f4').reshape(96,18)[::-1].tobytes()
        txt=frames(log)
        assert txt==frames(backlog)[::-1]
        z,guess=classify(y,w)
        assert z.tobytes()==reference[index:index+4].tobytes() and np.array_equal(guess,preds[index:index+4])
        packets=[]
        for k,body in enumerate(txt):
            item=details[k];image,site=item['image'],item['site']
            word,order,reply=decide(tree,flags[k],obs[k],arm)
            x=packed[k].tobytes()
            packets.append(bytes([word,10])+x)
            mask=''.join('1'if b else '0'for b in flags[k])
            rank=''.join(mask[int(ch)]for ch in order)
            best=''.join(sorted(mask,reverse=True))
            if arm!='muted':assert rank==best
            commits=174+276*mask.count('1')
            ticks,retries,starts=event(body,word,order,reply,commits)
            L,fu=bounds(best)
            lo,hi=bounds(rank)
            assert lo<=ticks<=hi
            rv=rec[k*3+ai]
            assert (rv['arm'],int(rv['image']),int(rv['site']),rv['variant'])==(arm,image,site,'mnist_%05d'%image)
            assert (rv['input_hash'],rv['output_hash'])==(sha(x),sha(y[72*k:72*(k+1)]))
            assert (rv['support'],rv['order'],rv['rank'],rv['starts'])==(mask,order,rank,starts)
            assert tuple(int(rv[t]) for t in ('launch','observation','cycles','commits','retries','floor','feasible'))==(word,reply,ticks,commits,retries,L,fu)
            if ai==0:item.update(support=mask,commits=commits,lo=L,hi=fu,observed=reply)
            if ai==1:assert word==item['fixed_hint'] and reply==item['observed']
            item['hi']=min(item['hi'],ticks)
            item[arm]=ticks;item[arm+'_hint']=word;item[arm+'_order']=order;item[arm+'_rank']=rank;item[arm+'_retries']=retries
        for pos,(sequence,events,output)in enumerate(((packets,log,y),(packets[::-1],backlog,back))):
            assert metadata[arm][pos]==dict(count=96,key='fr'[pos],input_hash=sha(b''.join(sequence)),log_hash=sha(events),output_hash=sha(output))
        for k,rs in enumerate(rows):
            ix=k+index
            value=sum(site[arm]for site in details[24*k:24*k+24])
            assert summary[ai*4+k]==dict(arm=arm,image=str(ix),prediction=str(guess[k]),label=str(labels[ix]),
                     correct=str(int(guess[k]==labels[ix])),logit_sha256=sha(z[k].tobytes()),ticks=str(value))
            rs[arm]=value
    for k,rs in enumerate(rows):
        group=details[24*k:24*k+24]
        rs.update(lo=sum(x['lo']for x in group),hi=sum(x['hi']for x in group))
        for x in group:
            for a in ARMS:x[a+'_status']=verdict(x[a],x['lo'],x['hi'])
            for a in ARMS[1:]:x[a+'_minus_fixed']=x[a]-x['fixed']
        for a in ARMS:
            rs[a+'_status']=verdict(rs[a],rs['lo'],rs['hi'])
            rs[a+'_site_misses']=sum(x[a+'_status']=='miss' for x in group)
            rs[a+'_site_unresolved']=sum(x[a+'_status']=='unresolved'for x in group)
        for a in ARMS[1:]:rs[a+'_minus_fixed']=rs[a]-rs['fixed']
        rs['order_changes']=sum(x['fixed_order']!=x['muted_order'] for x in group)
        rs['rank_changes']=sum(x['fixed_rank']!=x['muted_rank']for x in group)
    return rows,details
def countdict(c,keys):
    return {k:c[k] for k in keys}
def verdicts(counts):
    return countdict(counts,['pass','miss','unresolved'])
def delta_summary(hist):
    return dict(faster=sum(v for k,v in hist.items()if k>0),tie=hist[0],
                slower=sum(v for k,v in hist.items()if k<0),worst=min(hist),best=max(hist),
                total_saved=sum(k*v for k,v in hist.items()))
def compare(rows,arm):
    hist=Counter(r[arm]-r['fixed']for r in rows)
    return delta_summary(hist)
def count_delta(dst,r):
    dst.update([r])
def audit(root,n,dest):
    ctx=validate(root)
    checkpoint=root/('verified_%05d.json'%n)
    control=get(checkpoint)
    assert n in (256,1024,5000,10000)
    assert (control['lock'],control['images'],control['primary'],control['reverse'],control['per_arm'],len(control['blocks']))==(DIGEST,n,72*n,72*n,24*n,n//4)
    marker=sha(checkpoint.read_bytes())
    assert ('CHECKPOINT %d %s'%(n,marker)) in (root/'events.log').read_text()
    dest.mkdir(parents=True,exist_ok=False)
    images=[];sites=Counter();classes={a:Counter() for a in ARMS}
    above={a:Counter() for a in ARMS}
    site_delta={a:Counter()for a in ARMS[1:]}
    measures=Counter()
    same=Counter()
    witness=Counter()
    stubs={}
    with (dest/'sites.csv.gz').open('xb') as out,gzip.GzipFile(filename='',fileobj=out,mode='wb',compresslevel=5,mtime=0)as sink:
        for i,h in enumerate(control['blocks']):
            rows,details=read_block(root,4*i,h,ctx)
            images.extend(rows)
            buf=csvbytes(details)
            sink.write(buf.split(b'\n',1)[1] if i else buf)
            for d in details:
                for a in ARMS:
                    classes[a][d[a+'_status']]+=1
                    sites[a]+=d[a];measures[a]+=d[a+'_retries']
                measures['commits']+=d['commits']
                for a in ARMS[1:]:site_delta[a][d[a]-d['fixed']]+=1
                t='hit' if d['observed']==1 else ('miss' if d['observed']==0 else 'unused')
                v='faster' if d['fixed']<d['muted']else ('tie' if d['fixed']==d['muted']else 'slower')
                witness[t,v]+=1
                # Overlap of the observed workload with firmware response categories.
                same[d['support'],d['fixed_rank'],d['muted_rank'],d['fixed'],d['muted'],d['static']]+=1
            if (i+1)%250==0 or i+1==len(control['blocks']):print('independent raw audit',len(images),'images',flush=True)
    assert [r['image']for r in images]==list(range(n))
    for r in images:
        for a in ARMS:
            above[a][r[a+'_status']]+=1
    assert all(sum(c.values())==24*n for c in classes.values())
    assert all(sum(c.values())==n for c in above.values())
    assert all(sum(r[a]for r in images)==sites[a] for a in ARMS)
    correct=sum(r['correct']for r in images)
    truth=ctx[2][:n];guess=ctx[3][:n]
    assert correct==int((truth==guess).sum())
    stat=dict(dataset='MNIST official test prefix 0..%d'%(n-1),profile=10,service='H3',launch_service=list(READ),
        images=n,sites_per_image=24,matched_sites=n*24,primary=n*72,repeat=n*72,verified_blocks=n//4,service_store_ticks=306,
        source_lock=DIGEST,checkpoint_digest=marker,verified_forward_reverse=n*72,correct=correct,
        incorrect=n-correct,accuracy_percent=100*correct/n,
        bitwise_logits_per_arm=n*10,matched_predictions_per_arm=n,bitwise_conv_values_per_arm=n*432,
        fp32_scores_sha256=sha(ctx[4][:n].tobytes()),reference_predictions_sha256=sha(guess.astype(np.uint8).tobytes()),
        work_commits_per_arm=measures['commits'],order_changes=sum(r['order_changes']for r in images),
        rank_changes=sum(r['rank_changes']for r in images),images_changing_order=sum(bool(r['order_changes'])for r in images),
        images_changing_rank=sum(bool(r['rank_changes'])for r in images),
        arms={},comparisons={},strata={a:{k:witness[a,k]for k in ('faster','tie','slower')} for a in ('hit','miss','unused')})
    for a in ARMS:
        stat['arms'][a]=dict(ticks=sites[a],mean_per_image=sites[a]/n,
            retries=measures[a],site=verdicts(classes[a]),image=verdicts(above[a]),
            images_with_site_miss=sum(r[a+'_site_misses']>0 for r in images),
            images_with_site_miss_but_pass=sum(r[a+'_site_misses']>0 and r[a+'_status']=='pass' for r in images),
            images_with_site_miss_but_unknown=sum(r[a+'_site_misses']>0 and r[a+'_status']=='unresolved' for r in images))
    for a in ARMS[1:]:
        sd=delta_summary(site_delta[a]);im=compare(images,a)
        assert sd['total_saved']==im['total_saved']==sites[a]-sites['fixed']
        s=np.array([r[a+'_minus_fixed']for r in images])
        stat['comparisons'][a]=dict(ratio=sites[a]/sites['fixed'],reduction_percent=100*(sites[a]-sites['fixed'])/sites[a],
            sites=sd,images=im,example_greatest_saving=int(s.argmax()),example_least_saving=int(s.argmin()),
            median_saved=float(np.median(s)),mean_saved=float(np.mean(s)),q25_saved=float(np.quantile(s,0.25)),
            q75_saved=float(np.quantile(s,0.75)),site_delta_histogram=dict(sorted(site_delta[a].items())))
    by_digit=[]
    for digit in range(10):
        group=[r for r in images if r['label']==digit]
        right=sum(r['correct']for r in group)
        val=dict(digit=digit,images=len(group),correct=right,accuracy_percent=100*right/len(group))
        for a in ARMS:
            val[a+'_ticks']=sum(r[a]for r in group)
            val[a+'_miss_images']=sum(r[a+'_status']=='miss' for r in group)
            val[a+'_miss_sites']=sum(r[a+'_site_misses']for r in group)
        for a in ARMS[1:]:val[a+'_over_fixed']=val[a+'_ticks']/val['fixed_ticks']
        by_digit.append(val)
    assert sum(r['images']for r in by_digit)==n
    for name,data in (('images.csv',images),('by_digit.csv',by_digit),
                      ('site_patterns.csv',[dict(zip(['support','fixed_rank','muted_rank','fixed','muted','static','sites'],[*k,v])) for k,v in sorted(same.items())])):
        (dest/name).write_bytes(csvbytes(data))
    stat['derived_files']={p.name:sha(p.read_bytes())for p in sorted(dest.iterdir()) if p.is_file()}
    (dest/'statistics.json').write_bytes(as_json(stat))
    print('PASS',n,correct,dict(sites),stat['comparisons']['muted']['ratio'],flush=True)
    return stat
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('images',type=int,choices=(256,1024,5000,10000))
    p.add_argument('output',type=Path)
    opt=p.parse_args()
    audit(opt.source,opt.images,opt.output)

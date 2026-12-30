"""S658. Source validation, anonymous reconstruction and held-run EEG margins."""
from pathlib import Path
import numpy as np,pandas as pd
import concurrent.futures as cf
import json,hashlib,re,sys
from new_p300 import D,BASE,ROOT,manifest,fetch,save,digest,tab
from clip_chain import chain
from flash_lda import moments,head,combine,margin

Y=BASE/'s658panel'
LIB=BASE/'run31/chain.so'
SITES='Cz Pz CPz POz PO7 PO8 O1 O2'.split()
FILES='_eeg.edf _events.tsv _channels.tsv _eeg.json _events.json'.split()
WIDTH=800
LIMIT=400
M=195
G=13


def edf(p,tsv,channels):
    b=p.read_bytes()
    assert b[:8]==b'0       'and b[192:197]==b'EDF+C'
    n,k,d,h=int(b[236:244]),int(b[252:256]),float(b[244:252]),int(b[184:192])
    assert (k,d,h)==(33,1,8704)
    def field(loc,w,fmt=float):
        return [fmt(b[256+k*loc+i*w:256+k*loc+(i+1)*w].strip().decode('latin1'))for i in range(k)]
    names=field(0,16,str)
    sizes=field(216,8,int)
    assert names[-1]=='EDF Annotations'and sizes[:-1]==[1000]*32
    assert list(channels.name)==names[:-1] and (channels.type=='EEG').all()
    assert all(v=='uV'for v in field(96,8,str)[:-1])
    sel=[names.index(s)for s in SITES]
    a,c,l,r=[np.asarray(field(start,8)[:-1])[sel]for start in [104,112,120,128]]
    assert (r>l).all()and(c>a).all()
    scale=(c-a)/(r-l)
    raw=np.frombuffer(b,offset=h,dtype='<i2').reshape(n,sum(sizes))
    x=np.ascontiguousarray(raw[:,:32000].reshape(n,32,1000)[:,sel].transpose(1,0,2)).reshape(8,-1)
    # Second sample reader with explicit offsets; includes every retained sample.
    other=np.ndarray((32,n,1000),'<i2',buffer=b,offset=h,strides=(2000,2*sum(sizes),2))
    assert np.array_equal(x,other[sel].reshape(8,-1))
    starts=[];marks=[];types=[]
    for s in raw[:,32000:]:
        row=s.tobytes().rstrip(b'\0').split(b'\0')
        assert row[0].endswith(b'\x14\x14')
        starts.append(float(row[0][:-2]))
        for v in row[1:]:
            t,desc,z=v.split(b'\x14')
            assert not z and desc in [b'NonTarget',b'Target']
            marks.append(float(t.split(b'\x15')[0]))
            types.append(1 if desc==b'NonTarget'else 2)
    np.testing.assert_allclose(np.array(starts)-starts[0],np.arange(n),atol=1.e-6,rtol=0)
    assert len(marks)==len(tsv)>0
    sample=(np.array(marks)-starts[0])*1000
    np.testing.assert_array_equal(np.rint(sample).astype(int),tsv['sample'])
    np.testing.assert_array_equal(types,tsv.value)
    np.testing.assert_array_equal(tsv.trial_type,np.where(tsv.value==2,'Target','NonTarget'))
    np.testing.assert_allclose(tsv.onset*1000,tsv['sample'],atol=1.e-6,rtol=0)
    return x,scale,float(np.max(np.abs(sample-tsv['sample'])))


def recording(i,j):
    root=f'sub-{i}/ses-0/eeg/sub-{i}_ses-0_task-p300_run-{j}'
    for suffix in FILES:fetch(root+suffix)
    f,t,c,s,e=[D/'nm'/(root+suffix)for suffix in FILES]
    side=json.loads(s.read_text())
    assert side['SamplingFrequency']==1000
    ts=pd.read_csv(t,sep='\t')
    x,scale,err=edf(f,ts,pd.read_csv(c,sep='\t'))
    ticks=ts['sample'].values.astype(np.int64)
    assert np.all(np.diff(ticks)>0)
    can=ticks+WIDTH<=x.shape[1]
    assert can[0]and (np.diff(can.astype(int))<=0).all()
    parts=np.split(np.arange(len(ticks)),np.flatnonzero(np.diff(ticks)>LIMIT)+1)
    complete=[q for q in parts if len(q)==M and can[q].all()]
    use=(i,j)!=(9,3)
    info=dict(person=i,run=j,kept=int(use),signals=x.size,events=len(ticks),sources=f.stat().st_size,
              max_rounding=err,windows=int(can.sum()),segments=len(parts),full=len(complete),short=int((~can).sum()),
              retained=M*len(complete)if use else 0)
    if not use:return info,None
    ix=np.stack(complete)if complete else np.empty((0,M),int)
    mat=ticks[can,None]+np.arange(WIDTH)
    assert mat.min()>=0
    y=(ts.value.values==2).astype(np.int8)[can]
    trials=np.empty((len(y),len(SITES),16))
    for u,row in enumerate(x):
        q=row[mat].reshape(len(y),16,50)
        r=q.mean(-1)
        trials[:,u]=(r-r[:,:1])*scale[u]
    assert np.isfinite(trials).all()
    return info,dict(y=y,x=trials.reshape(len(y),-1),pz=x[1,mat],time=ticks[can],index=ix,
                     length=x.shape[1],run=np.full(len(y),j))


def anonymous(x):
    chains,nxt,dt,bad=chain(x,LIB,LIMIT)
    full=np.asarray([p for p in chains if len(p)==M],dtype=np.int64).reshape(-1,M)
    return full,nxt,dt,bad


def compare(kind,pred,truth,run,ticks):
    full,nxt,dt,bad=pred
    keys={tuple(row)for row in truth}
    assert len(keys)==len(truth)
    exact=sum(tuple(row)in keys for row in full)
    j=np.flatnonzero(nxt>=0)
    a,b=j,nxt[j]
    hit=(run[a]==run[b])&((ticks[b]-ticks[a])==dt[a])
    can=np.zeros_like(nxt)-1
    for u in np.unique(run):
        ids=np.flatnonzero(run==u)
        order=ids[np.argsort(ticks[ids])]
        pairs=np.diff(ticks[order])<=LIMIT
        can[order[:-1][pairs]]=order[1:][pairs]
    return dict(kind=kind,events=len(run),expected=int((can>=0).sum()),edges=len(j),
                exact_edges=int((hit&(can[j]==b)).sum()),spurious=int((~(hit&(can[j]==b))).sum()),
                ambiguous=bad,full=len(keys),found=len(full),exact=exact)


def participant(i):
    ledger=[];roster=[];index=[];offset=0
    for j in range(10):
        try:r,data=recording(i,j)
        except Exception:print('source check',i,j,flush=True);raise
        ledger.append(r)
        if data is None:continue
        roster.append(data)
        index.append(offset+data['index'])
        offset+=len(data['y'])
    take=lambda k:np.concatenate([r[k]for r in roster])
    o=np.random.default_rng([658,i,0]).permutation(offset)
    inv=np.argsort(o)
    coords=inv[np.vstack(index)]
    folds=np.random.default_rng([658,i,1]).integers(5,size=offset)
    run=take('run')[o];ticks=take('time')[o]
    checks=[]
    pred=anonymous(take('pz')[o])
    checks.append(compare('EEG',pred,coords,run,ticks))
    shared=[]
    rng=np.random.default_rng([658,i,2])
    for d in roster:
        stream=rng.integers(-2048,2048,size=d['length'],dtype=np.int16)
        shared.append(stream[d['time'][:,None]+np.arange(WIDTH)])
    ctrl=anonymous(np.concatenate(shared)[o])
    checks.append(compare('shared',ctrl,coords,run,ticks))
    other=anonymous(rng.integers(-2048,2048,size=(offset,WIDTH),dtype=np.int16))
    checks.append(compare('independent',other,coords,run,ticks))
    # The fold never determines an EEG margin. The EEG head never uses labels
    # of its test run. Retain training features for the paired experiment.
    y=take('y')[o]
    signal=take('x')[o]
    use=coords.ravel()
    assert len(np.unique(use))==len(use)
    groups=run[coords[:,0]]
    assert np.array_equal(run[coords],np.broadcast_to(groups[:,None],coords.shape))
    ids=np.unique(groups)
    assert len(ids)>=2
    bank={j:moments(signal[use[run[use]==j]],y[use[run[use]==j]])for j in ids}
    raw=np.full(offset,np.nan)
    for j in ids:
        fit=combine(*(bank[k]for k in ids if k!=j))
        raw[run==j]=margin(head(fit),signal[run==j])
    assert np.isfinite(raw[coords]).all()
    files={k:Y/k/f'p{i:02d}.npz'for k in ['hidden','training','assessment']}
    save(files['hidden'],observed=pred[0],shared=ctrl[0],independent=other[0],fold=folds,raw=raw)
    save(files['training'],x=signal[coords],run=groups)
    save(files['assessment'],y=y,index=coords)
    save(Y/'sources'/f'p{i:02d}.npz',records=np.array([list(r.values())for r in ledger]),keys=list(ledger[0]))
    return ledger,checks


def execute(lo,hi,workers):
    with cf.ProcessPoolExecutor(workers)as pool:
        for i,(rows,report)in zip(range(lo,hi+1),pool.map(participant,range(lo,hi+1))):
            save(Y/'chains'/f'p{i:02d}.npz',records=np.array([list(r.values())for r in report]),keys=list(report[0]))
            print(i,'sources',len(rows),'validated',flush=True)


def seal():
    src=[];matches=[];check=[]
    for k in ['hidden','training','assessment','sources','chains']:
        f=sorted((Y/k).glob('p*.npz'))
        assert len(f)==18
        check.append(dict(component=k,**digest(f)))
    for i in range(1,19):
        for k,rows in [('sources',src),('chains',matches)]:
            with np.load(Y/k/f'p{i:02d}.npz')as z:
                v=pd.DataFrame(z['records'],columns=z['keys'])
                v['series']='pilot'if i==1 else'held'
                rows.append(v)
    qs=pd.concat(src)
    assert len(qs)==180
    keys='signals events sources windows segments full short retained'.split()
    wr=qs.groupby(['series','kept'])[keys].sum().reset_index()
    wr['runs']=qs.groupby(['series','kept']).size().values
    wr['max_rounding']=qs.groupby(['series','kept']).max_rounding.max().values
    q=pd.concat(matches)
    for k in q:
        if k not in ['series','kind']:q[k]=q[k].astype(int)
    tab(658,'sources',wr)
    tab(658,'assembly',q.groupby(['series','kind']).sum().reset_index())
    tab(658,'seal',check)


def verify(kind):
    d=pd.read_csv(ROOT/'results/S658/seal.csv').set_index('component')
    assert digest(list((Y/kind).glob('p*.npz')))==d.loc[kind].to_dict()


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='execute':execute(*map(int,sys.argv[2:]))
    else:raise ValueError()

"""S473. Label-free pass. Emit joint predictions for the entire BI2015b release.
Target-release field access is restricted to sanitized IDs, ticks, ERP, lags and
alignment keys. No label read or dual/single selection occurs here.
"""
import numpy as np
from first_order import BASE,tab
from relative_times import OFFSETS,MIN_ROWS
from terminal_observers import density
from rotation_decomposition import save
from paired_choices import predict

INPUT=BASE/'s454views/bi2015b'
AUX=BASE/'s460views/bi2015b'
OUT=BASE/'s473out'
KEYS=('clean','pre','post','ticks','ordinal')

def blind():
    x=[];keys=[];files=sorted(INPUT.glob('??/??-?.npz'))
    if len(files)!=88:raise ValueError('expected all 88 files')
    for path in files:
        with np.load(path,allow_pickle=False)as f:
            v={k:f[k]for k in KEYS}
        with np.load(AUX/path.parent.name/path.name,allow_pickle=False)as r:
            np.testing.assert_array_equal(r['ix'],v['ordinal'])
            v['lag']=r['lag']
        i=v.pop('ordinal')
        for k in ('clean','ticks'):v[k]=v[k][i]
        keys.extend((path.stem,j)for j in i)
        x.append(v)
    data={k:np.concatenate([a[k]for a in x])for k in x[0]}
    assert len(set(keys))==len(keys)==len(data['post'])
    return data,dict(source=np.array([q for q,_ in keys]),ordinal=np.array([j for _,j in keys]))

def methods(clean,pre,post,ticks,lag):
    with np.load(BASE/'s454out/erp.npz',allow_pickle=False)as w:
        eeg=post@w['post']
        control=pre@w['pre']
    assert eeg.shape==control.shape==(len(clean),2,12)
    with np.load(BASE/'s454out/timing.npz',allow_pickle=False)as source:
        # Both T and Y are Cattan training arrays, frozen before BI2015b.
        T,Y=source['T'],source['Y']
        b,d=source['w']
    if b<=0:raise ValueError('source score direction')
    gaps=np.diff(ticks,axis=1)
    assert (gaps>0).all()
    t=np.column_stack([np.where(gaps<=len(OFFSETS)-1-MIN_ROWS,gaps,0),np.zeros(len(gaps),int)])
    H=d*density(T,Y,lag)
    e=b*eeg
    c=d*density(T,Y,t)
    return dict(uniform=np.zeros_like(eeg),baseline=eeg,pre=control,
         explicit=e+c[:,None,:],clock=e+H[:,2:3],disjoint=e+H[:,3:4],
         hidden=e+H[:,:2],shared=e+H[:,:2].mean(1,keepdims=True)),t

def exhaustive(s,route,subtract,votes):
    # Directly enumerate all 900 feasible (A row, A column, B row, B column)
    # assignments in joint space. Independently index each raw chronological score.
    a,b,c,d=np.indices((6,6,6,6)).reshape(4,-1)
    mask=(a!=c)&(b!=d)
    a,b,c,d=[q[mask]for q in (a,b,c,d)]
    assert len(a)==900
    for i in range(0,len(s),128):
        score=s[i:i+128];r=route[i:i+128];v=votes[i:i+128]
        e=np.stack([score[np.arange(len(r)),:,np.argmax(r==j,axis=1)]for j in range(12)],axis=2)
        left=e[:,0,a]+e[:,0,b+6]+e[:,1,c]+e[:,1,d+6]
        if subtract:left-=e[:,1,a]+e[:,1,b+6]+e[:,0,c]+e[:,0,d+6]
        best=left>=left.max(1,keepdims=True)-1.e-10
        q=best/best.sum(1,keepdims=True)
        np.testing.assert_allclose(q,v[:,0,a,c]*v[:,1,b,d],atol=1.e-12,rtol=0)

def run():
    x,link=blind()
    models,ideal=methods(**x)
    route=x['clean'];lag=x['lag']
    p=np.random.default_rng(473).random(route.shape).argsort(1)
    q=np.take_along_axis(route,p,axis=1)
    votes={};qc=[]
    for name,s in models.items():
        for key,opt in [('difference',True),('sum',False)]:
            k=key+'_'+name
            if name=='uniform' and not opt:continue
            y=predict(s,route,opt)
            v=predict(np.take_along_axis(s,p[:,None],axis=2),q,opt)
            z=predict(s[:,::-1],route,opt)
            np.testing.assert_array_equal(y,v)
            np.testing.assert_array_equal(y,z.swapaxes(2,3))
            exhaustive(s,route,opt,y)
            base=votes.get(key+'_baseline')
            if name=='uniform' or name=='baseline':base=y
            changed=(y!=base).any((1,2,3))
            if opt and name in ('shared','explicit','clock','disjoint'):
                assert not changed.any()
            votes[k]=y
            qc.append(dict(rule=key,model=name,repetitions=len(s),assignments=len(s)*900,
                       exhaustive_verified=len(s),input_reorder_verified=len(s),stream_swap_verified=len(s),
                       changes_from_baseline=changed.sum() if name!='uniform'else '',
                       ties=(y.max((2,3))<1).any(1).sum()))
    quality=dict(rosters=len(route),events=route.size,stream1_mismatch=(lag[:,0]!=ideal).sum(),
        stream2_mismatch=(lag[:,1]!=ideal).sum(),unequal_lag=(lag[:,0]!=lag[:,1]).sum(),
        unequal_group=np.any(lag[:,0]!=lag[:,1],axis=1).sum(),
        noise_mismatch=(lag[:,2]!=ideal).sum(),independent_nonzero=(lag[:,3]!=0).sum())
    save(OUT/'blind.npz',**link,route=route,**votes)
    save(OUT/'inputs.npz',**link,route=route,**models)
    tab(473,'blind',qc);tab(473,'lag_integrity',[quality])
    import hashlib
    tab(473,'blind_receipt',[dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
          for p in [OUT/'blind.npz',OUT/'inputs.npz']])
    print('rosters',len(route),'heads',len(votes),'exhaustive choices',sum(r['assignments']for r in qc))
if __name__=='__main__':run()

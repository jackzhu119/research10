"""S432. Frozen six-alternative readouts on a separate 9 x 8 physical display."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_masks import VIEWS,fetch
from real_composition import episodes,partitions
from learn_composition import fit,weights,FEATURES,load,KEY
from clock_substitution import draw,timing
from rotation_decomposition import save

HOME=BASE/'s432features'
OUT=BASE/'s432out'
AX={8:slice(0,8),9:slice(8,17)}


def estimate(name,d,U):
    wdir=OUT/(name+'.npz')
    if wdir.exists():return
    z=U.astype(float)
    z-=z.mean(1,keepdims=True)
    scale=np.sqrt(np.mean(z*z,axis=(0,1)))
    assert (scale>0).all()
    z/=scale
    params=dict(scale=scale)
    diag=[]
    for key,alpha in [('uniform',1/z.shape[1]),('half',.5)]:
        w=weights(d,alpha)
        for model,ix in FEATURES.items():
            v,steps,grad=fit(np.ascontiguousarray(z[:,:,ix]),d.y.to_numpy(),w)
            params[key+'_'+model]=v
            diag.append(dict(fit=name,train=key,method=model,raw_erp_rms=np.sqrt(np.mean(scale[:96]**2)),
                   raw_interaction_rms=np.sqrt(np.mean(scale[96:132]**2)),choices=len(d),units=len(d[KEY].drop_duplicates()),
                   source_count=d.source.nunique(),effective=w.sum()**2/(w@w),norm=np.linalg.norm(v),grad=grad,steps=steps))
        print(name,key,len(d),flush=True)
    pd.DataFrame(diag).to_csv(OUT/(name+'-fit.csv'),index=False)
    save(wdir,**params)


def foreign():
    OUT.mkdir(exist_ok=True,parents=True)
    d=[];z=[]
    for g in ('EP','SP','L'):
        a,x=load(g)
        s=(a.test==0)&a.supported
        d.append(a[s]);z.append(x[s])
    a=pd.concat(d,ignore_index=True)
    assert set(a.source)=={'EP','SP','L'}and not a.test.any()
    estimate('held',a,np.concatenate(z))


def create():
    from unordered_choices import encode,interactions
    assert len([d for d in VIEWS.glob('A-??/receipt.csv')if d.parent.name!='A-00'])==10
    assert (OUT/'held.npz').is_file()
    HOME.mkdir(exist_ok=True)
    inputs=[];clock=[];records=[];diag=[];rng=np.random.default_rng(432)
    group='A'
    for i,((tag,person,session,test,M,X,ok,cue,status,pilot),(ticks,rate,masks)) in enumerate(
        zip(episodes(group),timing(group),strict=True)):
        assert np.array_equal(M,masks)
        row=dict(tag=tag,source=group,person=person,session=session,test=test,pilot=pilot,command=i)
        m=dict(**row,known=int(status=='usable'),events=len(M),physical=0,
                total=0,remainder=0,unsupported=0,invalid=0,used=0)
        diag.append(m)
        if tag!='A_RC':continue
        p=partitions(M)
        if p is None or M.shape[1]!=72:continue
        axes,code=p
        axes=sorted(axes,key=len)
        assert [len(a)for a in axes]==[8,9]
        m.update(physical=1,total=len(M)//17,remainder=len(M)%17)
        if status!='usable'or not 0<=cue<72:continue
        for j in range(0,len(M)-16,17):
            sel=slice(j,j+17)
            if len(np.unique(code[sel]))<17:
                m['invalid']+=1;continue
            if not ok[sel].all():
                m['unsupported']+=1;continue
            perm=rng.permutation(17)
            x=X[sel][perm]
            z=rng.normal(size=x.shape)
            features=encode(x,z)
            meta=dict(**row,rep=j//17)
            if test:
                r=np.random.default_rng([432,i,j])
                a=draw(ticks[sel],rate,r,False,verify=j==0)[perm]
                b=draw(ticks[sel],rate,r,True,verify=j==0)[perm]
                noise=np.stack([interactions(a),interactions(b)])
            ordered=[]
            for axis in axes:
                k=str(len(axis))
                ix=np.flatnonzero(np.isin(code[sel][perm],axis))
                order=ix[np.argsort(code[sel][perm[ix]])]
                indices=perm[order]
                K=M[sel][indices]
                assert np.all(K.sum(0)==1)and np.array_equal(code[sel][indices],axis)
                # Only after encoding and grouping, recover the label and the
                # slot stratum for evaluation or local-training weights.
                meta['y'+k]=int(np.flatnonzero(K[:,cue])[0])
                meta['first'+k]=int(np.argmin(indices))
                meta['last'+k]=int(np.argmax(indices))
                ordered.extend(order.tolist())
            assert sorted(ordered)==list(range(17))
            inputs.append(features[ordered].astype(np.float32))
            if test:clock.append(noise[:,ordered].astype(np.float32))
            records.append(meta);m['used']+=1
    audit=pd.DataFrame(diag)
    audit.to_csv(HOME/'coverage.csv',index=False)
    print(audit.groupby(['tag','test'])[['physical','total','invalid','unsupported','used']].sum().to_string(),flush=True)
    assert len(inputs)>0 and len(clock)>0
    d=pd.DataFrame(records)
    d.to_csv(HOME/'rep.csv',index=False)
    save(HOME/'signals.npz',X=np.stack(inputs),noise=np.stack(clock))
    print('A_RC',len(inputs),len(clock),flush=True)


def records(k):
    d=pd.read_csv(HOME/'rep.csv',dtype={'person':str})
    for key in ['y','first','last']:d[key]=d[key+str(k)]
    d['axis']=k
    d['F']=d.y==d['first']
    d['supported']=d.groupby(KEY).F.transform('nunique')==2
    d['count']=d.groupby(KEY+['F']).y.transform('size')
    return d


def score():
    with np.load(HOME/'signals.npz')as a:U=a['X'];noise=a['noise']
    summary=[];scores={}
    for k,sel in AX.items():
        d=records(k);tr=(d.test==0)&d.supported;te=d.test==1
        assert te.sum()==len(noise)
        local='source%d'%k
        if tr.any():estimate(local,d[tr].reset_index(drop=True),U[tr,sel])
        epochs=U[te,sel].astype(float)
        epochs-=epochs.mean(axis=1,keepdims=True)
        other=noise[:,:,sel,:].astype(float)
        other-=other.mean(2,keepdims=True)
        for mode,name in [('held','held'),('local',local)]:
            file=OUT/(name+'.npz')
            if not file.exists():continue
            with np.load(file)as a:params=dict(a)
            scale=params['scale']
            R=epochs/scale
            summary.append(dict(k=k,fit=mode,n=len(R),erp_rms=np.sqrt(np.mean(epochs[:,:,:96]**2)),
                  scaled_erp_rms=np.sqrt(np.mean(R[:,:,:96]**2)),scaled_interaction_rms=np.sqrt(np.mean(R[:,:,96:132]**2))))
            for train in ('uniform','half'):
                prefix='%s_%d_%s_'%(mode,k,train)
                for model,ix in FEATURES.items():
                    scores[prefix+model]=R[:,:,ix]@params[train+'_'+model]
                h=params[train+'_joint'][96:]
                original=R[:,:,96:132]
                white=other[:,0]/scale[96:132]
                disjoint=other[:,1]/scale[96:132]
                for tag,probes in [('real',original),('clock',white),('disjoint',disjoint),
                         ('back',np.roll(original,18,axis=-1)),('reverse_clock',np.roll(white,18,axis=-1))]:
                    scores[prefix+'only_'+tag]=probes@h
    save(OUT/'scores.npz',**scores)
    diag=pd.concat([pd.read_csv(p)for p in OUT.glob('*-fit.csv')],ignore_index=True)
    tab(432,'fit',diag.to_dict('records'))
    tab(432,'units',summary)
    print(pd.DataFrame(summary).round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        {'foreign':foreign,'create':create,'score':score}[arg]()

"""S423 / S425 / S426. Blind repetition boundaries and physically separate marker views.

Zenodo DOI 10.5281/zenodo.2649069, 10.5281/zenodo.3266223,
10.5281/zenodo.3266930. Metadata and CC-BY attribution in audit/schedule_source.
Only the evaluator consumes annotations. A group is a repetition of 12
flashes, not necessarily a single attempted command.
"""
import io,sys,re,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE
from epoch_reassembly import overlaps,unique_path
from rotation_decomposition import save

SOURCE=BASE/'s423source'
HOME=BASE/'s423views'
OUT=BASE/'s423out'
CFG={'bi2012':(128,17,8),'bi2014':(512,16,7),'bi2015':(512,32,14),'vr':(512,16,7),'bi2013':(512,16,7)}
LINK_NAMES=['path','rows','adjacent','physical','false_edge','reverse_path','reverse_links',
            'reverse_wrong_direction','independent_path','independent_links','first_identified',
            'last_identified','first_solo','last_solo','consistent']
EYE=np.eye(12,dtype=bool)


def safe14(events):
    """Erase flag encoded by +40. All 24 event codes map 2-to-1."""
    a=np.asarray(events)
    assert np.all(np.isin(a//20,[1,2,3,4])&(a%20<6)&(a>=20))
    return (((a//20-1)%2)*6+a%20).astype(int)


def schedule(g,events,fs):
    # The stop code in 2014 is used only to delimit repetitions.
    events=np.asarray(events)
    if g=='bi2014':
        use=np.isin(events//20,[1,2,3,4])&(events%20<6)
        t=np.flatnonzero(use)
        ids=safe14(events[t])
        b=np.searchsorted(t,np.flatnonzero(events==102))
        b=np.unique(np.r_[0,b,len(t)])
        side=int(np.sum((events>0)&(events<100)&~use))
    else:
        t=np.flatnonzero(events==1)
        ids=np.full(len(t),-1,int)
        b=np.r_[0,np.flatnonzero(np.diff(t)>=2*fs)+1,len(t)]
        side=int(np.sum((events!=0)&(events!=1)))
    offsets=np.diff(b)
    group=[np.arange(i,i+12) for lo,hi in zip(b,b[1:])for i in range(lo,hi-11,12)]
    jr=np.array(group,dtype=int).reshape(-1,12)
    remainder=int((offsets%12).sum())
    assert jr.size+remainder==len(t)
    return t,jr,ids,dict(onsets=len(t),segments=len(offsets),bad_segments=int(np.sum(offsets%12!=0)),
                 remainder=remainder,other_codes=side,complete=len(jr),longest=int(offsets.max(initial=0)))


def path_audit(x,t,rng):
    n,h=x.shape
    assert n==12
    order=rng.permutation(n)
    back=order.argsort()
    J=np.arange(n-1)
    def test(v):
        d=overlaps(v.astype(np.float32)[order])
        path,s=unique_path(d)
        # Map back into order only after the solver has returned.
        p=None if path is None else order[path]
        return d[back][:,back],p
    a,p=test(x)
    b,q=test(x[:,::-1])
    u,r=test(rng.normal(size=(n,h)))
    gap=np.diff(t)
    physical=gap<=h//2
    direct=a[J,J+1]==gap
    actual=t[None,:]-t[:,None]
    false=(a>0)&(a!=actual)
    degree=np.column_stack([(a>0).sum(0),(a>0).sum(1),a.sum(0)/h,a.sum(1)/h])
    root=degree[:,0]==0
    tip=degree[:,1]==0
    good=int(p is not None and np.array_equal(p,np.arange(n)))
    score=[good,1,direct.sum(),physical.sum(),false.sum(),
           int(q is not None and np.array_equal(q,np.arange(n)[::-1])),
           (b[J+1,J]==gap).sum(),(b[J,J+1]>0).sum(),int(r is not None),(u>0).sum(),
           int(root[0]and root.sum()==1),int(tip[-1]and tip.sum()==1),
           root[0]/max(1,root.sum()),tip[-1]/max(1,tip.sum()),
           int(good and not false.any()and np.all(direct))]
    return degree,np.array(score)


def names(g,pack):
    for n in sorted(pack.namelist()):
        if not n.lower().endswith('.mat') or '__MAC' in n or Path(n).name.startswith('.'):continue
        sub=n.lower()
        if g=='bi2012':
            phase=Path(sub).stem
            if phase not in ('training','online'):continue
        elif g=='bi2014':phase='recorded'
        else:
            a=re.search(r'session[_ -]?0?([1-3])',sub)
            if not a:continue
            phase='session'+a[1]
        yield n,phase


def windows(X,t,fs,cz):
    # 50 ms temporal bins, -600:0 for pre and 0:600 for post. Each waveform
    # receives its own mean baseline and sensor reference. ERP scale is event-local.
    q=np.rint(np.arange(-12,13)*fs/20).astype(int)
    c=np.stack([X[t[:,None]+np.arange(a,b)].mean(1)for a,b in zip(q,q[1:])],axis=1)
    def norm(B):
        z=B-B.mean(2,keepdims=True)
        d=np.sqrt(np.mean(z*z,axis=(1,2),keepdims=True))
        return np.divide(z,d,out=np.zeros_like(z),where=d>0).reshape(len(t),-1).astype('float32')
    pre=norm(c[:,4:12]-c[:,:4].mean(1,keepdims=True))
    post=norm(c[:,12:]-c[:,8:12].mean(1,keepdims=True))
    e=X[t[:,None]+np.arange(q[8],q[-1]),cz-1]
    return pre,post,e-e[:,:-q[8]].mean(1,keepdims=True)


def parse(g,m,seed):
    fs,channels,cz=CFG[g]
    if m.shape[0]<m.shape[1]:m=m.T
    assert m.shape[1]==channels+3,m.shape
    e=m[:,-2]
    assert np.all(e==e.astype(int))
    e=e.astype(int)
    t,jr,ids,info=schedule(g,e,fs)
    ticks=t[jr]
    clean=ids[jr]
    canonical=(np.all(np.sort(clean[:,:6],axis=1)==np.arange(6),axis=1)&
               np.all(np.sort(clean[:,6:],axis=1)==np.arange(6,12),axis=1))
    n=len(ticks)
    usable=(ticks[:,0]>=round(.6*fs))&(ticks[:,-1]+round(.6*fs)<=len(m))
    chosen=np.flatnonzero(usable)
    pre=[];post=[];graph=[];audit=[]
    rng=np.random.default_rng(seed)
    for i in chosen:
        p,q,x=windows(m[:,1:channels+1],ticks[i],fs,cz)
        links,diagnostics=path_audit(x,ticks[i],rng)
        pre.append(p);post.append(q);graph.append(links);audit.append(diagnostics)
    # All blind views above precede any look at Target.
    y=m[:,-1]
    offgrid=int(np.sum(y>0)-np.sum(y[t]>0))
    if g=='bi2014':
        label=y[t]==2
        codecheck=int(np.sum((e[t]>=60)!=label))
        missing=int(np.sum(~np.isin(y[t],[1,2])))
    else:
        label=y[t]==1
        codecheck=0;missing=int(np.sum(~np.isin(y[t],[0,1])))
    Y=label[jr]
    two=Y.sum(1)==2
    pair=(Y[:,:6].sum(1)==1)&(Y[:,6:].sum(1)==1)
    info.update(samples=len(m),fs=fs,targets=int(label.sum()),offgrid=offgrid,
                check_mismatch=codecheck,unknown_label=missing,valid_eeg=len(chosen),
                two=int(two.sum()),one_each=int(pair.sum()),canonical=int(canonical.sum()),
                possible=int((two&usable).sum()),family_valid=int((pair&usable&canonical).sum()),
                n0=int(np.sum(Y.sum(1)==0)),n1=int(np.sum(Y.sum(1)==1)),n3plus=int(np.sum(Y.sum(1)>2)))
    if not len(chosen):return {},info
    d=dict(pre=np.stack(pre),post=np.stack(post),links=np.stack(graph).astype('float32'),
           link_check=np.stack(audit),gaps=np.diff(ticks[chosen]).astype('float64')/fs,
           clean=clean[chosen],labels=Y[chosen],canonical=canonical[chosen],ordinal=chosen)
    assert all(np.all(np.isfinite(v))for v in d.values())
    return d,info


def extract(g,j):
    dest=HOME/g/('%02d'%j)
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'recordings.csv'
    if path.is_file():return
    receipts=[]
    files=sorted((SOURCE/g/('%02d'%j)).glob('*.zip'))
    assert files
    for file in files:
        who=int(re.search(r'subject_0?(\d+)',file.name)[1])
        with zipfile.ZipFile(file)as pack:
            tasks=list(names(g,pack))
            assert tasks,pack.namelist()[:10]
            for i,(n,phase)in enumerate(tasks):
                m=loadmat(io.BytesIO(pack.read(n)))
                entries=[v for k,v in m.items()if not k.startswith('_')and type(v)==np.ndarray and v.ndim==2 and max(v.shape)>5000]
                assert len(entries)==1,(n,list(m))
                src=entries[0]
                code='%02d-%02d'%(who,i)
                d,info=parse(g,src,[423,who,i,int(g[-2:])])
                save(dest/(code+'.npz'),**d)
                receipts.append(dict(person=who,phase=phase,file=n,key=code,**info))
                del src,m,entries,d
    df=pd.DataFrame(receipts)
    df.to_csv(path.with_suffix('.part'),index=False)
    path.with_suffix('.part').replace(path)
    print(g,j,df.person.nunique(),df[['onsets','remainder','complete','two','one_each','canonical','possible',
                  'family_valid','offgrid','check_mismatch','other_codes']].sum().to_dict(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='pilot':
        for g in CFG:
            file=next((SOURCE/g/'01').glob('subject_01*.zip'))
            with zipfile.ZipFile(file)as p:
                for i,(n,phase)in enumerate(names(g,p)):
                    src=next(v for k,v in loadmat(io.BytesIO(p.read(n))).items()if not k.startswith('_')and v.ndim==2 and max(v.shape)>5000)
                    d,q=parse(g,src,[423,1,i,int(g[-2:])])
                    print(g,phase,q,flush=True)
    else:
        for j in sys.argv[2:]:extract(sys.argv[1],int(j))

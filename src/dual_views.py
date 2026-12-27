"""S447-8, S454. Simultaneous streams. Coarsen response codes before segmentation."""
import io,sys,re,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from additional_marker_sources import HOME as RAW,record,filenames,SIZE
from first_order import BASE
from marker_views import windows,SOURCE
from rotation_decomposition import save
from terminal_views import FS,blind_stop

HOME=BASE/'s454views'
TAGS=np.array([20,40,60,80,160,180])[:,None]+np.arange(6)

def masks(v):
    """Blind identity. IDs are local to a repetition. Never carry an ID to the next."""
    a=np.asarray(v)
    k=np.where(np.isin(a,TAGS),a,-1)
    b=k-(k>=160)*100
    return np.where(k<0,-1,((b//20-1)%2)*6+b%20).astype(int)

def starts(v):
    # Collapse aliases before pulse detection. Check after segmentation that
    # each run has a single observed status. If not, that pulse is unscorable.
    q=masks(v)
    j=np.r_[0,1+np.flatnonzero(np.diff(q)),len(q)]
    p=j[:-1][q[j[:-1]]>=0]
    z=np.diff(j)[q[j[:-1]]>=0]
    e=np.flatnonzero((v==102)&np.r_[True,v[:-1]!=102])
    return p,z,e,q[p]

def grouping(t,e):
    ix=np.searchsorted(t,e)
    edge=np.r_[0,ix,len(t)]
    lengths=np.diff(edge)
    L=[np.arange(a,b)for a,b in zip(edge,edge[1:])if b-a==12]
    group=np.array(L,dtype=int).reshape(-1,12)
    return group,lengths

def parse(g,a):
    if a.shape[0]<a.shape[1]:a=a.T
    assert a.shape[1]==(66 if g=='bi2015b'else 67)
    v=a[:,65]
    assert np.isfinite(v).all() and np.array_equal(v,v.astype(int))
    v=v.astype(int)
    t,width,end,clean=starts(v)
    jr,counts=grouping(t,end)
    d=blind_stop(t,jr,end)
    ticks=d['ticks'];q=clean[jr]
    one=np.all(np.sort(q[:,:6])==np.arange(6),axis=1)&np.all(np.sort(q[:,6:])==np.arange(6,12),axis=1)
    X=a[:,1:65].reshape(len(a),2,32)
    lo=round(.6*FS)
    ok=(ticks[:,0]>=lo)&(ticks[:,-1]+lo<=len(a))
    na=~np.isfinite(X).all(axis=(1,2))
    bad=np.r_[0,na.cumsum()]
    finite=bad[(ticks+lo).clip(0,len(a))]-bad[(ticks-lo).clip(0,len(a))]
    ok&=np.all(finite==0,axis=1)
    pre=[];post=[]
    for u in ticks[ok]:
        r,q1,_=windows(X[:,0,:],u,FS,14)
        s,q2,_=windows(X[:,1,:],u,FS,14)
        pre.append(np.stack([r,s]))
        post.append(np.stack([q1,q2]))
    pre=np.asarray(pre,dtype='float32').reshape(-1,2,12,8*32)
    post=np.asarray(post,dtype='float32').reshape(-1,2,12,12*32)
    assert np.isfinite(pre).all()and np.isfinite(post).all()
    # The evaluator sees status for the first time below. Reject mixed aliases.
    split=np.array([np.any(v[i:i+n]!=v[i])for i,n in zip(t,width)],bool)
    changed=split[jr].any(1)
    role=np.select([v[t]>=160,v[t]>=60],[2,1],0)
    Y=role[jr]
    A=Y==1;B=Y==2
    first=(A[:,:6].sum(1)==1)&(A[:,6:].sum(1)==1)
    both=(B[:,:6].sum(1)==1)&(B[:,6:].sum(1)==1)
    single=first&(B.sum(1)==0)
    double=first&both
    agree=np.ones(len(A),bool)
    if g=='bi2014b':
        check=a[t,66]
        agree=((check[jr]==2)==A).all(1)&(np.isin(check[jr],[1,2])).all(1)
    valid=one&~changed&agree
    W=width[jr]
    meta=dict(samples=len(a),nonfinite=na.sum(),nonmonotone=(np.diff(a[:,0])<=0).sum(),
        onsets=len(t),stops=len(end),groups=len(jr),incomplete=len(t)-jr.size,
        mixed=split.sum(),alias_disagree=(~agree).sum(),canonical=one.sum(),
        empty_stops=(counts[:-1]==0).sum(),terminal=d['has_stop'].sum(),no_eeg=(~ok).sum(),
        single=single.sum(),dual=double.sum(),other=(~(single|double)).sum(),
        usable_single=(ok&valid&single).sum(),usable_dual=(ok&valid&double).sum(),
        width_min=int(width.min()),width_max=int(width.max()),codes_unknown=int(
            np.sum((v>0)&(~np.isin(v,TAGS))&~np.isin(v,np.arange(100,113)))),
        equal_channels=int(np.all(X[:,0]==X[:,1],axis=0).sum()),
        flat_channels=int((np.ptp(X,axis=0)==0).sum()),
        duplicates=int((post[:,0]==post[:,1]).all(axis=(1,2)).sum()))
    return dict(**d,width=W,canonical=one,clean=q,role=Y,valid=valid,ordinal=np.flatnonzero(ok),
                pre=pre,post=post,kind=single.astype('i1')+2*double),meta

def order(g):
    path=RAW/g/'meta/Header.csv'
    a=path.read_text().strip().split(',')
    b=(SOURCE/'bi2015/metadata/Header.csv').read_text().strip().split(',')
    for j in (0,1):
        first=[k.upper().split('_')[0] for k in a[1+j*32:33+j*32]]
        assert first==[k.upper()for k in b[1:33]]
    return True

def generate(g,j):
    assert g in ('bi2014b','bi2015b')
    order(g)
    b='%02d'%j
    dest=HOME/g/b
    dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/'recordings.csv'
    if receipt.is_file():return
    files=filenames(g)[(j-1)*SIZE[g]:j*SIZE[g]]
    log=[];meta=record(g)
    for file in files:
        p=RAW/g/b/file
        pair=int(re.search(r'group_(\d+)',file)[1])
        with p.open('rb')as f:assert 'md5:'+hashlib.file_digest(f,'md5').hexdigest()==meta[file]['checksum']
        with zipfile.ZipFile(p)as z:
            entries=[n for n in sorted(z.namelist())if n.endswith('.mat')and '__MAC'not in n]
            assert entries
            for n in entries:
                leaf=Path(n).stem
                if g=='bi2014b':
                    k=re.fullmatch(r'group_(\d+)(?:_sujet_(\d+))?',leaf)
                    if not k:raise ValueError(leaf)
                    assert int(k[1])==pair
                    session=int(k[2])if k[2]else 0
                    # Some releases number all subjects globally. Only documented
                    # pair labels or consecutive subject numbers are recognizable.
                    if session in (2*pair-1,2*pair)and session>2:session=1+(session-1)%2
                    assert session in (0,1,2),leaf
                else:
                    k=re.fullmatch(r'group_(\d+)_s([1-4])',leaf)
                    if not k:raise ValueError(leaf)
                    assert int(k[1])==pair
                    session=int(k[2])
                m=loadmat(io.BytesIO(z.read(n)))
                a,=[a for k,a in m.items()if not k.startswith('_')and a.ndim==2 and max(a.shape)>10000]
                name='%02d-%d'%(pair,session)
                data,info=parse(g,a)
                save(dest/(name+'.npz'),**data)
                from dual_clock import extract
                extract(g,b,name,a,data['ticks'],data['ordinal'])
                if a.shape[0]<a.shape[1]:a=a.T
                def sig(h):return hashlib.sha256(np.ascontiguousarray(h)).hexdigest()
                log.append(dict(pair=pair,session=session,source=name,file=n,
                    eeg1=sig(a[:,1:33]),eeg2=sig(a[:,33:65]),**info))
                del a,m,data
    table=pd.DataFrame(log)
    assert not table.source.duplicated().any()
    table.to_csv(receipt.with_suffix('.part'),index=False)
    receipt.with_suffix('.part').replace(receipt)
    print(g,j,len(table),table[['groups','incomplete','mixed','alias_disagree','canonical','no_eeg',
                      'usable_single','usable_dual','codes_unknown','duplicates']].sum().to_dict(),flush=True)
if __name__=='__main__':generate(sys.argv[1],int(sys.argv[2]))

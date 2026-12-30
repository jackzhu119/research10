"""S670. Use the public evaluation package as a splitter, not its EEG loader."""
import sys,hashlib,inspect
from importlib.metadata import version
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,GroupKFold
from stratified_advance import PRE,BASE,ROOT,IDS,tab,digest,save,verify,arrays
from fold_exposure import probe,combine
from blind_check import sample_clock
from temporal_folds import contact,cut
from impact_value import stats

SPLIT=BASE/'s670split'
ARMS=('event','group')


def verify_pre():
    for k in ['hidden','training','assessment','sources']:verify(k)
    row=pd.read_csv(ROOT/'results/S670/advance.csv').iloc[0]
    assert digest(list(PRE.glob('*.npz')))=={k:row[k]for k in ('files','size','sha256')}


def features(i):
    v=arrays(i,'training')
    h=arrays(i,'hidden')
    z=arrays(i,'assessment')
    ix=z['index']
    y=z['y'][ix].astype(int)
    assert (y.reshape(-1,13).sum(1)==2).all()
    raw=h['raw'][ix].ravel()
    groups=np.full(len(z['y']),-1,int)
    groups[ix.ravel()]=np.arange(ix.size)
    groups=groups[h['observed']]
    assert groups.min()>=0 and np.all(groups==groups[:,:1]+np.arange(195))and np.all(groups[:,0]%195==0)
    return z,v,h,y.ravel(),raw,groups


def package():
    import moabb,pyriemann,sklearn
    from moabb.evaluations.splitters import WithinSessionSplitter
    from moabb.evaluations import WithinSessionEvaluation
    from moabb.paradigms import P300
    assert (moabb.__version__,pyriemann.__version__)==('1.7.2','0.12')
    assert P300().scoring=='roc_auc'
    e=inspect.getsource(WithinSessionEvaluation._create_splitter)
    assert '_resolve_cv(StratifiedKFold)'in e and 'self.n_splits or 5'in e
    mod=inspect.getmodule(WithinSessionSplitter)
    rows=[]
    for m in [moabb,pyriemann,sklearn]:
        rows.append(dict(package=m.__name__,version=m.__version__,file=''))
    for name,x in [('splitter',mod),('evaluator',inspect.getmodule(WithinSessionEvaluation)),('metric',inspect.getmodule(P300))]:
        with open(x.__file__,'rb')as f:
            rows.append(dict(package=name,version=moabb.__version__,file=hashlib.file_digest(f,'sha256').hexdigest()))
    tab(670,'software',rows)


def fold_map(i):
    from moabb.evaluations.splitters import WithinSessionSplitter
    z,v,h,y,raw,g=features(i)
    ix=z['index']
    t,r=sample_clock(i,ix,v['run'],z['y'])
    ids=np.arange(len(y))
    meta=pd.DataFrame(dict(subject=i,session='0',run=r,command=ids//195))
    f0=WithinSessionSplitter(random_state=670)
    f1=WithinSessionSplitter(random_state=670,cv_class=GroupKFold,groups='command')
    out={};check=[]
    for k,cv in zip(ARMS,[f0,f1]):
        a=list(cv.split(y,meta))
        if k=='event':
            ref=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=670).split(ids,y))
        else:
            ref=list(GroupKFold(n_splits=5,shuffle=True,random_state=670).split(ids,y,groups=ids//195))
        assert len(a)==len(ref)==5 and cv.get_n_splits(meta)==5
        f=np.full(len(y),-1,int)
        for j,((tr,te),(p,q))in enumerate(zip(a,ref)):
            np.testing.assert_array_equal(te,q)
            np.testing.assert_array_equal(tr,p)
            np.testing.assert_array_equal(np.sort(np.r_[tr,te]),ids)
            assert (f[te]==-1).all()
            f[te]=j
            if k=='event':
                np.testing.assert_array_equal(np.bincount(y[te])*5,np.bincount(y))
        assert f.min()==0
        n,total=contact(r,t,f,800)
        command,_=cut(f,195);cycle,_=cut(f,13)
        if k=='group':assert not command and not cycle and not total
        check.append(dict(mode=k,people=1,sessions=1,commands=len(ix),events=ix.size,cycles=ix.size//13,
           cut_commands=command,cut_cycles=cycle,touch=(n>0).sum(),edges=total,
           tested_pairs=sum(int(y[te].sum())*int(len(te)-y[te].sum())for _,te in a),
           sklearn_mismatch=0))
        out[k]=f.astype('i1')
    save(SPLIT/f'p{i:02d}.npz',**out)
    return check


def splits(i):
    with np.load(SPLIT/f'p{i:02d}.npz')as a:return dict(a)


def verify_splits():
    verify_pre()
    assert digest(list(SPLIT.glob('*.npz')))==pd.read_csv(ROOT/'results/S670/seal.csv').iloc[0].to_dict()


def auc(y,f,score):
    # ROC AUC only sees order. Keep +/- infinity as strict extremes with finite ranks.
    from scipy.stats import rankdata
    a=[]
    for j in range(5):
        m=f==j
        v=rankdata(score[m])
        p=y[m]
        u=roc_auc_score(p,v)
        n=int(p.sum())
        alt=(v[p==1].sum()-n*(n+1)/2)/(n*(len(p)-n))
        np.testing.assert_allclose(u,alt,atol=1.e-12,rtol=0)
        a.append(u)
    return float(np.mean(a))


def read(i):
    z,v,h,y,raw,g=features(i)
    rep=np.arange(len(y)).reshape(-1,195)
    with np.load(PRE/f'p{i:02d}.npz')as q:
        design={k:q[k].item()for k in q}
    out=[]
    for k,f in splits(i).items():
        for access,ids in [('inferred',g),('known',rep)]:
            q,force,bad=probe(y,ids,f,check=True)
            assert not bad and not ((force!=0)&((force>0)!=y)).any()
            if k=='group':assert not force.any() and np.all(q==2/13)
            fixed=auc(y,f,raw)
            joint=auc(y,f,combine(raw,force))
            out.append(dict(mode=k,access=access,person=i,queries=len(y),forced=np.count_nonzero(force),wrong=0,
                observed=auc(y,f,q),fixed=fixed,joint=joint,gain=joint-fixed,fraction=np.mean(force!=0),
                expected=design['session_auc']if k=='event'else .5,expected_gain=design['fixed_increment']if k=='event'else 0.,
                expected_fraction=design['fraction_forced']if k=='event'else 0.))
    return out


def main(mode):
    if mode=='fold':
        verify_pre()
        package()
        t=pd.DataFrame([a for i in IDS for a in fold_map(i)])
        tab(670,'contact',t.groupby('mode').sum().reset_index())
        tab(670,'seal',[digest(list(SPLIT.glob('*.npz')))])
    elif mode=='score':
        verify_splits()
        s=pd.DataFrame([a for i in IDS for a in read(i)])
        out=[];d=[]
        for (k,a),r in s.groupby(['mode','access']):
            out.append(dict(mode=k,access=a,n=len(r),queries=r.queries.sum(),forced=r.forced.sum(),wrong=r.wrong.sum(),
                **{m:r[m].mean()for m in ['fraction','observed','fixed','joint','gain']}))
            for value,target in [('observed','expected'),('gain','expected_gain'),('fraction','expected_fraction')]:
                z=stats(r[value]-r[target],670)
                d.append(dict(mode=k,access=a,statistic=value,mean=r[value].mean(),forecast=r[target].mean(),error=z['mean'],
                       lo=z['lo'],hi=z['hi'],participant_mae=abs(r[value]-r[target]).mean()))
        tab(670,'summary',out);tab(670,'error',d)
    else:raise ValueError()


if __name__=='__main__':main(sys.argv[1])

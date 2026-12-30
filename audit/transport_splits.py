"""S672. MOABB package splits without implicit run boundaries or calibration rows."""
from importlib.metadata import version
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold,StratifiedKFold
from transport_inputs import (ALL,REC,BASE,ROOT,CONFIG,PRE,inputs,tab,verify_input,save,confirm,file,files,digest)
from temporal_folds import cut

SPLIT=BASE/'s672fold'
ARMS=['event','group']


def plan(g,i):
    from moabb.evaluations.splitters import WithinSessionSplitter
    _,roles,_,run=inputs(g,i)
    y=roles.ravel()
    ids=np.arange(len(y))
    n,k,R,U=CONFIG[g]
    command=ids//(n*R)
    # Run is retained in the metadata, even in the multi-run acquisition.
    meta=pd.DataFrame(dict(subject=i,session='0',run=run.astype(str),command=command))
    choices=[WithinSessionSplitter(random_state=670),
       WithinSessionSplitter(random_state=670,cv_class=GroupKFold,groups='command')]
    out={};audit=[]
    for name,cv in zip(ARMS,choices):
        folds=list(cv.split(y,meta))
        if name=='event':
            check=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=670).split(ids,y))
        else:
            check=list(GroupKFold(n_splits=5,shuffle=True,random_state=670).split(ids,y,groups=command))
        assert len(folds)==len(check)==cv.get_n_splits(meta)==5
        f=np.full(len(y),-1,int)
        for j,((a,b),(c,d))in enumerate(zip(folds,check)):
            np.testing.assert_array_equal(a,c)
            np.testing.assert_array_equal(b,d)
            np.testing.assert_array_equal(np.sort(np.r_[a,b]),ids)
            assert np.all(f[b]==-1)
            f[b]=j
            if name=='event':np.testing.assert_array_equal(np.bincount(y[b])*5,np.bincount(y))
            else:assert not np.intersect1d(command[b],command[a]).size
        assert np.all(f>=0)
        nc,_=cut(f,n*R)
        nr,_=cut(f,n)
        if name=='group':assert nc==nr==0
        tested=sum(int(y[b].sum())*int(len(b)-y[b].sum())for a,b in folds)
        audit.append(dict(panel=g,mode=name,people=1,commands=len(roles),cycles=len(roles)*R,events=len(y),
                          cut_commands=nc,cut_cycles=nr,tested_pairs=tested,sklearn_mismatch=0))
        out[name]=f.astype('i1')
    save(file(SPLIT,g,i),**out)
    return audit


def splits(g,i):
    with np.load(file(SPLIT,g,i))as a:return dict(a)


def verify():
    for g in REC:verify_input(g)
    confirm(PRE,'advance')
    confirm(SPLIT,'partitions')


def main():
    info=pd.read_csv(ROOT/'results/S670/software.csv')
    for p in ['moabb','pyriemann','sklearn']:
        assert version(p if p!='sklearn'else'scikit-learn')==info.loc[info.package==p,'version'].iloc[0]
    for g in REC:verify_input(g)
    confirm(PRE,'advance')
    a=pd.DataFrame([v for g,i in ALL for v in plan(g,i)])
    r=a.groupby(['panel','mode']).sum().reset_index()
    for g in REC:
        count=r[(r.panel==g)&(r['mode']=='event')].tested_pairs.item()
        assert count==pd.read_csv(ROOT/'results/S672/advance.csv').set_index('panel').loc[g,'comparisons']
    tab(672,'assignment',r)
    tab(672,'partitions',[dict(panel=g,**digest(files(SPLIT,g)))for g in REC])
    verify()


if __name__=='__main__':main()

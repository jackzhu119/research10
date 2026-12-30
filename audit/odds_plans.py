"""S681. Freeze package-based random event and grouped splits before scoring."""
from importlib.metadata import version
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold,StratifiedKFold
from odds_advance import BNCI,ROOT,BASE,checked,board_check,design,key,save,tab,digest
from prior_readout import fold_sizes
from temporal_folds import cut

OUT=BASE/'s681fold'


def confirm():
    checked()
    assert digest(list(OUT.glob('*.npz')))==pd.read_csv(ROOT/'results/S681/seal.csv').iloc[0].to_dict()


def plan(g,i,d):
    from moabb.evaluations.splitters import WithinSessionSplitter
    y=d['y']
    ids=np.arange(len(y))
    command=ids//(12*d['R'])
    meta=pd.DataFrame(dict(subject=i,session='0',run=str(d['run']),command=command))
    arms={'event':WithinSessionSplitter(random_state=670),
          'group':WithinSessionSplitter(random_state=670,cv_class=GroupKFold,groups='command')}
    out={};a=[]
    for name,cv in arms.items():
        splits=list(cv.split(y,meta))
        if name=='event':
            ref=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=670).split(ids,y))
            assert sorted([(int(sum(y[b])),int(len(b)-sum(y[b])))for _,b in ref])==sorted(fold_sizes(len(y)//12,12,2))
        else:ref=list(GroupKFold(n_splits=5,shuffle=True,random_state=670).split(ids,y,groups=command))
        assert len(splits)==len(ref)==cv.get_n_splits(meta)==5
        f=np.full(len(y),-1,dtype='i1')
        for j,((tr,te),(c,e))in enumerate(zip(splits,ref)):
            np.testing.assert_array_equal(c,tr)
            np.testing.assert_array_equal(e,te)
            np.testing.assert_array_equal(np.sort(np.r_[tr,te]),ids)
            assert np.all(f[te]==-1)and 0<sum(y[te])<len(te)
            f[te]=j
            if name=='group':assert not len(np.intersect1d(command[tr],command[te]))
        assert f.min()==0
        nc,_=cut(f,12*d['R'])
        nr,_=cut(f,12)
        if name=='group':assert nc==nr==0
        a.append(dict(panel=g,mode=name,people=1,commands=d['command'],events=len(y),
                 cycles=len(y)//12,cut_commands=nc,cut_cycles=nr,
                 tested_pairs=sum(int(sum(y[b]))*int(len(b)-sum(y[b]))for _,b in ref),
                 sklearn_mismatch=0))
        out[name]=f
    save(key(OUT,g,i),**out)
    return out,a


def main():
    checked();h=board_check()
    q=pd.read_csv(ROOT/'results/S670/software.csv').set_index('package')
    for p in ['moabb','pyriemann','sklearn']:
        assert version(p if p!='sklearn'else'scikit-learn')==q.loc[p,'version']
    a=[];r={}
    for g,i in BNCI:
        r[g,i],v=plan(g,i,design(g,i,h))
        a.extend(v)
    for i in range(1,11):
        for m in ['event','group']:np.testing.assert_array_equal(r['matrix',i][m],r['geo',i][m])
    t=pd.DataFrame(a).groupby(['panel','mode']).sum().reset_index()
    tab(681,'assignment',t)
    tab(681,'seal',[digest(list(OUT.glob('*.npz')))])
    confirm()
    print(t.to_string(index=False))


if __name__=='__main__':main()

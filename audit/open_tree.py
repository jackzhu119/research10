"""S747. Fixed window test of S744 on each separate 1000 Hz OpenBMI recording."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import mne,sys
from single_groups import mv,BASE,ROOT,tab,split,save,digest
from tree_units import fixed_units
from waveform_groups import plan,cut
from scipy.stats import binomtest
from shuffled_score import sweep,contact,table as contingency

OUT=BASE/'s747blind'
READ=BASE/'s747checked'
JOBS=[(i,v,u)for i in range(3,55)for v in (1,2)for u in ['train','test']]
METHODS=['lag','size','tree','sync','sync_tree','unstructured','recorded']


def path(j):
    return OUT/f'unit-{j:03d}.npz'


def check():
    assert mne.__version__=='1.11.0'and len(JOBS)==208
    # Only check wave and onset, not labels
    for u in ('wave','onset'):
        files=[mv.STORE/u/mv.name(mv.OB,*j)for j in mv.available(mv.OB)]
        r=pd.read_csv(ROOT/'results/S565/open_views.csv').set_index('tag').loc[u]
        assert digest(files)==r[['files','size','sha256']].to_dict()


def permute(j,n):
    return np.random.default_rng([747,j]).permutation(n)


def signals(j):
    i,v,u=JOBS[j]
    f=mv.name(mv.OB,i,v,u)
    w=mv.load('wave',f)['pz']
    t=mv.load('onset',f)
    assert t['rate']==1000
    tick=t['t'].astype(int)
    idx=tick[:,None]+np.arange(-200,1000)
    assert idx.min()>=0 and idx.max()<len(w)and (np.diff(tick)>0).all()
    x=w[idx].astype(float)
    assert x.shape==((33 if u=='train'else 36)*60,1200)
    x-=x[:,:200].mean(1,keepdims=True)
    x=mne.filter.resample(x,up=128,down=1000,npad='auto',method='fft',verbose=False)
    assert x.shape==(len(tick),154)
    return x[permute(j,len(x)),None,:],tick


def one(j):
    if path(j).exists():return j,'sealed'
    x,t=signals(j)
    n=len(x);k=n//60
    q=split(x,k)
    for h in ('lag','sync'):
        a=fixed_units(q[h+'_edges'],60)
        q[h+'_constrained']=np.array([],int)if a is None else a
        q[h+'_protected']=np.array([],int)if a is None else plan(a,5)
    save(path(j),count=k,shape=x.shape,**q)
    return j,n


def seal():
    return digest([path(j)for j in range(len(JOBS))])


def run(workers):
    check()
    with ProcessPoolExecutor(workers)as pool:
        jobs=[pool.submit(one,j)for j in range(len(JOBS))]
        for c,t in enumerate(as_completed(jobs)):print(c+1,len(jobs),*t.result(),flush=True)
    tab(747,'seal',[seal()])


def audit(j):
    i,v,u=JOBS[j]
    x,t=signals(j);n=len(t);k=n//60
    with np.load(path(j))as z:q=dict(z)
    assert q['count']==k and tuple(q['shape'])==x.shape
    idx=permute(j,n)
    y=np.arange(n)//60
    r=np.zeros(n,int)
    qc={};rows=[]
    for m in METHODS:
        if m=='recorded':a=y[idx]
        elif m=='unstructured':a=np.arange(n)
        elif m in ('lag','sync','size'):
            key='lag'if m=='size'else m
            a=q[key+'_group']
            np.testing.assert_array_equal(a,cut(q[key+'_edges'],k))
            np.testing.assert_array_equal(plan(a,5),q[key+'_fold'])
            if m=='size' and not np.all(np.bincount(a)==60):a=[]
        else:
            key='lag'if m=='tree'else 'sync'
            a=q[key+'_constrained']
            b=fixed_units(q[key+'_edges'],60)
            if b is None:assert len(a)==0
            else:
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(q[key+'_protected'],plan(a,5))
        accept=int(len(a)>0)
        right=bad=pairs=cutunits=contacted=0
        if accept:
            z=contingency(y[idx],a)
            hit=z>0
            exact=(hit.sum(1)==1)&~hit[:,hit.sum(0)>1].any(1)
            bad=int(sum(~exact));right=int(bad==0)
            fold=np.empty(n,int);fold[idx]=plan(a,5)if m!='unstructured'else np.arange(n)%5
            qc[m]=fold
            cutunits=int(((contingency(y,fold)>0).sum(1)>1).sum())
            touch,pairs=contact(r,t,fold,1200)
            np.testing.assert_array_equal(touch,sweep(r,t,fold,1200))
            contacted=int(sum(touch>0))
            if right:np.testing.assert_array_equal(fold[idx],plan(y[idx],5))
        rows.append(dict(person=i,visit=v,phase=u,method=m,files=1,epochs=n,units=k,accepted=accept,
                    correct=right,false_accept=accept-right,abstain=1-accept,misgrouped_units=bad,
                    cut_units=cutunits,raw_pairs=pairs,overlap_epochs=contacted))
    assert rows[1]['correct']<=rows[2]['correct']and rows[0]['correct']==rows[1]['correct']
    save(READ/f'fold-{j:03d}.npz',**qc)
    return rows


def main():
    check()
    assert seal()==pd.read_csv(ROOT/'results/S747/seal.csv').to_dict('records')[0]
    with ProcessPoolExecutor(3)as pool:
        df=pd.DataFrame([q for rows in pool.map(audit,range(len(JOBS)))for q in rows])
    df.to_csv(READ/'records.csv',index=False)
    b=df.groupby(['person','method']).correct.mean().unstack()
    d=(b.tree-b['size']).values
    assert (d>=0).all()and len(d)==52
    boot=np.random.default_rng(747).choice(d,(20000,len(d))).mean(1)
    a=df[df.method=='tree']
    failed=a.groupby('person').false_accept.max()
    t=binomtest(int(failed.sum()),len(failed),alternative='less').proportion_ci(.95)
    primary=dict(n=len(d),files=len(a),accepted=a.accepted.sum(),correct=a.correct.sum(),
              wrong=a.false_accept.sum(),withheld=a.abstain.sum(),all_correct_people=(b.tree==1).sum(),
              users_with_any_accepted=a.groupby('person').accepted.max().sum(),
              users_with_error=failed.sum(),user_error_upper95=t.high,tree=b.tree.mean(),size=b['size'].mean(),
              extra=d.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),better=(d>0).sum(),
              equal=(d==0).sum(),worse=(d<0).sum(),paired_p=binomtest(sum(d>0),sum(d!=0)).pvalue if d.any()else 1.)
    tab(747,'primary',[primary])
    for key,groups in [('all',['method']),('sessions',['method','visit','phase'])]:
        vals=df.groupby(groups)[list(df.loc[:,'files':].columns)].sum().reset_index()
        tab(747,key,vals.to_dict('records'))
    tab(747,'readout',[digest(list(READ.glob('*')))])
    print(primary)


if __name__=='__main__':
    if sys.argv[1]=='check':main()
    else:run(int(sys.argv[1]))

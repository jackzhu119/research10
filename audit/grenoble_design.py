"""S694 fold plans and label-only exposure. No model scores here."""
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupKFold
from grenoble import (NATIVE,SPLITS,WIDTH,ARMS,SETS,DRAWS,receipt,verify,record,
             path,save,sessions,main_cohort,tab,ROOT)
from command_cv import allocation,shuffle_control
from temporal_folds import contact,cut
from count_ledger import Ledger,pairs,rate


def create(y,block,ordinal,i,j):
    s0,s1,s2=map(int,np.random.SeedSequence([694,ordinal,i,j]).generate_state(3))
    base=allocation(block,s0)
    grouped=GroupKFold(n_splits=5,shuffle=True,random_state=s0)
    for k,(tr,te)in enumerate(grouped.split(y,y,groups=block)):
        np.testing.assert_array_equal(np.flatnonzero(base==k),te)
        np.testing.assert_array_equal(np.flatnonzero(base!=k),tr)
    rep=np.repeat(np.random.default_rng(s1).permutation(base[::12]),12)
    mixed=shuffle_control(y,np.zeros(len(y),int),base,s2)
    q=np.stack([mixed,rep,base]).astype(np.int8)
    check(y,block,q)
    return q


def check(y,block,q):
    assert q.shape==(3,len(y))and q.min()==0 and q.max()==4
    assert (np.ptp(q[1:].reshape(2,-1,12),axis=2)==0).all()
    assert (q[2,1:][block[1:]==block[:-1]]==q[2,:-1][block[1:]==block[:-1]]).all()
    hist=np.array([np.bincount(2*f+y,minlength=10)for f in q])
    assert (hist>0).all()and (hist==hist[0]).all()
    np.testing.assert_array_equal(hist[:,::2],5*hist[:,1::2])


def audit(g,i,r,j,folds):
    y=r['y'];b=r['block'];t=r['tick']
    rep=np.arange(len(y))//12
    run=np.zeros(len(y),int)
    C=len(np.unique(b))
    assert b.min()==0 and b.max()+1==C and (np.diff(b)>=0).all()
    for name,f in zip(ARMS,folds):
        a=Ledger(y,f,rep,12,2)
        z=[rate(pairs(y[h],a.q[h],run[h]))for h in (f==k for k in range(5))]
        touching,edges=contact(run,t,f,WIDTH)
        lo=np.full(C,6);hi=np.full(C,-1)
        np.minimum.at(lo,b,f);np.maximum.at(hi,b,f)
        split,_=cut(f,12)
        if name!='event':
            assert not a.certain.any()and np.all(a.q==1/6)and np.all(np.array(z)==.5)and split==0
        if name=='block':assert (hi==lo).all()
        yield dict(dataset=g,person=i,primary=int(main_cohort(g,i)),draw=j,arm=name,
               auc_quota=np.mean(z),events=len(y),forced=int(a.certain.sum()),rounds=len(y)//12,
               rounds_split=split,blocks=C,blocks_split=int(sum(lo!=hi)),contact=int((touching>0).sum()),
               unordered_edges=edges,folds=5,fits=10)


def worker(key):
    g,i=key
    r=record(NATIVE,*key,skip=['x'])
    a=[];rows=[]
    for j in range(DRAWS):
        q=create(r['y'],r['block'],SETS.index(g),i,j)
        a.append(q);rows.extend(audit(g,i,r,j,q))
    save(path(SPLITS,*key),fold=np.stack(a))
    return rows


def confirm():
    verify(NATIVE,693,'epochs');verify(SPLITS,694,'plans')


def main():
    verify(NATIVE,693,'epochs')
    with ProcessPoolExecutor(4)as pool:
        table=pd.DataFrame([r for t in pool.map(worker,sessions())for r in t])
    table.to_csv(SPLITS/'audit.csv',index=False,float_format='%.17g')
    assert len(table)==len(sessions())*DRAWS*3
    q=table.groupby(['dataset','primary','arm'])
    metrics='events forced rounds rounds_split blocks blocks_split contact unordered_edges folds fits'.split()
    summary=q.agg(people=('person','nunique'),plans=('draw','size'),auc_quota=('auc_quota','mean'),
                  **{k:(k,'sum')for k in metrics}).reset_index()
    for kind,all_ in [('contact','events'),('forced','events'),('blocks_split','blocks'),('rounds_split','rounds')]:
        summary[kind+'_rate']=summary[kind]/summary[all_]
    tab(694,'design',summary)
    tab(694,'plans',[receipt(SPLITS)])
    confirm()
    print(summary[['dataset','primary','arm','people','auc_quota','forced_rate','contact_rate','blocks_split_rate']].to_string(index=False))


if __name__=='__main__':main()

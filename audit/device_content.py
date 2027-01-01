"""S777-8 readout of hidden and prompt-isolated output history."""
import numpy as np,pandas as pd
from device_history import (BASE,ROOT,OUT,READ,PANELS,META,NAMES,name,raw,
                       seal,integrity,tab,split_max,digest)
from layout_readout import paired,correct

MAIN=['mode','prior','reordered','eeg','joint']
EXTRA=['supported','support','seen','trained','vocab','copies','query_correct','matched']
DETAIL=MAIN+[h+'_issued'for h in MAIN]+['correct','repeated','add','spoil','net','over_prior']+EXTRA


def records(g):
    b=[];allrows=[]
    for i,j,c,y,o,w,u in raw(g):
        with np.load(name(g,j))as z:
            assert z['model'].tolist()==NAMES and z['fields'].tolist()==META
            plans=z['prior'];meta=z['extra'];conditional=z['matched'];f=int(z['fold'])
        assert plans.shape==(len(y)-3,2,len(NAMES),len(w),w.shape[-1])
        for l,r in enumerate(w):
            deadline='early' if l==0 and len(w)>1 else 'final'
            for h,key in enumerate(y):
                v=o[h];e=split_max(r[h])
                base=dict(panel=g,person=i,file=j,condition=c,action=h,fold=f,budget=deadline,
                          correct=int(key==v))
                for t,split in enumerate(['donor','separated']):
                    full=dict(**base,split=split,eeg=e[key],eeg_issued=e[v],eligible=int(h>=3))
                    if h<3:
                        allrows.append(dict(**full,joint=e[key],joint_issued=e[v]))
                        continue
                    q=dict(zip(NAMES,plans[h-3,t,:,l]))
                    x=dict(zip(META,meta[h-3,t]))
                    if x['supported']==0:
                        np.testing.assert_array_equal(e,q['joint'])
                        np.testing.assert_array_equal(q['prior'],q['mode'])
                    allrows.append(dict(**full,joint=q['joint'][key],joint_issued=q['joint'][v]))
                    hit={p:m[key]for p,m in q.items()};issued={p+'_issued':m[v]for p,m in q.items()}
                    delta=hit['joint']-e[key]
                    hit.update(net=delta,add=max(delta,0),spoil=max(-delta,0),
                            over_prior=hit['joint']-hit['prior'])
                    if x['matched']:
                        a=conditional[h-3]
                        assert abs(a.sum()-1)<1e-12 and x['swaps']>0
                        hit['insert']=a[key];hit['insert_issued']=a[v]
                    else:assert not conditional[h-3].any()
                    b.append(dict(**full,**hit,**issued,**x,repeated=int(x['copies']>0)))
    return pd.DataFrame(b),pd.DataFrame(allrows)


def subset(r):
    for h,t in [('both',r)]+list(r.groupby('fold')):
        yield h,t


def unit(t,cols):
    return t.groupby('person')[cols].mean()


def one(t):
    items=[]
    for g,r in t.groupby('panel'):
        for fold,a in subset(r):
            for (budget,s),b in a.groupby(['budget','split']):
                cols=['eeg','joint','correct','eeg_issued','joint_issued']
                q=unit(b,cols)
                items.append(dict(panel=g,fold=fold,budget=budget,split=s,
                        commands=len(b),people=len(q),**q.mean().to_dict()))
    return items


def main():
    integrity()
    assert seal()==pd.read_csv(ROOT/'results/S777/seal.csv').iloc[0].to_dict()
    d,v=map(lambda b:pd.concat(b,ignore_index=True),zip(*[records(g)for g in PANELS]))
    assert len(v[(v.budget=='final')&(v.split=='donor')])==7938
    f=pd.read_csv(ROOT/'results/S777/folds.csv')
    assert len(d[(d.budget=='final')&(d.split=='donor')])==f.eligible.sum()
    READ.mkdir(exist_ok=True);files=[READ/'trials.csv',READ/'all.csv']
    d.to_csv(files[0],index=False);v.to_csv(files[1],index=False)
    tests=[];controls=[];rank=[];report=[];moved=[];bonus=[];parts=[];allmatched=[]
    for g,r in d.groupby('panel'):
        for fold,t in subset(r):
            for budget,h in t.groupby('budget'):
                a=h[h.split=='donor'];c=h[h.split=='separated']
                p=unit(a,DETAIL);q=unit(c,DETAIL);assert p.index.equals(q.index)
                np.testing.assert_array_equal(p.eeg,q.eeg)
                np.testing.assert_array_equal(a.eeg,c.eeg)
                np.testing.assert_array_equal(a.file,c.file)
                np.testing.assert_array_equal(a.action,c.action)
                context=dict(panel=g,fold=fold,budget=budget,people=len(p),queries=len(a))
                for k,b in [('donor',p),('separated',q)]:
                    report.append(dict(**context,split=k,**b.mean().to_dict()))
                j=a.joint.to_numpy()-c.joint.to_numpy()
                assert np.abs(j[a.copies.to_numpy()==0]).max(initial=0.)<1.e-12
                bonus.append(dict(**context,prior=p.prior.mean(),clean=q.prior.mean(),eeg=p.eeg.mean(),
                     joint=p.joint.mean(),corrected=q.joint.mean(),logged=p.correct.mean(),
                     gained=np.maximum(j,0).sum(),sacrificed=np.maximum(-j,0).sum(),
                     prior_delta=(p.prior-q.prior).mean(),joint_delta=(p.joint-q.joint).mean()))
                for lhs,rhs in [('prior','eeg'),('joint','eeg'),('joint','prior')]:
                    x=p[lhs]-p[rhs];y=q[lhs]-q[rhs]
                    rank.append(dict(**context,left=lhs,right=rhs,
                       favorable=int((x>1e-12).sum()),after=int((y>1e-12).sum()),
                       loss=int(((x>1e-12)&(y< -1e-12)).sum()),
                       gain=int(((y>1e-12)&(x< -1e-12)).sum()),
                       equal_before=int((abs(x)<=1e-12).sum()),equal_after=int((abs(y)<=1e-12).sum())))
                if budget!='final':continue
                for k,b in [('donor',a),('separated',c)]:
                    for u,z in [('copy',b[b.copies>0]),('different',b[b.copies==0]),
                               ('logged_error',b[b.correct==0]),('logged_correct',b[b.correct==1])]:
                        if not len(z):continue
                        parts.append(dict(panel=g,fold=fold,split=k,cell=u,people=z.person.nunique(),
                                      commands=len(z),**z[DETAIL].mean().to_dict()))
                if fold==0:
                    for comp,b in [('mode',p['mode']),('separated',q.prior)]:
                        tests.append(dict(panel=g,comparison=comp,queries=len(a),prior=p.prior.mean(),
                                      baseline=b.mean(),**paired(p.prior-b,777)))
                k=c[c.matched==1]
                if not len(k):
                    if fold==0:controls.append(dict(panel=g,n=0,queries=0,p=1.))
                    continue
                cols=['prior','prior_issued','insert','insert_issued','query_correct','correct']
                u=unit(k,cols)
                z=dict(panel=g,queries=len(k),swaps=int(k.swaps.sum()),clean=u.prior.mean(),
                       one=u['insert'].mean(),clean_output=u.prior_issued.mean(),
                       one_output=u.insert_issued.mean(),prefix_exact=u.query_correct.mean(),
                       correct=u.correct.mean(),**paired(u['insert']-u.prior,778))
                if fold==0:controls.append(z.copy())
                z.pop('p');allmatched.append(dict(fold=fold,**z))
                for key,b in k.groupby('query_correct'):
                    moved.append(dict(panel=g,fold=fold,correct_history=key,people=b.person.nunique(),
                                  queries=len(b),swaps=int(b.swaps.sum()),**b[cols].mean().to_dict()))
    assert len(tests)==12 and len(controls)==6
    correct(tests);correct(controls)
    for k,b in [('primary',tests),('levels',report),('rank',rank),('parts',parts),('bonus',bonus),
              ('full',one(v)),('readout',[digest(files)])]:tab(777,k,b)
    for k,b in [('primary',controls),('all',allmatched),('history',moved)]:tab(778,k,b)
    print(pd.DataFrame(tests)[['panel','comparison','n','prior','baseline','change','wins','losses','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(controls)[['panel','queries','n','one','clean','change','wins','losses','holm']].round(5).to_string(index=False))
    m=pd.DataFrame(bonus)
    print(m[m.fold==0].iloc[:,:12].round(4).to_string(index=False))
    print('eligible',f.eligible.sum(),'matched',f.matched.sum(),'swaps',f.swaps.sum())


if __name__=='__main__':main()

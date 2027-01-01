"""Evaluate S752, preserving complete participant records and decision ties."""
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binomtest
import numpy as np,pandas as pd
from purged_inputs import (KEY,validate,ROOT,BASE,save,ALL,OUT,RULES,GROUPS,ROSTER,
                           files,path,digest,tab)
from purged_train import HEADS,FROZEN,splits
from choice_ladder import targets,credit,choice_path
from rest_compare import holm

READ=BASE/'s752measured'
TOL=1.e-12
SCORES=['auc','topk','first','command']


def preference(x):
    a=x>=np.max(x)-TOL
    return a/a.sum()


def sign(a):return int(a>TOL)-int(a< -TOL)


def switch(x,z):
    a=preference(x);b=preference(z)
    q=[];cut=0
    for i,j in combinations(range(len(a)),2):
        u=sign(x[i]-x[j]);v=sign(z[i]-z[j])
        q.append(u*v)
        cut+=int(not u or not v)
    return dict(top_change=int(not np.array_equal(a,b)),disjoint=int(not (a*b).any()),
                tied_start=int((a>0).sum()>1),tied_end=int((b>0).sum()>1),
                comparisons=len(q),opposite=q.count(-1),tie_pair=cut)


def one(job):
    g,i,v=job
    with np.load(path(job,OUT))as a:n=int(a['n']);R=int(a['R'])
    with np.load(path(job,KEY))as z:t=z['truth'].astype(bool);answer=z['answer'];d=z['design']
    with np.load(path(job,FROZEN))as z:
        b=int(z['arm']);V=z['validation']
        assert b==splits(job)and int(z['references'])==len(ROSTER[g][b::2])
        np.testing.assert_array_equal(z['heads'],HEADS)
        np.testing.assert_array_equal(z['plans'],RULES)
        np.testing.assert_array_equal(V[:2],z['matched'].mean((0,2)))
        s=np.concatenate([z['full'],z['donor'][None,:]])
    assert (d[np.arange(len(d)),:,answer].ravel()==t).all()
    base=dict(panel=g,person=i,visit=v,part=b,decisions=len(d))
    models=[];decisions=[];score=[];direct=[]
    for name,r in zip([*HEADS,'donor'],s):
        a=targets(r.reshape(-1,R,n),t.reshape(-1,R,n))
        t1=a['pooled_auc'];t2=a['target_recall'].mean()
        result=choice_path(d,r.reshape(len(d),-1),n)
        chosen=credit(result,answer)
        # Independently reverse the membership axis and check winner sets.
        z=np.cumsum(d*r.reshape(len(d),-1,1),axis=1)[:,n-1::n,:]
        direct.append(int(np.any(result!=(z==z.max(2,keepdims=True)),axis=2).sum()))
        state=[t1,t2,chosen[:,0].mean(),chosen[:,-1].mean()]
        models.append(dict(**base,method=name,**dict(zip(SCORES,state))))
        decisions.append(chosen[:,-1]);score.append(state)
    assert sum(direct)==0
    decisions=np.stack(decisions);score=np.stack(score)
    chosen=[];val=[];ranks=[];z0=score[:4,-1]
    for tag,w in zip(RULES,V):
        p=preference(w)
        chosen.append(dict(**base,policy=tag,**dict(zip(SCORES,p@score[:4])),**dict(zip(HEADS,p))))
        for h,a,m in zip(HEADS,w,score[:4,0]):
            val.append(dict(**base,policy=tag,model=h,estimate=a,later_auc=m,
                            error=a-m,absolute=abs(a-m)))
    z={**dict(zip(RULES,V)),**dict(zip(SCORES,score[:4].T))}
    for a,b1 in [('event','command_cv'),('event','forward'),('command_cv','forward'),
                 ('adjacent','forward'),('event','final'),('command_cv','final'),
                 ('forward','final'),('event','auc'),('auc','topk'),('auc','final'),('topk','final')]:
        # Distinguish calibration by grouped split from the actual command endpoint.
        def key(s):
            if s=='command_cv':return V[1]
            if s=='final':return z0
            return z[s]
        left=key(a);right=key(b1)
        u=preference(left)@decisions[:4];h=preference(right)@decisions[:4]
        diff=h-u
        ranks.append(dict(**base,start=a,end=b1,**switch(left,right),
            added=np.maximum(diff,0).sum(),lost=np.maximum(-diff,0).sum(),mean=diff.mean()))
    save(path(job,READ),measured=score,choices=decisions,validation=V,numeric_checks=direct)
    return models,chosen,val,ranks


def paired(d):
    d=np.asarray(d)
    z=np.random.default_rng(752).choice(d,(20000,len(d))).mean(1)
    w=int(sum(d>TOL));l=int(sum(d< -TOL))
    return dict(n=len(d),mean=d.mean(),lo=np.quantile(z,.025),hi=np.quantile(z,.975),
        improved=w,worse=l,tie=len(d)-w-l,p=binomtest(w,w+l).pvalue if w+l else 1.)


def correct(rows):
    for r,p in zip(rows,holm([a['p']for a in rows])):r['holm']=p


def main():
    validate()
    assert files(FROZEN)==pd.read_csv(ROOT/'results/S752/seal.csv').to_dict('records')[0]
    with ProcessPoolExecutor(3)as pool:rows=list(pool.map(one,ALL))
    bases=[]
    for j,k in enumerate(['models','choice','auc','changes']):
        d=pd.DataFrame([q for v in rows for q in v[j]])
        d.to_csv(READ/(k+'.csv'),index=False)
        bases.append(d)
    m,c,v,r=bases
    models=[];choice=[];val=[];changes=[];primary=[];cross=[];additional=[]
    for g in GROUPS:
        a=m[m.panel==g]
        for key,block in a.groupby('method'):
            h=block.groupby('person')[SCORES].mean()
            models.append(dict(panel=g,method=key,n=len(h),histories=len(block),
                               commands=block.decisions.sum(),**h.mean().to_dict()))
        for arm in (0,1):
            section=a[(a.method=='donor')&(a.part==arm)]
            evidence=section.groupby('person')[SCORES].mean()
            z=paired(evidence.command-1/36)
            item=dict(panel=g,references=len(ROSTER[g][arm::2]),arm=arm,
                      commands=section.decisions.sum(),**evidence.mean().to_dict(),**z)
            if arm==0:cross.append(item)
            else:item.pop('p');additional.append(item)
        b=c[c.panel==g]
        t=b.groupby(['person','policy']).command.mean().unstack()
        assert len(t)==len(ROSTER[g])
        for p in ['command','forward']:
            primary.append(dict(panel=g,policy=p,baseline=t.event.mean(),measured=t[p].mean(),
                             **paired(t[p]-t.event)))
        for p,block in b.groupby('policy'):
            a=block.groupby('person')[SCORES+HEADS].mean()
            choice.append(dict(panel=g,policy=p,n=len(a),commands=block.decisions.sum(),**a.mean().to_dict()))
        for (p,k),block in v[v.panel==g].groupby(['policy','model']):
            a=block.groupby('person')[['estimate','later_auc','error','absolute']].mean()
            val.append(dict(panel=g,policy=p,model=k,n=len(a),**a.mean().to_dict()))
        for (p,z),block in r[r.panel==g].groupby(['start','end']):
            a=block.groupby('person')['mean'].mean()
            changes.append(dict(panel=g,start=p,end=z,n=len(a),histories=len(block),
              commands=block.decisions.sum(),**block.loc[:,'top_change':'lost'].sum().to_dict(),change=a.mean()))
    correct(primary);correct(cross)
    for k,z in [('primary',primary),('transfer',cross+additional),('held',models),('choice',choice),
                ('comparison',changes),('forecast',val)]:tab(752,k,z)
    tab(752,'readout',[digest(list(READ.glob('*')))])
    print(pd.DataFrame(primary).round(6).to_string(index=False))
    print(pd.DataFrame(cross).round(5).to_string(index=False))
    print(pd.DataFrame(changes).query('start=="event" and end=="command_cv"')[
        ['panel','histories','top_change','opposite','added','lost','change']].round(5).to_string(index=False))


if __name__=='__main__':main()

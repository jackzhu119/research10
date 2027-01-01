"""S741. Re-index the original electrodes without the S740 readers.
Compare the S717 command arrays instead of the S719 stored transfer files.
Recompute all six BI2015a and BCIAUT options from events and coefficients.
No donor calibration or option tuning in the recipient evaluations.
"""
from itertools import combinations
from math import lcm
import numpy as np,pandas as pd
from first_order import ROOT,BASE,tab
from typing_packets import digest
from assignment_audit import assignment_tail
import lead_choice as erp
from lead_transfer import pairs
import lead_external as ex
from lead_external_lock import file,PAIR
import longitudinal_source as au
import longitudinal_fit as ag
from scipy.stats import binomtest

S=('CZ','P3','PZ','P4')
OPTIONS=list(combinations(S,2))
SETUPS=list(combinations(S,3))
COMB=list(combinations(range(12),2))
LABELS=['Lee','GIPSA','BCIAUT','BI2015a']


def index(sites,edges):
    labels=[set(sites[i]for i in t)for t in edges]
    assert len(labels)==len(set(map(frozenset,labels)))
    return [labels.index(set(t))for t in OPTIONS]


def direct(sites,edges,coef,x):
    ids=index(sites,edges)
    H=np.zeros((6,len(sites),12))
    for m,i in enumerate(ids):
        a,b=edges[i]
        c=coef[i,:-1]
        H[m,a]=c-c.mean();H[m,b]=-H[m,a]
    return np.einsum('isd,jsd->ji',x,H)+coef[ids,-1,None]


def aut():
    z=[];refs=[]
    for i in au.PEOPLE:
        hits=[]
        for j in au.VISITS:
            with np.load(ag.file(i,j))as fit:
                if j==1:
                    refs.append(fit['rank'][index(au.SITES,au.EDGES)])
                    continue
                with np.load(au.path(i,j,'test'))as f,np.load(au.KEYS/au.name(i,j))as r:
                    logits=direct(tuple(f['sites']),au.EDGES,fit['pair'],f['x'])
                    y=r['test_object'];codes=f['flash'].reshape(50,-1)
                    assert np.all(codes.ravel()==r['test_flash'])
                    for m,k in enumerate(y):
                        total=np.array([np.bincount(codes[m],q)for q in logits.reshape(6,50,-1)[:,m]])
                        s=total>=total.max(1,keepdims=True)-1e-12
                        assert (s.sum(1)==1).all()
                        hits.append(s[:,k])
        assert len(hits)==300
        z.append(np.mean(hits,0))
    return np.array([refs]),np.array([z]),300


def bi():
    ex.check()
    q=[];u=[];count=[]
    for i in ex.STUDY:
        with np.load(ex.path(i,3))as t,np.load(file(i,PAIR))as f:
            s=t['sites'].tolist();b=f['pairs'];y=t['y'].reshape(-1,12)
            x=direct(s,b,f['directions'][1],t['x']).reshape(6,-1,12)
            q.append(f['rank'][0,index(s,b)])
        # All 66 possible two-target sets. Compare their sum to the true set.
        totals=x[...,np.array(COMB)].sum(-1)
        top=totals==totals.max(-1,keepdims=True)
        ii=(y[:,np.array(COMB)].sum(-1)==2)
        assert (ii.sum(1)==1).all()and (top.sum(-1)==1).all()
        u.append((top&ii).sum(-1).mean(1));count.append(len(y))
    assert sum(count)==1884
    return np.array([q]),np.array([u]),lcm(*count)


def old(g):
    v=[];z=[]
    for jobs in pairs(g):
        x=[];u=[]
        for a,b in jobs:
            with np.load(erp.path(a,erp.PLAN))as plan,np.load(erp.path(a,erp.VOTE))as obs:
                ii=index(plan['sites'].tolist(),obs['pairs'])
                x.append(obs['scores'][:,ii,list(obs['columns']).index('command')].mean(0))
            with np.load(erp.path(b,erp.PLAN))as plan,np.load(erp.path(b,erp.ASSESS))as f:
                ids=index(plan['sites'].tolist(),f['pairs'])
                u.append(f['correct'][ids,:,-1].mean(1))
        v.append(x);z.append(u)
    return np.array(v),np.array(z),36 if g=='Lee'else 12


def designs():
    for folder in (erp.PLAN,erp.ASSESS,erp.VOTE):erp.check(folder)
    d={g:old(g)for g in LABELS[:2]}
    d['BCIAUT']=aut();d['BI2015a']=bi()
    refs=pd.read_csv(ROOT/'results/S740/readout.csv').set_index('panel')
    for g,(v,u,grid)in d.items():
        panels=[t[0].reshape(-1,6)for k,t in d.items()if k!=g]
        fixed=np.mean([x.mean(0)for x in panels],0)
        common=int(fixed.argmax())
        score=[]
        for s in SETUPS:
            idx=[j for j,t in enumerate(OPTIONS)if set(t)<set(s)]
            score.append(np.mean([np.mean(np.max(x[:,idx],1))for x in panels]))
        s=SETUPS[int(np.argmax(score))]
        ids=[j for j,t in enumerate(OPTIONS)if set(t)<set(s)]
        choice=np.array([[ids[int(r[ids].argmax())]for r in view]for view in v])
        with np.load(BASE/'s740layout'/(g+'.npz'))as f:
            assert SETUPS[int(f['frame'])]==s and common==int(f['constant'])
            np.testing.assert_array_equal(np.eye(6)[choice],f['choice'])
            np.testing.assert_allclose(v,f['rank'],atol=2.e-13,rtol=0)
        n=v.shape[1]
        A=np.mean([x[:,r]for x,r in zip(u,choice)],0)
        path=BASE/'s740test'/(g+'.npz')
        assert digest([path])==refs.loc[g].to_dict()
        with np.load(path)as f:
            np.testing.assert_allclose(u,f['credits'],atol=1.e-13,rtol=0)
            np.testing.assert_allclose(A,f['match'],atol=1.e-13,rtol=0)
        integer=np.rint(A*grid).astype('i8')
        np.testing.assert_allclose(A,integer/grid,atol=1.e-13,rtol=0)
        mean=u.mean((0,1))
        P,R=A.diagonal().mean(),A.mean()
        F=mean[common];local=mean[ids].max();global_=mean.max()
        M=P-R;spread=local-R;exclusion=global_-local;opportunity=global_-F
        assert min(spread,exclusion,opportunity)>-1e-12
        assert abs(P-F-M+spread+exclusion-opportunity)<2e-14
        t=A.diagonal()-u[:,:,common].mean(0)
        assert abs(t.mean()-(P-F))<1e-14
        a=[];b=[]
        for omit in range(n):
            use=np.arange(n)!=omit;part=A[use][:,use]
            a.append(t[use].mean());b.append(np.diag(part).mean()-part.mean())
        meta=dict(panel=g,n=n,personal=P,mixture=R,frame_best=local,all_best=global_,fixed=F,
                  matching=M,spread=spread,excluded=exclusion,missed=opportunity,gain=P-F,
                  gain_min=min(a),gain_max=max(a),match_min=min(b),match_max=max(b))
        yield g,integer,grid,meta


def main():
    parts=[];audit=[]
    ref=pd.read_csv(ROOT/'results/S740/primary.csv').query("contrast=='reassigned'").set_index('panel')
    for g,x,d,info in designs():
        print(g,'checked',flush=True)
        u=assignment_tail(x)
        v=assignment_tail(x,True)
        for k in ('at_least','equal','allocations','users','classes'):assert u[k]==v[k]
        parts.append(info)
        mc=ref.loc[g]
        hits=int(round(mc.p*100000))-1
        assert 0<=hits<=99999
        audit.append(dict(panel=g,ticks=d,**u,reverse_states=v['states'],mc_p=mc.p,mc_hits=hits,
                          mc_check=binomtest(hits,99999,u['p']).pvalue))
        print(g,u,flush=True)
    tab(741,'decomposition',parts);tab(741,'exact',audit)
    print(pd.DataFrame(parts).round(5).to_string(index=False))


if __name__=='__main__':main()

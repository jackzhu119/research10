"""S730. Test all common competitors, holding destination training fixed.
This post hoc intersection-union analysis is the paired win probability
among discordant participants. It is not a test about equal mean scores.
"""
from itertools import product
import numpy as np,pandas as pd
from scipy.stats import binom,binomtest
from lead_choice import (PLAN,VOTE,CHOICE,ASSESS,path,tab,BASE,ROOT,digest,check,
                         weights,SCHEMES,save)
from lead_transfer import pairs,NATIVE
from lead_external_lock import STUDY,PAIR,verify,seal,file
from lead_external_score import P,LABELS
from rest_compare import holm

OUT=BASE/'s730common'
TOL=1.e-12


def get(g):
    v=[];u=[];sites=[]
    for direction in pairs(g):
        x=[];z=[]
        for a,b in direction:
            with np.load(path(a,VOTE))as f:cal=f['scores'][:,:,-1].mean(0)
            with np.load(path(b,NATIVE))as f:
                np.testing.assert_array_equal(f['policy'][SCHEMES.index('command')],weights(cal))
                outcome=f['correct'][1,:,:,-1].mean(1)
                if not sites:sites=['-'.join(f['input_sites'][t])for t in f['pairs']]
                assert sites==['-'.join(f['input_sites'][t])for t in f['pairs']]
            x.append(cal);z.append(outcome)
        v.append(x);u.append(z)
    return np.stack(v),np.stack(u),sites


def external(k):
    from lead_external import sites
    x=[];z=[];names=np.array(sites())
    for i in STUDY:
        with np.load(file(i,PAIR))as f:v=f['rank'][0];e=f['pairs']
        with np.load(file(i,P))as f:u=f['utility'][1,k]
        x.append(v);z.append(u)
    return np.array([x]),np.array([z]),['-'.join(names[j])for j in e]


def cross(v,u):
    _,n,_=v.shape
    pref=weights((v.sum(1,keepdims=True)-v)/(n-1))
    return (pref*u).sum(2).mean(0),pref


def resample(v,u,own,w):
    m,n,p=v.shape
    shared=0;optimistic=0;mass=0
    for a,b in zip(v,u):
        observation=np.empty(len(w))
        stable=0
        for l in range(0,len(w),128):
            r=w[l:l+128]
            size=n-r
            if np.any(size==0):raise ValueError('Empty donor set')
            # Every copy of the recipient must be excluded.
            score=((r@a)[:,None,:]-r[:,:,None]*a[None])/size[:,:,None]
            top=weights(score)
            observation[l:l+len(r)]=(r*(top*b).sum(2)).sum(1)/n
            if l==0:
                for k in [1,7,37]:
                    index=np.repeat(np.arange(n),r[k])
                    g=0
                    for key in np.unique(index):
                        keep=index[index!=key]
                        h=weights(a[keep].mean(0))
                        g+=r[k,key]*(b[key]@h)
                    np.testing.assert_allclose(observation[k],g/n,atol=1.e-12)
            stable+=(r*(top@weights(a.mean(0)))).sum()
        shared+=observation/m
        optimistic+=(w@b).max(1)/(n*m)
        mass+=stable/(m*n*len(w))
    return w@own/n-shared,w@own/n-optimistic,mass


def level(g,key,v,u,names):
    m,n,p=v.shape
    assert v.shape==u.shape and m in [1,2]
    pref=weights(v)
    own=(u*pref).sum(2).mean(0)
    common,pcommon=cross(v,u)
    layout=list(product(range(p),repeat=m))
    z=np.stack([x[:,np.array(idx)]for x,idx in zip(u,zip(*layout))]).mean(0)
    assert z.shape==(n,p**m)
    diff=own[:,None]-z
    positive=np.sum(diff>TOL,axis=0);negative=np.sum(diff< -TOL,axis=0)
    prob=binom.sf(positive-1,positive+negative,.5)
    assert np.isfinite(prob).all()
    biggest=int(prob.argmax());high=int(z.mean(0).argmax())
    for j in {biggest,high,p-1,0}:
        a,b=positive[j],negative[j]
        assert abs(prob[j]-(binomtest(a,a+b,alternative='greater').pvalue if a+b else 1.))<1e-13
    boot=np.random.default_rng(730).multinomial(n,np.full(n,1/n),20000)
    cloud,maxima,rate=resample(v,u,own,boot)
    lo,hi=np.quantile(cloud,[.025,.975]);l,h=np.quantile(maxima,[.025,.975])
    save(OUT/f'{g}-{key}.npz',personal=own,fixed_by_subject=common,choice=pcommon,
         common_sweep=z,mean_diff=cloud,max_diff=maxima,p=prob)
    meta=dict(panel=g,metric=key,n=n,combinations=len(layout),personal=own.mean(),
              common=common.mean(),practical_gain=(own-common).mean(),practical_lo=lo,practical_hi=hi,
              hindsight=z.mean(0).max(),gap=diff.mean(0).min(),lo=l,hi=h,
              fixed_person_match=(pcommon*pref).sum(2).mean(),donor_stability=rate,
              mean_best=' / '.join(names[i]for i in layout[high]),
              least_favourable=' / '.join(names[i]for i in layout[biggest]),
              better=positive[biggest],worse=negative[biggest],tied=n-positive[biggest]-negative[biggest],
              p_max=prob.max())
    assert abs(meta['hindsight']-np.mean(u.mean(1).max(1)))<1.e-12
    return meta


def main():
    check(VOTE);check(CHOICE);verify()
    assert seal(P)==pd.read_csv(ROOT/'results/S724/outcome_seal.csv').to_dict('records')[0]
    files=[path(b,NATIVE)for g in ('Lee','GIPSA')for group in pairs(g)for a,b in group]
    assert digest(files)==pd.read_csv(ROOT/'results/S719/cross_seal.csv').to_dict('records')[0]
    rows=[]
    for g in ('Lee','GIPSA'):
        a=level(g,'command',*get(g))
        old=pd.read_csv(ROOT/'results/S719/transfer.csv').query("regime=='refit' and dataset==@g").iloc[0]
        np.testing.assert_allclose([a['personal'],a['hindsight']],[old.own,old.oracle],atol=1.e-11)
        rows.append(a)
    for k,metric in enumerate(LABELS):
        a=level('BI2015a',metric,*external(k))
        old=pd.read_csv(ROOT/'results/S724/controls.csv').set_index('metric').loc[metric]
        np.testing.assert_allclose([a['personal'],a['common'],a['hindsight']],
                   [old.prescribed,old.donor_choice,old.hindsight_common],atol=1.e-11)
        rows.append(a)
    q=holm([r['p_max']for r in rows])
    tab(730,'primary',[{**r,'holm':p}for r,p in zip(rows,q)])
    tab(730,'seal',[digest(list(OUT.glob('*.npz')))])
    print(pd.read_csv(ROOT/'results/S730/primary.csv').round(6).to_string(index=False))


if __name__=='__main__':main()

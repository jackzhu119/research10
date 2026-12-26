"""S406. Decompose geometric absence into a static degree bias and excess under
a reference drawing m missing cells uniformly without replacement.
This reference is diagnostic, NOT a model of adaptive feedback.
"""
from collections import defaultdict
import sys
import numpy as np
import pandas as pd
from masked_eeg import load,evidence,design,OUT as PREV
from marker_masks import neighborhood,pmf
from mask_forensics import exact
from first_order import BASE,tab
from appliance_eeg import interval,idx,fit_logit,regularized_direction

OUT=BASE/'s406out'


def geometry(A,shape):
    """Both coordinates are candidate-centered. Null is the expected raw coordinate."""
    N=neighborhood(*shape)
    absent=~A.astype(bool).any(0)
    m=absent.sum();k=A.shape[1]
    degree=N.sum(1)
    null=(2*m/k-1.)*degree
    h=N.astype(float)@absent
    corrected=2*(h-degree*m/k)
    a=design(A,shape)[0]
    assert np.allclose(a-null+null.mean(),corrected-corrected.mean())
    return a,null-null.mean(),corrected-corrected.mean(),m


def analyze(g):
    items,_=load(g)
    file=defaultdict(list)
    for r in items:file[r.key].append(r)
    def fit(keys):
        if keys not in cache:
            t=[r for f in sorted(keys)for r in file[f]]
            cache[keys]=regularized_direction(np.vstack([r.X for r in t]),np.concatenate([r.mask[:,r.y]for r in t]))
        return cache[keys]
    cache={}
    joint={}
    def train(keys,b):
        token=keys,b
        if token not in joint:
            rows=[];y=[]
            for f in sorted(keys):
                w=fit(keys-{f})
                for u in file[f]:
                    z=evidence(u.X[:b],u.mask[:b],w)
                    a,n,c,m=geometry(u.mask[:b],u.shape)
                    rows.append(np.stack([z-z.mean(),a,c],1));y.append(u.y)
            h=np.stack(rows);y=np.array(y)
            s=np.sqrt(np.mean(h**2,axis=(0,1)))
            s[s<1e-12]=1.
            h/=s
            joint[token]=s,fit_logit(h[:,:,:2],y),fit_logit(h[:,:,[0,2]],y)
        return joint[token]
    rows=[]
    for key,case in sorted(file.items()):
        r=case[0]
        keys=frozenset(q.key for q in items if q.key!=key and q.person==r.person and q.condition==r.condition
                          and q.day==r.day and q.phase=='Train')
        if len(keys)<2:continue
        w=fit(keys)
        for budget,b in [('full',None),('prefix17',17)]:
            if b and any(len(v.mask)<b for f in keys for v in file[f]):continue
            s,v,h=train(keys,b)
            for u in case:
                if b and len(u.mask)<b:continue
                A=u.mask[:b]
                a,n,c,m=geometry(A,u.shape)
                z=evidence(u.X[:b],A,w)
                t=(z-z.mean())/s[0]
                out=dict(eeg=pmf(z),joint=pmf(v[0]*t+v[1]*a/s[1]),zero_geometry=pmf(v[0]*t),
                    degree_only=pmf(v[0]*t+v[1]*n/s[1]),conditional=pmf(v[0]*t+v[1]*c/s[1]),
                    refit=pmf(h[0]*t+h[1]*c/s[2]))
                match=exact(A,u.shape)
                out['joint_exact']=np.eye(len(a))[match[0]]if len(match)==1 else out['eeg']
                if m==0:
                    assert np.allclose(n,a) and np.all(c==0)
                    assert np.array_equal(out['degree_only'],out['joint'])
                    assert np.array_equal(out['conditional'],out['zero_geometry'])
                rows.append(dict(**u.m,budget=budget,stage='test'if u.phase=='Test'else 'leave_file',
                     missing=m,flag=int(len(match)==1),degree=neighborhood(*u.shape)[u.y].sum(),
                     scale=s[1],alpha=v[1],eeg_sign=np.sign(v[0]),
                     **{key:p[u.y]for key,p in out.items()}))
    d=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/(g+'.csv'),index=False)
    # Exact link to the initial S392 scores, including cases where its reference is wrong.
    if (PREV/(g+'_scores.csv')).exists()and not d.empty:
        keys=['file_hash','trial','stage','budget']
        old=pd.read_csv(PREV/(g+'_scores.csv'))
        # S406 has only same-session test or within-session hold-one-file fits.
        old=old[old.stage.isin(['test','leave_file'])]
        v=d.set_index(keys)
        for h in ('eeg','joint','zero_geometry','joint_exact'):
            a=old[old.model==h].set_index(keys)
            assert np.allclose(a.loc[v.index,'accuracy'],v[h])
            if h=='joint':assert len(a)==len(v)
    print(g,len(d),flush=True)


def summary(gs):
    scores=[];changes=[];paired=[]
    models=['eeg','joint','zero_geometry','degree_only','conditional','refit','joint_exact']
    for g in gs:
        h=pd.read_csv(OUT/(g+'.csv'))
        for (stage,condition,budget),v in h.groupby(['stage','condition','budget']):
            for subset,u in [('all',v),('complete_visibility',v[v.missing==0]),('unflagged',v[v.flag==0])]:
                if not len(u):continue
                meta=dict(study=g,condition=condition,stage=stage,budget=budget,subset=subset,
                      blocks=len(u),people=u.person.nunique())
                t=u.groupby('person')[models].mean()
                I=idx(g,[g]*len(t),seed=406)
                for key in models:
                    scores.append(dict(**meta,model=key,full_visibility=int(u.missing.eq(0).sum()),
                          negative_eeg_sign=int(u.eeg_sign.lt(0).sum()),**interval(t[key].to_numpy(),I)))
                for a,b in [('joint','eeg'),('conditional','eeg'),('refit','eeg'),('joint','degree_only'),
                         ('conditional','joint'),('joint_exact','joint'),('conditional','zero_geometry')]:
                    x=(t[a]-t[b]).to_numpy()
                    changes.append(dict(**meta,contrast=a+'_minus_'+b,positive=int((x>1e-10).sum()),
                        negative=int((x< -1e-10).sum()),**interval(x,I)))
        for budget,v in h.groupby('budget'):
            for method in ['joint','conditional','refit','joint_exact']:
                gains=v[method]-v.eeg
                q=gains.groupby([v.person,v.condition,v.stage]).mean().unstack('stage')
                if 'test' not in q or 'leave_file' not in q:continue
                b=(q['test']-q['leave_file']).unstack('condition')
                for a,t in [('SUP','CBP'),('AD','CB'),('ADdiff','CB'),('RC','CB'),('CBCol','CB'),('RD','CB')]:
                    if a not in b or t not in b:continue
                    for key,x in [(a,b[a]),(t,b[t]),(a+'_minus_'+t,b[a]-b[t])]:
                        x=x.dropna().to_numpy()
                        if not len(x):continue
                        paired.append(dict(study=g,budget=budget,method=method,pair=a+'_'+t,contrast=key,
                           people=len(x),**interval(x,idx(g,[g]*len(x),seed=406))))
    for key,d in [('scores',scores),('changes',changes),('phase_change',paired)]:tab(406,key,d)
    print(pd.DataFrame(scores).query("subset=='all' and budget=='full'").pivot(
          index=['study','condition','stage'],columns='model',values='estimate').round(5).to_string())


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:analyze(g)


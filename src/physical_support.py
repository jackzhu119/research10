"""S509. Conditional comparison sets, matched by shared flashes without using the neural scores."""
from functools import lru_cache
from itertools import permutations
from math import comb
import numpy as np
import pandas as pd
from first_order import BASE,tab
from rank_transfer import BNCI,old_bnci,trajectory,decomposition,regularized_direction
from prompt_calibration import DATA,OUT
from prompt_calibration import PEOPLE,ACQ,REPEATS,source_keys
from typing_dose import TAGS,ROT,READY,data
from appliance_eeg import interval,idx

HOME=BASE/'s509out'


def probability(scores,target,keep,strata):
    """Target competes with uniformly chosen negatives, conditional on counts per stratum."""
    s=np.asarray(scores)
    if (not np.isfinite(s).all()or len(keep)!=len(s)or keep.dtype!=bool or
        strata.shape!=s.shape or not 0<=target<len(s)):raise ValueError('invalid conditional sample')
    if not keep[target]:return 0.
    d=np.array([1.])
    remaining=np.arange(len(keep))!=target
    for j in np.unique(strata[remaining]):
        I=remaining&(strata==j)
        draw=int(keep[I].sum())
        if not draw:continue
        ties=int((s[I]==s[target]).sum())
        lower=int((s[I]<s[target]).sum())
        if lower+ties<draw:return 0.
        total=comb(int(I.sum()),draw)
        block=np.array([comb(ties,r)*comb(lower,draw-r)/total for r in range(min(ties,draw)+1)])
        d=np.convolve(d,block)
    return float(np.sum(d/np.arange(1,len(d)+1)))


def axes(K):
    if K!=36:raise ValueError('fixed 6 x 6 grid required')
    return np.arange(K)//6,np.arange(K)%6


@lru_cache(maxsize=36)
def moves(target):
    row,col=divmod(target,6)
    def axis(a):
        z=np.arange(6)
        other=z[z!=a]
        x=np.tile(z,(120,1))
        x[:,other]=np.array(list(permutations(other)))
        return x
    r=axis(row);c=axis(col)
    k=(6*r[:,None,:,None]+c[None,:,None,:]).reshape(-1,36).astype('uint8')
    assert np.all(k[:,target]==target)and len(k)==14400
    k.setflags(write=False)
    return k


def shape_probability(v,target,keep):
    if not keep[target]:return 0.
    if keep.sum()==1 or np.sum(v>=v[target])==1:return 1.
    h=moves(target)
    j=np.flatnonzero(keep)
    x=v[h[:,j]]
    return np.mean((x.max(1)==v[target])/(x==v[target]).sum(1))


def control(a,z,t,h,is_grid):
    q=decomposition(z,t,h)
    keep=h>0
    count=a[a[:,t]].sum(0)
    assert np.all(a.sum(0)==count[t])
    ref=probability(z,t,keep,count*0)
    assert abs(ref-q['expected'])<1.e-12
    y=probability(z,t,keep,count)
    out=dict(covered=q['covered'],wave=q['wave'],observed=q['observed'],size=q['size'],
        flat=ref,flash=y,flat_residual=q['observed']-ref,flash_residual=q['observed']-y,flash_change=y-ref,
        shared=np.sum((count>0)&keep)-keep[t],other_shared=np.sum(count>0)-1,
        sharing_fraction=(np.sum((count>0)&keep)-keep[t])/max(1,(np.sum(keep)-keep[t])),
        complete_alias=np.sum((count==count[t])&keep)-keep[t])
    if is_grid:
        r,c=axes(len(z))
        g=(r==r[t])+2*(c==c[t])
        assert np.all(count==((r==r[t]).astype(int)+(c==c[t]).astype(int))*(count[t]//2))
        axis=probability(z,t,keep,g)
        shape=shape_probability(z,t,keep)
        out.update(axis=axis,shape=shape,axis_residual=q['observed']-axis,shape_residual=q['observed']-shape,
            axis_change=axis-ref,shape_change=shape-ref,
            row_peers=np.sum((r==r[t])&keep)-keep[t],column_peers=np.sum((c==c[t])&keep)-keep[t])
    return out


def panels():
    for tag in BNCI:
        x=list(old_bnci(tag))
        for p in sorted(set(a.person for a in x)):
            train=[a for a in x if a.person==p and not a.stage]
            w=regularized_direction(np.vstack([a.X for a in train]),np.concatenate([a.truth for a in train]))
            other=[a for a in x if a.person!=p and a.stage]
            for a in (b for b in x if b.person==p and b.stage):
                yield (tag,p,a.number,-1,-1,a.A,a.X@w,a.y,
                       np.bincount([v.y for v in other],minlength=36),
                       np.bincount([v.y for v in other if v.number==a.number],minlength=36))
    keys=source_keys()
    for p in PEOPLE:
        with np.load(DATA/f'test-{p:02d}.npz')as fl,np.load(OUT/f'wave-{p:02d}.npz')as wave:
            for ch in ACQ:
                for rep in REPEATS:
                    k=f'{ch}_{rep}_'
                    donors=np.stack([keys[w,(ch,rep)]for w in PEOPLE if w!=p])
                    seq=fl[k+'physical'].reshape(5,-1)
                    r,c=axes(36)
                    for j,q in enumerate(seq):
                        A=(q[:,None]==r)|(q[:,None]==6+c)
                        yield ('noble',p,j,ch,rep,A,wave[k+'flash'].reshape(5,-1)[j],keys[p,(ch,rep)][j],
                            np.bincount(donors.ravel(),minlength=36),np.bincount(donors[:,j],minlength=36))
    for tag in TAGS:
        items=data(tag)
        with np.load(READY/(tag+'.npz'))as bank:
            for i,a in enumerate(items):
                other=np.stack([b.label for b in items if b.person!=a.person])
                for j,m in enumerate(a.mask):
                    yield (tag,a.person,j,-1,a.prompt,m,bank[f'{i}_own_same_mode_event'].reshape(10,-1)[j],a.label[j],
                            np.bincount(other.ravel(),minlength=36),np.bincount(other[:,j],minlength=36))


def analyze():
    HOME.mkdir(exist_ok=True)
    rows=[];strata=[]
    for study,p,j,ch,run,A,flash,t,vocab,position in panels():
        is_grid=study not in ['char','cb','comb']
        for budget,n in [('two',ROT.get(study,72 if study=='char'else 12)),('full',len(A))]:
            a=A[:n]
            scores=(a.T@flash[:n])/a.sum(0)
            for name,h in [('any',vocab),('position',position)]:
                args=dict(study=study,person=p,number=j,ch=ch,run=run,budget=budget,prior_type=name)
                rows.append(dict(**args,**control(a,scores,t,h,is_grid)))
                share=a[a[:,t]].sum(0)
                for count in np.unique(share):
                    ok=(share==count)&(np.arange(36)!=t)
                    if ok.any():
                        strata.append(dict(**args,presentations=int(share[t]),in_common=int(count),count=int(ok.sum()),
                                           retained=int((ok&(h>0)).sum())))
    d=pd.DataFrame(rows)
    assert len(d)==4*(660+914)
    d.to_csv(HOME/'controls.csv.gz',index=False)
    u=pd.DataFrame(strata)
    u.to_csv(HOME/'strata.csv.gz',index=False)
    group=['study','budget','prior_type']
    tab(509,'strata',u.groupby(group+['presentations','in_common'])[['count','retained']].sum().reset_index())
    check=pd.read_csv(BASE/'s508out/held.csv.gz')
    details=[];effects=[]
    for (study,budget,kind),v in d.groupby(group):
        q=v.drop(columns=group+['number','ch','run']).dropna(axis=1,how='all').groupby('person').mean()
        assert not q.isna().any().any()
        I=idx(study,[0]*len(q),seed=509)
        header=dict(study=study,budget=budget,prior_type=kind,people=len(q),commands=len(v))
        if study not in TAGS:
            z=check[(check.study==study)&(check.prior_type==kind)&(check.full.eq(1)if budget=='full'else check.appearances.eq(2))]
            assert len(z)==len(v)
            for k,t in [('wave','wave'),('observed','observed'),('flat','expected')]:
                np.testing.assert_allclose(v[k].mean(),z[t].mean(),atol=1.e-12,rtol=0)
        details.append(dict(**header,**q.mean().to_dict()))
        for k,b in q.items():effects.append(dict(**header,metric=k,**interval(b.to_numpy(),I)))
    tab(509,'controls',details)
    tab(509,'effects',effects)
    b=pd.DataFrame(details)
    print(b[(b.budget=='two')&(b.prior_type=='any')][['study','size','shared','observed','flat','flash','axis','shape']].round(4).to_string(index=False))
    print(b[(b.budget=='two')&(b.prior_type=='position')&b.study.isin(TAGS)][['study','size','shared','observed','flat','flash']].round(4).to_string(index=False))


if __name__=='__main__':analyze()

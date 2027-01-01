"""S740. Evaluate the sealed cross-study frame and retain whole recipients."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from frame_lock import (PANEL,N,FRAMES,EDGES,PAIRS,verify,ROOT,BASE,tab,save,name,label,
                        bci,bi,old,pairs,digest,panel_order,historical,sites)
from shared_frame import EPS,assignment
from lead_external_score import P
from lead_transfer import NATIVE
from longitudinal_score import OUT as bc_result
from common_pair import OUT as old_result,cross
from rest_compare import holm

OUT=BASE/'s740test'
UNITS=(1872,240,4200,1884)


def previous():
    def ref(k,tag):return pd.read_csv(ROOT/f'results/S{k}/{tag}.csv').iloc[0].to_dict()
    assert digest(list(old_result.glob('*.npz')))==ref(730,'seal')
    assert bi.seal(P)==ref(724,'outcome_seal')
    assert digest(list(bc_result.glob('*.npz')))==ref(734,'test_seal')
    fs=[old.path(b,NATIVE) for g in PANEL[:2]for direction in pairs(g)for a,b in direction]
    assert digest(fs)==ref(719,'cross_seal')


def read(g):
    if g=='BCIAUT':
        p=panel_order(bci.SITES,bci.EDGES)
        u=[];v=[]
        for i in bci.PEOPLE:
            with np.load(bci.file(i,1))as t:v.append(t['rank'])
            row=[]
            for j in bci.VISITS[1:]:
                with np.load(bc_result/bci.name(i,j))as t:row.append(t['hit'][28:56].mean(1))
            u.append(np.mean(row,axis=0))
        u,v=np.array([u]),np.array([v])
        full=(u*old.weights(v)).sum(2)[0]
        donor=cross(v,u)[0]
        with np.load(bc_result/'paired.npz')as t:
            np.testing.assert_allclose(t['subject'],full,rtol=0,atol=1.e-13)
            np.testing.assert_allclose(t['donor'],donor,rtol=0,atol=1.e-13)
        return u[...,p],full,donor
    metric='both_targets'if g=='BI2015a'else'command'
    with np.load(old_result/f'{g}-{metric}.npz')as d:
        full=d['personal'];donor=d['fixed_by_subject']
    if g=='BI2015a':
        z=[]
        for i in bi.STUDY:
            with np.load(bi.file(i,bi.PAIR))as a,np.load(bi.file(i,P))as t:
                p=panel_order(sites(),a['pairs'])
                z.append(t['utility'][1,1,p])
        u=np.array([z])
    else:
        v=[]
        for direction in pairs(g):
            z=[]
            for a,b in direction:
                with np.load(old.path(b,NATIVE))as t:
                    assert tuple(t['source'])==tuple(map(str,a))and t['modes'][1]=='refit'
                    p=panel_order(t['input_sites'],t['pairs'])
                    z.append(t['correct'][1,p,:,-1].mean(1))
            v.append(z)
        u=np.array(v)
    if g!='GIPSA':
        # Check remapped columns against the previously sealed common-pair sweep.
        with np.load(old_result/f'{g}-{metric}.npz')as r:
            np.testing.assert_allclose(r['common_sweep'][:,p],u[0],rtol=0,atol=1.e-12)
    return u,full,donor


def one(g,meta,primary,secondary,sweep,refs):
    u,full,donor=read(g)
    with np.load(name(g))as fee:
        source=fee['rank'];w=fee['choice']
        frame=int(fee['frame']);fixed=int(fee['constant']);internal=int(fee['within'])
        assert g not in fee['donors']and set(fee['donors'])==set(PANEL)-{g}
        np.testing.assert_array_equal(source,historical(g))
    m,n,_=w.shape
    assert n==N[PANEL.index(g)] and u.shape==w.shape
    mat=assignment(w,u)
    own=np.diagonal(mat)
    np.testing.assert_allclose(own,(w*u).sum(-1).mean(0),rtol=0,atol=1.e-13)
    y=u.mean(0)
    fixed_credit=y[:,fixed]
    delta=own-fixed_credit
    rng=np.random.default_rng(740)
    draws=99999;nul=np.empty(draws);people=np.arange(n)
    for l in range(0,draws,1024):
        k=min(1024,draws-l)
        j=rng.permuted(np.broadcast_to(people,(k,n)),axis=1)
        nul[l:l+k]=mat[people,j].mean(1)
        if not l:
            for a in [0,1,50]:
                np.testing.assert_allclose(nul[a],(w[:,j[a]]*u).sum(-1).mean(),atol=1e-13,rtol=0)
    hits=int((nul>=own.mean()-EPS).sum())
    q=np.random.default_rng(740).multinomial(n,np.ones(n)/n,20000)/n
    shuffle=(q@mat*q).sum(1)
    for j in (3,7,9):
        ids=np.repeat(people,np.rint(q[j]*n).astype(int))
        np.testing.assert_allclose(shuffle[j],mat[ids][:,ids].mean(),atol=1e-13,rtol=0)
    wins=int((delta>EPS).sum());loss=int((delta< -EPS).sum())
    p=binomtest(wins,wins+loss).pvalue if wins+loss else 1.
    info=dict(panel=g,metric='both_targets'if g=='BI2015a'else'command',people=n,units=UNITS[PANEL.index(g)])
    for key,method,baseline,pvalue,boot in [
        ('fixed','two_sided_sign',fixed_credit.mean(),p,q@delta),
        ('reassigned','permutation',mat.mean(),(1+hits)/(1+draws),q@own-shuffle)]:
        lo,hi=np.quantile(boot,[.025,.975])
        primary.append(dict(**info,contrast=key,test=method,personal=own.mean(),reference=baseline,
                         mean=own.mean()-baseline,lo=lo,hi=hi,p=pvalue))
    meta.append(dict(**info,frame=label(FRAMES[frame]),fixed=label(PAIRS[fixed]),within=label(PAIRS[internal]),
         wins=wins,losses=loss,ties=n-wins-loss,draws=draws,exceed=hits,
         permutation_mean=nul.mean(),expected=mat.mean(),self_match=w[...,fixed].mean()))
    best=int(y.mean(0).argmax())
    for tag,b in [('same_frame_fixed',y[:,internal]),('four_personal',(u*old.weights(source)).sum(-1).mean(0)),
                   ('full_personal',full),('within_study_donor',donor),('common_hindsight',y[:,best])]:
        diff=own-b
        secondary.append(dict(**info,comparison=tag,personal=own.mean(),baseline=b.mean(),
                              difference=diff.mean(),wins=(diff>EPS).sum(),losses=(diff< -EPS).sum()))
    for k,t in enumerate(PAIRS):
        sweep.append(dict(**info,contacts=label(t),available=int(k in EDGES[frame]),
                          share=w[...,k].mean(),credit=y[:,k].mean(),difference=(own-y[:,k]).mean()))
    f=OUT/(g+'.npz')
    save(f,credits=u,match=mat,personal=own,full=full,donor=donor,random=nul,
         boot_fixed=q@delta,boot_reassign=q@own-shuffle)
    refs.append(dict(panel=g,**digest([f])))


def main():
    verify();previous()
    meta=[];primary=[];extra=[];sweep=[];hashes=[]
    for g in PANEL:one(g,meta,primary,extra,sweep,hashes)
    assert len(primary)==8
    for row,p in zip(primary,holm([t['p']for t in primary])):row['holm']=p
    for group,rows in [('primary',primary),('audit',meta),('comparators',extra),('pairs',sweep),('readout',hashes)]:
        tab(740,group,rows)
    print(pd.DataFrame(primary).round(6).to_string(index=False))


if __name__=='__main__':main()

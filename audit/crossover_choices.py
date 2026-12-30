"""S645. Application readout on S639 and S644 frozen event scores.
The split-command diagnostic cannot be used for real communication.
"""
import sys
import numpy as np,pandas as pd
from rank_vote import ballot
from keyboard_join import PRED,VIEW,PLAN,join,save,ROOT,BASE,tab,digest
from keyboard_portability import design_only
from keyboard_crossover import OUT as SET1,jobs,integrity
from crossover_transfer import OUT as SET2,partition,seal as seal2,rows,SAMPLES
from openbmi_table import instruction
from unlit_score import target_map
from role_exposure import solve
from rest_compare import assess,holm
from negative_likelihood import winner

OUT=BASE/'s645choices'
READOUT=BASE/'s645readout'


def roster():
    for job in jobs():
        s,i,v=job
        yield (s,i,v,join(*job))
    for k,(p,i,v,*_)in partition().items():
        yield (p,i,v,k+'.npz')


def data(tag):
    p,i,v,k=tag
    if p in VIEW:
        a=design_only(p,k)
        with np.load(PLAN/k)as z:f=z['fold'].reshape(a.shape[:2])
        with np.load(PRED[p]/k)as z:
            s=z['scores'];credit=z['credit']
        path=SET1/k
    else:
        a=rows(k[:-4])[0]
        path=SET2/k
        with np.load(path)as z:f=z['fold']
        with np.load(SAMPLES/k)as z:s=z['scores']
        with np.load(BASE/'s621blind/keys'/k)as z:credit=z['choice'][:,1]
    with np.load(path)as z:t=z['score']
    assert t.shape==(2,2,*f.shape)
    assert s.shape==a.shape[:2]==f.shape
    np.testing.assert_allclose(winner((s[:,None,:]@a)[:,0]),credit,atol=1.e-11)
    return a,f,credit,t


def seal(write=False):
    z=digest([OUT/k for *_,k in roster()])
    assert z['files']==416
    if write:tab(645,'seal',[z])
    else:assert z==pd.read_csv(ROOT/'results/S645/seal.csv').iloc[0].to_dict()


def predict():
    integrity();seal2()
    n=0
    for job in roster():
        a,f,c,t=data(job)
        d=[ballot(g,t[:,:,j].reshape(4,-1),h)for j,(g,h)in enumerate(zip(a,f))]
        save(OUT/job[-1],full=c,**{h:np.stack([row[h]for row in d])for h in d[0]})
        n+=len(d)
    assert n==6816
    seal(True)
    print(n,'commands, all 36 candidate keys sealed')


def access(x,f,service):
    other=np.empty(len(f),dtype=int)
    for k in np.unique(f):
        training=f!=k
        held=~training
        _,r=solve(x,training,service(training))
        assert len(r)>0
        other[held]=x[held][:,r].sum(1)
    return ballot(x,other[None],f)


def counts(job,keys):
    p,i,v,k=job
    with np.load(OUT/k)as z:w=dict(z)
    if p in VIEW:
        with np.load(VIEW[p]/'scoring'/k)as z:y=z['answer']
    elif p=='Lee':y=instruction('test')
    else:y=keys[p,i,v]
    a,f,_,_=data(job)
    n=len(a)
    assert n==len(y)
    explicit=[]
    for u,h,t in zip(a,f,y):
        # The service exposes only the training part of one command.
        explicit.append(access(u,h,lambda training:u[training,t]))
    ind=np.arange(n)
    m=w['pairs'][ind,y]
    credit=w['credit'][ind,:,y].reshape(n,2,2)
    twice=w['excess'][ind,:,y].reshape(n,2,2)+m[:,None,None]
    oracle=np.stack([q['credit'][0]for q in explicit])
    oracle2=np.stack([q['excess'][0]for q in explicit])[ind,y]+m
    assert np.array_equal(m,np.stack([q['pairs']for q in explicit])[ind,y])
    votes=w['winners'].reshape(n,2,2,36)
    same=(votes[:,:,0]==votes[:,:,1]).all(-1)
    delta=credit[:,:,0]-credit[:,:,1]
    assert (delta[same]==0).all()
    return dict(panel=p,person=i,visit=v,commands=n,pairs=m.sum(),no_pairs=(m==0).sum(),
        full=w['full'][ind,y].sum(),rule=oracle[ind,y].sum(),twice_rule=oracle2.sum(),
        own=credit[:,:,0].sum()/2,donor=credit[:,:,1].sum()/2,twice_own=twice[:,:,0].sum()/2,
        twice_donor=twice[:,:,1].sum()/2,sets_changed=int((~same).sum()),
        corrected=np.maximum(delta,0.).sum()/2,damaged=np.maximum(-delta,0.).sum()/2,
        changed_credit=int((delta!=0).sum()),change_sessions=2*n,
        ties_own=int((votes[:,:,0].sum(-1)>1).sum()),ties_donor=int((votes[:,:,1].sum(-1)>1).sum()))


def readout():
    seal()
    keys=target_map()
    df=pd.DataFrame([counts(job,keys)for job in roster()])
    assert df.commands.sum()==6816
    READOUT.mkdir(exist_ok=True)
    df.to_csv(READOUT/'visit.csv',index=False)
    x=df.groupby(['panel','person'],as_index=False).sum(numeric_only=True)
    for m in ['own','donor','rule']:
        x['auc_'+m]=x['twice_'+m]/(2*x.pairs)
    for m in ['own','donor','rule','full']:x[m]=x[m]/x.commands
    x['instability']=x.sets_changed/x.change_sessions
    x['changed_hit']=x.changed_credit/x.change_sessions
    x['difference']=x.own-x.donor
    np.testing.assert_allclose(x.difference,(x.corrected-x.damaged)/x.commands,atol=1.e-12)
    x.to_csv(READOUT/'person.csv',index=False)
    ref1=pd.read_csv(ROOT/'results/S639/primary.csv').set_index('study')
    ref2=pd.read_csv(ROOT/'results/S644/levels.csv').query('direction=="both"').set_index('panel')
    ref3=pd.read_csv(ROOT/'results/S640/calibration.csv').query('type=="observed"').set_index('panel')
    units={tag:a for tag,a in x.groupby('panel')}
    web=['cb','comb','rc']
    b=x[x.panel.isin(web)]
    assert (b.groupby('person').size()==3).all()
    q=b.groupby('person').mean(numeric_only=True)
    q.changed_credit=b.groupby('person').changed_credit.sum()
    units['ds005028']=q
    tests=[];rows_out=[]
    audit=[]
    for p,g in units.items():
        base=ref1.loc[p]if p in VIEW else ref2.loc[p]
        np.testing.assert_allclose([g.auc_own.mean(),g.auc_donor.mean()],
                    [base.sibling,base.independent],rtol=0,atol=1.e-11)
        rule=ref3.loc[p,'auc_optimal_rule']if p in VIEW else 1.
        np.testing.assert_allclose(g.auc_rule.mean(),rule,rtol=0,atol=1.e-11)
        if p!='ds005028':
            if p in VIEW:
                t=623 if p=='eye'else 624
                r=pd.read_csv(ROOT/f'results/S{t}/{p}_invariance.csv')
                expect=r[(r.group=='held')&(r.phase=='first')].accuracy.item()
            else:
                r=pd.read_csv(ROOT/'results/S621/levels.csv')
                expect=r[(r.panel==p)&(r['head']=='local')].choice.item()
            np.testing.assert_allclose(g.full.mean(),expect,rtol=0,atol=1.e-11)
        d=df[df.panel.isin(web)]if p=='ds005028'else df[df.panel==p]
        extra=d['commands pairs no_pairs corrected damaged sets_changed changed_credit change_sessions ties_own ties_donor'.split()].sum()
        audit.append(dict(panel=p,**extra.to_dict(),people_changed=int((g.changed_credit>0).sum())))
        r=dict(panel=p,commands=extra.commands,**g[['auc_own','auc_donor','auc_rule','own','donor','rule','full','instability','changed_hit']].mean().to_dict(),
            **assess(g.difference.values,645))
        rows_out.append(r)
        if p not in web:tests.append(r)
    assert len(tests)==4
    for r,pv in zip(tests,holm([r['p_sign']for r in tests])):r['holm']=pv
    tab(645,'primary',tests)
    tab(645,'levels',rows_out)
    tab(645,'changes',audit)
    print(pd.DataFrame(tests)[['panel','n','own','donor','rule','full','mean','lo','hi','better','worse','tied','holm']].round(6).to_string(index=False))


if __name__=='__main__':
    {'predict':predict,'score':readout}[sys.argv[1]]()

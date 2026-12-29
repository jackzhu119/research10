"""S625. Three input controls and donor role transport. A single pilot reference.
This diagnostic measures access to a shared script, not spontaneous communication.
"""
import sys,numpy as np,pandas as pd
from keyboard_predict import (DIR,BASE,ROOT,STUDY,PILOT,GRID,PRED,join,material,read,inventory,
                               people,visitmap,digest,save,tab)
from rest_compare import assess

DEST=BASE/'s625pred'
TABLE=BASE/'s625out'


def donor(s,extended):
    """Role, design and key from pilot only, identified by command index."""
    source=DIR[s]
    layouts=[];answers=[]
    for v in ([1]if s=='eye'else [8,9,10,11]):
        k=join(s,PILOT[s],v)
        q=material(source,k)
        z=read(source/'scoring'/k)
        y=z['answer'];a=q['design'][~q['train']]
        if extended:
            assert s=='eye'and len(q['calibration'])==20
            a=q['design'];y=np.r_[q['calibration'],y]
        layouts.append(a);answers.append(y)
    a=np.concatenate(layouts);y=np.concatenate(answers)
    role=a[np.arange(len(a)),:,y]
    assert len(a)==(28 if s=='won'else 50 if extended else 30)
    return a,y,role


def index(s,stage,q,v):
    u=q['trial'][~q['train']].astype(int)
    if s=='eye':return u-(21 if stage=='first'else 1)
    return (v-8)*7+u-1


def credit(p):
    greatest=p.max(-1,keepdims=True)
    z=(p>=greatest-1.e-10)
    return z/z.sum(-1,keepdims=True)


def assign(trial,recipient,base,donor_triple):
    a,target,r=donor_triple
    assert np.all((trial>=0)&(trial<len(a)))
    n=len(recipient);mode=np.arange(36)
    option=target[trial];old=r[trial]
    pos=(mode[None,:]==option[:,None]).astype(float)
    # This marginal score represents observed frequencies and chooses their mode(s).
    marginal=np.broadcast_to(np.bincount(target,minlength=36)/len(target),(n,36))
    average=np.broadcast_to(r.mean(0),(n,r.shape[1]))
    ranks=credit(np.einsum('ne,nek->nk',average,recipient.astype(float)))
    script=credit(np.einsum('ne,nek->nk',old.astype(float),recipient))
    pos_tie=base.copy()
    hit=base[np.arange(n),option]>0
    pos_tie[hit]=pos[hit]
    assert not ((pos_tie>0)&(base<=0)).any()
    levels=dict(order=pos,eeg=base,joint=pos_tie,mode=credit(marginal),
                role_at_position=script,mean_role=ranks)
    return dict(trial=trial,matched_layout=(a[trial]==recipient).all((1,2)),old_role=old,
                **levels)


def predict(s):
    ref=donor(s,False)
    more=donor(s,True)if s=='eye'else None
    targets=visitmap(s)
    for i,vs in targets.items():
        if i==PILOT[s]:continue
        for v in vs:
            if s=='won'and v<8:continue
            k=join(s,i,v)
            q=material(DIR[s],k)
            o=read(PRED[s]/k)
            phase='later'if s=='eye'and v!=1 else'first'
            board=q['design'][~q['train']]
            record=assign(index(s,phase,q,v),board,o['credit'],more if phase=='later'else ref)
            save(DEST/k,**record)


def files(s):
    return [join(s,i,v)for i,vs in visitmap(s).items()if i!=PILOT[s]for v in vs if s=='eye'or v>=8]


def seal(write=False):
    v=[dict(study=s,**digest([DEST/k for k in files(s)]))for s in PILOT]
    if write:tab(625,'seal',v)
    else:assert v==pd.read_csv(ROOT/'results/S625/seal.csv').to_dict(orient='records')


def permute(s,phase,a):
    """Use one common reference script permutation per draw, never independent letters."""
    rng=np.random.default_rng(625)
    board,ref,_=donor(s,phase=='later')
    width=len(ref)
    # The row weights average over visits within participants.
    d=pd.crosstab(a.trial,a.target,values=a.weight,aggfunc='sum').fillna(0)
    d=d.reindex(index=np.arange(width),columns=np.arange(36),fill_value=0).to_numpy()
    d/=d.sum()
    obs=d[np.arange(width),ref].sum()
    draws=rng.permuted(np.broadcast_to(ref,(10000,len(ref))),axis=1)
    null=d[np.arange(width),draws].sum(1)
    return dict(study=s,phase=phase,positions=width,participants=a.i.nunique(),distinct=len(set(ref)),
                observed=obs,expected=null.mean(),null_sd=null.std(),draws=len(null),
                exceed=int((null>=obs-1.e-12).sum()),p_alignment=(1+(null>=obs-1.e-12).sum())/(1+len(null)))


def score():
    seal()
    rows=[];perms=[];levels=[];effects=[]
    methods=['eeg','order','joint','mode','role_at_position','mean_role']
    for s in PILOT:
        inventory(s)
        for k in files(s):
            i,v=map(int,k[:-4].split('_')[1:])
            p=read(DEST/k)
            a=material(DIR[s],k)
            out=read(DIR[s]/'scoring'/k)
            y=out['answer']
            idx=np.arange(len(y))
            role=a['design'][~a['train']][idx,:,y]
            common=dict(study=s,phase='later'if s=='eye'and v!=1 else 'first',i=i,v=v,
                       trial=p['trial'],target=y,layout=p['matched_layout'],
                       same_role=(role==p['old_role']).all(1),same_slots=(role==p['old_role']).mean(1))
            frame=pd.DataFrame(common)
            for h in methods:
                frame[h]=p[h][idx,y]
                frame[h+'_tie']=(p[h]>0).sum(1)>1
            rows.append(frame)
    b=pd.concat(rows,ignore_index=True)
    TABLE.mkdir(exist_ok=True)
    b.to_csv(TABLE/'controls.csv',index=False)
    for (s,phase),q in b.groupby(['study','phase']):
        a=q.copy()
        a['weight']=1/(a.groupby(['i','v']).i.transform('size')*a.groupby('i').v.transform('nunique'))
        perm=permute(s,phase,a)
        perms.append(perm)
        unit=a.groupby(['i','v']).mean(numeric_only=True).groupby('i').mean()
        np.testing.assert_allclose(perm['observed'],unit.order.mean())
        info=dict(study=s,phase=phase,persons=len(unit),commands=len(a),n_letters=a.target.nunique(),
                  identical_layouts=int(a.layout.sum()),identical_roles=int(a.same_role.sum()))
        for h in methods:
            levels.append(dict(**info,method=h,mean=unit[h].mean(),total_credit=a[h].sum(),
                               ties=a[h+'_tie'].sum()))
        for l,r in [('order','mode'),('order','eeg'),('joint','eeg'),('joint','mode'),
                    ('role_at_position','mean_role')]:
            effects.append(dict(**info,method=l,reference=r,**assess((unit[l]-unit[r]).values,625),
                           improved=int((a[l]>a[r]).sum()),damaged=int((a[l]<a[r]).sum())))
    tab(625,'levels',levels);tab(625,'effects',effects);tab(625,'permutation',perms)
    print(pd.DataFrame(levels).pivot_table(index=['study','phase'],columns='method',values='mean').round(5).to_string())


if __name__=='__main__':
    for p in sys.argv[1:]:
        if p=='seal':seal(True)
        elif p=='score':score()
        else:predict(p)

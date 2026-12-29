"""S599. Score the locked 36-way outputs separately from conditional tests."""
import numpy as np
import pandas as pd
from alias_forecast import OUT,MODES,seal,equal
from neighbor_votes import half
from guard_score import fits,truths,data,TAGS,BASE,ROOT,tab,assess,holm

READ=BASE/'s599score'


def coverage(q,z,y):
    a=z['layout'];aux=z['aux'];inform=z['inform']
    n,e,_=a.shape
    i=np.arange(n)
    # Check all alternatives conditional on equality of the observed target columns.
    paired=(a[i,:,y,None]==a).cumprod(1).astype(bool)
    paired[i,:,y]=False
    dif=aux[i,:,y,None]-aux
    nalt=paired.sum(2)
    available=nalt>0
    usable=inform[i,:,y]
    assert (usable<=nalt).all()
    raw=(half(dif)*paired).sum(2)
    u=np.where(available,raw/np.maximum(1,nalt),.5)
    assert (u[usable==0]==.5).all()
    return dict(panel=q.panel,head=q.head,person=q.person,commands=n,prefixes=n*e,
        ambiguous=available.sum(),informative=(usable>0).sum(),candidate_comparisons=nalt.sum(),
        identifiable_comparisons=usable.sum(),probability=u.mean(),
        excess_over_half=(u-.5).sum())


def compute(q,z,y):
    a=z['layout'][0]
    assert (z['layout']==a).all()
    m=equal(a)
    assert m.sum()==54 and m.sum(1).max()==2
    ordinary=z['baseline']
    i=np.arange(len(y))
    ties=m[y].sum(1)>1
    another=m[y].copy();another[i,y]=False
    alternate=another.argmax(1)
    shared=ordinary[i,y]
    supports=shared==.5
    assert np.array_equal(supports,(shared>0)&ties)
    win=(ordinary>0).sum(1)>1
    assert set(shared)<={0.,.5,1.}
    x,h=np.triu_indices(len(y),1)
    valid=(y[x]!=y[h])&m[y[x],y[h]]
    x=x[valid];h=h[valid]
    # Endpoint 2 never conditions on whether the correct group won.
    assert len(x)==4 and set(y[x])|set(y[h])=={7,12,15,19}
    order=y[x]<y[h]
    left=np.where(order,x,h);right=np.where(order,h,x)
    rows=[];pairs=[]
    for j,k in enumerate(MODES):
        e=z['evidence'][:,j];p=z['output'][:,j]
        hit=p[i,y]
        gain=hit-shared
        assert not np.any(gain[~supports])
        signed=e[i,y]-e[i,alternate]
        change=signed[left]+signed[right]
        np.testing.assert_allclose(change,(e[left,y[left]]-e[left,y[right]])-
                          (e[right,y[left]]-e[right,y[right]]),atol=1.e-10)
        swap=half(change)
        if k=='prior':np.testing.assert_allclose(swap,.5)
        item=dict(head=q.head,person=q.person,visit=q.visit,method=k)
        for u,v in [(7,12),(15,19)]:
            active=(y[left]==u)&(y[right]==v)
            assert active.any()
            balanced=.5*(half(signed[y==u]).mean()+half(signed[y==v]).mean())
            pairs.append(dict(**item,letters=chr(65+u)+chr(65+v),pairs=active.sum(),
                        reciprocal=swap[active].mean(),balanced=balanced))
        rows.append(dict(**item,n=len(y),any_winning_tie=win.sum(),aliased_truth=ties.sum(),
            correct_winning_tie=supports.sum(),EEG=shared.mean(),resolved=hit.mean(),
            net=gain.mean(),repair=gain.clip(min=0).sum(),damage=(-gain).clip(min=0).sum(),
            won=int((gain>0).sum()),lost=int((gain<0).sum()),
            max_possible_gain=.5*supports.mean(),pairs=len(x),reciprocal=swap.mean(),
            oracle_class=half(signed[ties]).mean()))
    return rows,pairs


def summarize(d,p,c):
    out=[];part=[]
    for (head,method),g in d.groupby(['head','method']):
        info=dict(head=head,method=method,people=g.person.nunique(),commands=g.n.sum())
        sums={k:g[k].sum()for k in ['any_winning_tie','aliased_truth','correct_winning_tie','repair',
                                   'damage','won','lost','pairs']}
        means={k:g[k].mean()for k in ['EEG','resolved','max_possible_gain','oracle_class','reciprocal']}
        o=pd.read_csv(ROOT/'results/S585/commands.csv')
        ref=o[(o['head']==head)&(o.model=='personal')&(o.seq==1)].EEG.item()
        np.testing.assert_allclose(means['EEG'],ref,atol=1.e-11)
        assert abs(sums['repair']-sums['damage']-g.net.sum()*36)<1.e-10
        out.append(dict(**info,**sums,**means,net=g.net.mean()))
        for visit,z in [(0,g),*g.groupby('visit')]:
            for label,b in [('net',0.),('reciprocal',.5)]:
                effects=assess(z.groupby('person')[label].mean()-b,599)
                main=visit==0 and head=='shrink32'and method=='guard'
                part.append(dict(**info,endpoint=label,visit_panel=visit,n_used=z.n.sum(),
                     primary=int(main),null=b,**effects))
    t=pd.DataFrame(part)
    ix=t.primary==1
    assert ix.sum()==2
    t.loc[ix,'p_holm']=holm(t.loc[ix,'p_sign'])
    tab(599,'decisions',out);tab(599,'effects',t)
    u=[]
    for (h,m,l),g in p.groupby(['head','method','letters']):
        for k in ['balanced','reciprocal']:
            u.append(dict(head=h,method=m,alternatives=l,type=k,pairs=g.pairs.sum(),
                probability=g[k].mean(),**assess(g.groupby('person')[k].mean()-.5,599)))
    tab(599,'reversal',u)
    r=[]
    for (k,h),g in c.groupby(['panel','head']):
        sums={a:g[a].sum()for a in ['commands','prefixes','ambiguous','informative',
                                   'candidate_comparisons','identifiable_comparisons']}
        r.append(dict(panel=k,head=h,**sums,
            probability=g.probability.mean(),supported=.5+g.excess_over_half.sum()/g.informative.sum(),
            **assess(g.groupby('person').probability.mean()-.5,599)))
    tab(599,'prefixes',r)
    print(pd.DataFrame(out)[['head','method','correct_winning_tie','EEG','resolved','repair',
                            'damage','reciprocal']].round(5).to_string(index=False))
    print(t[ix][['endpoint','mean','lo','hi','better','worse','p_holm']].to_string(index=False))
    print(pd.DataFrame(r)[['panel','head','probability','supported','better','worse']].round(5).to_string(index=False))


def run():
    assert seal()==pd.read_csv(ROOT/'results/S599/seal.csv').iloc[0].to_dict()
    d={(tag,int(a.person),int(a.prompt),0):a.label for tag in TAGS for a in data(tag)}
    rows=[];pairs=[];prefix=[]
    for q in fits().itertuples():
        if q.panel not in ['Lee',*TAGS]or q.branch!='native':continue
        y=truths(q,d)
        with np.load(OUT/(q.key+'.npz'))as x:z=dict(x)
        prefix.append(coverage(q,z,y))
        if q.panel=='Lee':
            r,p=compute(q,z,y)
            rows.extend(r);pairs.extend(p)
    READ.mkdir(exist_ok=True)
    frames=[pd.DataFrame(x)for x in [rows,pairs,prefix]]
    for k,x in zip(['credits','matched','prefix'],frames):x.to_csv(READ/(k+'.csv'),index=False)
    summarize(*frames)


if __name__=='__main__':run()

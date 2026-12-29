"""S601. Join conditional diagnostics with actual answers after forecast seal."""
from itertools import combinations
import numpy as np
import pandas as pd
from unlit_forecast import signature,OUT,BASE,ROOT,DATA,AUDIT,tab
from unlit_windows import I,J
from openbmi_table import instruction
from neighbor_votes import half
from rest_compare import assess,holm

READ=BASE/'s601score'


def target_map():
    df=pd.read_csv(AUDIT/'files.csv')
    out={}
    for f in df[df.phase=='copy'].itertuples():
        with np.load(DATA/'design'/(f.key+'.npz'))as q:out[(f.condition,f.person,f.prompt)]=q['cue']
    return out


def check(pack,target,fs):
    t=pack['tick'];a=pack['table']
    # Test every actual option separately, not just the selected contrasts.
    for u,mask,label,kept in zip(t,a,target,pack['side']|pack['far']):
        at=u[mask[:,label]]
        used=u[kept[:,label]]
        end=used+(fs+3)//4
        assert ((end[:,None]<=at)|(used[:,None]>=at+(3*fs+4)//5)).all()


def score(pack,y):
    n=len(y)
    valid=pack['number'].min(2)>0
    if not bool(pack['active']):valid[:]=False
    m=pack['margin']
    np.testing.assert_equal(m[~valid],0.)
    u=np.zeros((n,36,36))
    u[:,I,J]=m;u[:,J,I]=-m
    s=np.zeros_like(u,bool);s[:,I,J]=valid;s[:,J,I]=valid
    rows=np.arange(n)
    free=~np.eye(36,dtype=bool)[y]
    selected=s[rows,y][free].reshape(n,35)
    margin=u[rows,y][free].reshape(n,35)
    assert not margin[~selected].any()
    decision=half(margin)
    return dict(commands=n,queries=n*35,compared=selected.sum(),
                covered=selected.any(1).sum(),person_sum=decision.sum(),hits=decision[selected].sum(),
                supported_ties=(decision[selected]==.5).sum(),probability=decision.mean())


def matched(pack,y):
    a=pack['table'];clock=pack['tick']
    b=pack['side'];d=pack['far'];z=pack['scores']
    order=clock.argsort(1).argsort(1)
    for j,k in combinations(range(len(y)),2):
        p,q=y[j],y[k]
        if p==q:continue
        subset=(a[j]==a[k]).all(1)&(order[j]==order[k])
        forward=subset&b[j,:,p]&d[j,:,q]&b[k,:,p]&d[k,:,q]
        backward=subset&b[j,:,q]&d[j,:,p]&b[k,:,q]&d[k,:,p]
        if not forward.any()or not backward.any()or not bool(pack['active']):
            yield dict(j=j,k=k,p=p,q=q,eligible=0,n=0,probability=np.nan)
        else:
            diff=z[j]-z[k]
            delta=diff[forward,None]-diff[None,backward]
            yield dict(j=j,k=k,p=p,q=q,eligible=1,n=delta.size,probability=half(delta).mean())


def tables(est,pairs):
    stats=[];controls=[]
    for panel,g in est.groupby('panel'):
        x=g.groupby('person').probability.mean()-.5
        q=g.queries.sum()
        h=g.compared.sum()
        assert q==35*g.commands.sum()
        np.testing.assert_allclose(x.mean(),(g.hits.sum()-.5*h)/q,atol=1.e-14)
        stats.append(dict(panel=panel,files=len(g),commands=g.commands.sum(),covered=g.covered.sum(),
                queries=q,compared=h,abstained=q-h,coverage=h/q,supported_ties=g.supported_ties.sum(),
                supported=g.hits.sum()/h if h else np.nan,probability=.5+x.mean(),**assess(x,601)))
        allrows=pairs[pairs.panel==panel]
        u=allrows[allrows.eligible==1]
        pr=u.groupby('person').probability.mean()-.5
        t=assess(pr,601)if len(pr)else dict(n=0,p_sign=1.)
        controls.append(dict(panel=panel,people=g.person.nunique(),available=len(allrows),
               pairs=len(u),tetrads=u.n.sum(),targets=len(set(u.p)|set(u.q)),probability=.5+pr.mean(),**t))
    for name,rows in [('queries',stats),('matched',controls)]:
        t=pd.DataFrame(rows);assert len(t)==4
        t['p_holm']=holm(t.p_sign)
        tab(601,name,t)
        print(t.round(6).to_string(index=False))


def run():
    assert signature()==pd.read_csv(ROOT/'results/S601/seal.csv').iloc[0].to_dict()
    keys=target_map()
    rec=[];pairs=[]
    for q in pd.read_csv(OUT/'fits.csv').itertuples():
        y=instruction('test')if q.panel=='Lee'else keys[q.panel,q.person,q.visit]
        with np.load(OUT/'packs'/(q.key+'.npz'))as f:pack=dict(f)
        check(pack,y,1000 if q.panel=='Lee'else 256)
        header=dict(panel=q.panel,person=q.person,visit=q.visit,active=q.eligible)
        rec.append(dict(**header,**score(pack,y)))
        pairs.extend(dict(**header,**r)for r in matched(pack,y))
    READ.mkdir(exist_ok=True)
    est=pd.DataFrame(rec);t=pd.DataFrame(pairs)
    assert len(t)==64023
    est.to_csv(READ/'paired.csv',index=False)
    t.to_csv(READ/'crossed.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    tables(est,t)


if __name__=='__main__':run()

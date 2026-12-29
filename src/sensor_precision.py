"""S594. Fixed 5-fold mean score replay with the same labels and quiet state."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from independent_edf import AUD,RESULT,BASE,ROOT,ARMS,digest,tab
from rest_compare import VIEWS,CHECK,assess,true_metrics,holm

OUTPUT=BASE/'s594out'
FIELDS=['flip','mae','ba','lower','accuracy']


def collect():
    names=[f'dreyer-{p:02}'for p in range(1,88)]
    seal=sha256(''.join(digest(RESULT/(k+'.npz'))for k in names).encode()).hexdigest()
    assert seal==pd.read_csv(ROOT/'results/S594/proof.csv').assessment.item()
    data=[];dist=[]
    for p,k in enumerate(names,1):
        f=VIEWS/'labels'/(k+'.npz')
        assert digest(f)==json.loads((CHECK/(k+'.json')).read_bytes())['truth']
        with np.load(f)as z:y=z['y'].astype(int)
        r=pd.read_csv(AUD/(k+'.csv'))
        assert r.n.sum()==len(y)
        with np.load(RESULT/(k+'.npz'))as z:
            for h in ('intact','full'):
                b=z[h];assert b.shape==(len(ARMS),len(y))
                baseline=b[0]
                pred=baseline>0
                err=np.abs(b-baseline)
                flag=(b>0)!=pred
                truth=true_metrics(y,b,baseline)
                for j,variant in enumerate(ARMS):
                    nx=int((flag[j]&(pred==y)).sum())
                    news=int((flag[j]&(pred!=y)).sum())
                    assert nx+news==flag[j].sum()
                    data.append(dict(person=p,head=h,version=variant,n=len(y),
                        changed=int(flag[j].sum()),fixed=news,broken=nx,
                        flip=flag[j].mean(),mae=err[j].mean(),
                        **{m:truth[m][j]for m in ('ba','accuracy','lower')}))
                left=0
                for g in r.itertuples():
                    sl=slice(left,left+g.n);left+=g.n
                    hit=flag[1,sl];rebuilt=flag[-1,sl]
                    dist.append(dict(person=p,head=h,run=g.run,step=g.step,own=g.step_independent,
                         external=g.extreme_out,queries=g.n,
                         repaired=(hit&~rebuilt).sum(),residual=(hit&rebuilt).sum(),
                         new=(rebuilt&~hit).sum(),match=(~rebuilt&~hit).sum(),
                         initial=err[1,sl].mean(),revised=err[-1,sl].mean()))
    OUTPUT.mkdir(exist_ok=True)
    d=pd.DataFrame(data);w=pd.DataFrame(dist)
    d.to_csv(OUTPUT/'subject.csv',index=False)
    w.to_csv(OUTPUT/'run.csv',index=False)
    return d,w


def run():
    d,w=collect();a=[];c=[];f=[]
    for group,members in [('remainder',[p for p in range(2,88)if p not in [76,77,78]]),
                           ('all',list(range(1,88))),('technical',[1,76,77,78])]:
        if group=='remainder':assert len(members)==83
        for h,g in d[d.person.isin(members)].groupby('head'):
            rows={k:v.set_index('person').sort_index()for k,v in g.groupby('version')}
            base=dict(group=group,head=h)
            for k,v in rows.items():
                assert list(v.index)==members
                a.append(dict(**base,version=k,people=len(v),events=v.n.sum(),
                    any_changed=(v.changed>0).sum(),changes=v.changed.sum(),
                    repaired=v.fixed.sum(),spoiled=v.broken.sum(),
                    **{m:v[m].mean()for m in FIELDS}))
            for method,control in [('separate_nearest','public'),
                 ('separate_nearest','shared_nearest'),('separate_nearest','separate_trunc'),
                 ('shared_nearest','public'),('separate_trunc','public'),('public','native'),
                 ('separate_nearest','native')]:
                for m in ('mae','flip','ba','lower'):
                    sign=-1 if m in ('mae','flip')else 1
                    diff=sign*(rows[method][m]-rows[control][m])
                    c.append(dict(**base,method=method,control=control,metric=m,
                            **assess(diff.to_numpy(),594)))
            z=w[(w['head']==h)&w.person.isin(members)]
            assert np.all(z.queries==z.repaired+z.residual+z.new+z.match)
            f.append(dict(**base,events=int(z.queries.sum()),runs=len(z),external=z.external.sum(),
               recovered=z.repaired.sum(),residual=z.residual.sum(),created=z.new.sum(),
               match=z.match.sum(),people=len(members)))
    x=pd.DataFrame(c);y=pd.DataFrame(a)
    ix=(x['head']=='intact')&(x.group=='remainder')&x.metric.isin(['mae','flip'])&(
        x.method=='separate_nearest')&(x.control=='public')
    assert ix.sum()==2
    x.loc[ix,'holm']=holm(x.loc[ix,'p_sign'])
    tab(594,'levels',y);tab(594,'improvements',x);tab(594,'counts',f)
    print(y[(y['head']=='intact')&(y.group!='technical')].round(6).to_string(index=False))
    print(x[(x['head']=='intact')&(x.group=='remainder')&(x.method=='separate_nearest')&
      (x.control.isin(['public','shared_nearest']))].round(8).to_string(index=False))


if __name__=='__main__':run()

"""S409. Audit the centered candidate covariance transport without consulting test scores to construct it."""
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from first_order import BASE,LCD,ROOT,tab
from schedule_transport import OUT
from appliance_eeg import idx,interval
from held_appliance import pool

DERIVED=BASE/'s409derived'


def collect(name):
    DERIVED.mkdir(exist_ok=True)
    frames,people,y,_=pool(name)
    k=frames[0].k
    fields=['rank','dimension','minimum','maximum','condition','residual','w2_per_dim','change_real','change_clock','energy_ratio','valid']
    measured=[];answers=[];data={}
    for j,f in enumerate(frames):
        with np.load(OUT/f.g/(f.stream+'.npz'))as a:
            assert a['person']==f.person and a['index']==j and a['k']==k and a['cue']==y[j]
            dest=dict(first=int(a['first']),last=int(a['last']),cue=y[j])
            assert dest['first']==f.digits[0]-1 and dest['last']==f.digits[-1]-1
            row=dict(g=f.g,person=people[j],number=j,**{c:float(a[c])if c in a else np.nan for c in fields})
            measured.append(row)
            record=dict(g=f.g,person=people[j],number=j,valid=row['valid'])
            for key in a.files:
                if '__'not in key:continue
                view,head=key.split('__')
                if head=='X':
                    if view not in ('real_after','clock_after'):continue
                    if view not in data:data[view]=np.full((len(y),*a[key].shape),np.nan)
                    data[view][j]=a[key]
                    continue
                u=a[key]
                assert np.isclose(u.sum(),1)and np.all(u>=0)
                for endpoint,i in dest.items():
                    record[key+'__'+endpoint]=u[i]
            answers.append(record)
    m=pd.DataFrame(measured);h=pd.DataFrame(answers)
    for tag,d in [('geometry',m),('hits',h)]:d.to_csv(DERIVED/(name+'_'+tag+'.csv'),index=False)
    v=m.valid.to_numpy(bool)
    assert (v==(m['rank']==m.dimension)).all()
    for view,x in data.items():
        assert np.array_equal(np.isfinite(x).all((1,2)),v)
        np.savez_compressed(DERIVED/(name+'_'+view.split('_')[0]+'.npz'),X=x,valid=v)
    print(name,'paired',int(v.sum()),len(v),'rank',m['rank'].min(),'max residual',m.residual.max(),flush=True)
    print(h[h.valid==1].groupby('person')[[c for c in h if c.endswith('__first__first') or c.endswith('__linear__cue')]].mean().mean().round(5).to_string(),flush=True)

def summary():
    def read(tag):return pd.concat([pd.read_csv(DERIVED/(name+'_'+tag+'.csv'))for name in ('LCD','BS')],ignore_index=True)
    m=read('geometry');h=read('hits')
    previous=pd.read_csv(ROOT/'results/S390/transfer.csv')
    linear=pd.read_csv(ROOT/'results/S378/commands.csv')
    coverage=[];results=[];deltas=[];checks=[]
    for group in [*LCD,'LCD','BS']:
        sub=m.g.isin(LCD)if group=='LCD'else m.g==group
        z=m[sub]
        v=h[sub].copy()
        assert len(v)==len(z)and np.array_equal(v.person,z.person)
        base=dict(g=group,blocks=len(v),people=v.person.nunique(),used=int(z.valid.sum()),singular=int((z.valid==0).sum()))
        for c in z.columns[3:]:
            a=z[c].dropna()
            if len(a):
                coverage.append(dict(**base,field=c,observed=len(a),min=a.min(),p05=a.quantile(.05),median=a.median(),p95=a.quantile(.95),max=a.max()))
        pre=v.groupby('person').mean(numeric_only=True)
        first=previous.query("g==@group and view=='real' and endpoint=='first' and shift==0").estimate.item()
        cross={'first':(pre.real_before__first__first.mean(),first)}
        if group!='BS':
            base_value=linear.query("g==@group and passes==10 and model=='eeg_raw'").estimate.item()
            cross['linear']=(pre.real_before__linear__cue.mean(),base_value)
        for key,(a,b) in cross.items():checks.append(dict(g=group,measure=key,observed=a,reference=b,delta=a-b))
        v=v[v.valid==1]
        if v.empty:continue
        pooled=v.groupby(['g','person']).mean(numeric_only=True).dropna(axis=1,how='all')
        ii=idx(group,pooled.index.get_level_values('g'),seed=409)
        for c in pooled:
            if '__'not in c:continue
            tag,head,end=c.split('__')
            if pooled[c].isna().any():raise ValueError(c)
            meta=dict(**base,eligible_people=len(pooled),view=tag,observer=head,endpoint=end)
            results.append(dict(**meta,micro=v[c].mean(),**interval(pooled[c].to_numpy(),ii)))
            refs={'real_after':['real_before'],'clock_after':['clock_before','disjoint_before','wrong_after'],
                'colored_after':['colored_before'],'clock_before':['disjoint_before'],'wrong_after':['clock_before']}
            for ref in refs.get(tag,[]):
                diff=pooled[c]-pooled['__'.join((ref,head,end))]
                deltas.append(dict(**meta,reference=ref,**interval(diff.to_numpy(),ii)))
    for tag,d in [('geometry',coverage),('endpoints',results),('effects',deltas),('parity',checks)]:tab(409,tag,d)
    print(pd.DataFrame(checks).to_string(index=False))
    assert max(abs(u['delta'])for u in checks if u['measure']=='first')<1e-9


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='summary':summary()
        else:collect(arg)

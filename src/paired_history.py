"""S100. History sensitivity of the released Kim pre/post contrasts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from practice_clock import trials
from kim_intervals import lookup,read
from stats_common import holm

ID=['person','visit','axis']
MASKS=['all','common_history','after25','after50','after52']
METRICS=['pvc','balanced_pvc','hits','validity']

def paired(t):
    t=t.copy()
    pos=ID+['trial']
    assert not t.duplicated(pos+['part']).any()
    assert set(t.part)=={1,2} and t.groupby(pos).part.size().eq(2).all()
    common=~t.groupby(pos).prehistory.transform('any')
    if not t.loc[t.trial.gt(52)].prehistory.eq(False).all():raise ValueError('recorded history exceeds S99')
    out=[]
    for mask,sel in zip(MASKS,[t.trial.ge(1),common,t.trial.gt(25),t.trial.gt(50),t.trial.gt(52)],strict=True):
        q=t[sel]
        groups=ID+['part']
        z=q.groupby(groups).agg(selected=('trial','size'),hits=('correct','sum'),valid=('resolved','sum'))
        p=q.groupby(groups+['cue']).agg(correct=('correct','sum'),valid=('resolved','sum'))
        z['pvc']=100*z.hits/z.valid.replace(0,np.nan)
        z['balanced_pvc']=(100*p.correct/p.valid.replace(0,np.nan)).unstack('cue').reindex(columns=[1,2]).mean(1,skipna=False)
        z['hits']=100*z.hits/z.selected;z['validity']=100*z.valid/z.selected
        z=z.unstack('part')
        np.testing.assert_array_equal(z['selected',1],z['selected',2])
        w=z.xs(2,level='part',axis=1)-z.xs(1,level='part',axis=1)
        w['mask']=mask;w['slots']=z['selected',1];w['valid']=z.valid.sum(1)
        out.append(w.reset_index())
    return pd.concat(out,ignore_index=True)

def compare(x,y=None):
    x=np.array(x,float);x=x[np.isfinite(x)]
    independent=y is not None
    y=np.asarray(y,float) if independent else np.zeros(2)
    y=y[np.isfinite(y)]
    assert min(len(x),len(y))>1
    rng=np.random.default_rng(10012026)
    sample=lambda v:rng.choice(v,(20000,len(v))).mean(1)
    delta=sample(x)-sample(y)
    l,h=np.percentile(delta,[2.5,97.5])
    return dict(n_a=len(x),n_b=len(y) if independent else 0,estimate=x.mean()-y.mean(),lo=l,hi=h)

def groups(z,v,source):
    if source=='agreed':z=z[z.sheet==z.group]
    z=z.copy();a=z['group' if source=='file' else 'sheet']
    z['arm']=np.where(a=='CM','CM','MM+MC') if v==1 else a
    return z,('MM+MC','CM') if v==1 else ('MM','MC')

def run(base,dest):
    t=trials(base)
    p=paired(t).merge(read(base)[['person','visit','group']],on=['person','visit'],validate='many_to_one').merge(
        lookup(base),on='person',validate='many_to_one')
    assert len(p)==700
    keys=['person','visit','axis']
    q=p[p['mask']=='all'].set_index(keys)[METRICS].add_suffix('_full')
    p=p.join(q,on=keys,validate='many_to_one')
    allrows=[];means=[];effects=[];changes=[];primary=[]
    for (visit,axis,mask),d in p.groupby(['visit','axis','mask']):
        for endpoint in METRICS:
            c=dict(visit=visit,axis=axis,mask=mask,endpoint=endpoint)
            allrows.append(dict(**c,sessions=len(d),slots=d.slots.sum(),valid=d.valid.sum(),
                              **compare(d[endpoint])))
            for source in ('workbook','file','agreed'):
                e,pair=groups(d,visit,source)
                for g,w in e.groupby('arm'):
                    z=w[endpoint]
                    means.append(dict(**c,source=source,arm=g,sessions=len(w),sd=z.std(),**compare(z)))
                x,y=[e[e.arm==k] for k in pair]
                effects.append(dict(**c,source=source,**compare(x[endpoint],y[endpoint])))
                if mask!='all':
                    a,b=[r[endpoint]-r[endpoint+'_full'] for r in (x,y)]
                    est=dict(**c,source=source,**compare(a,b))
                    changes.append(est)
                    if mask=='common_history' and endpoint=='pvc' and source=='workbook':
                        primary.append(dict(**est,p=ttest_ind(a.dropna(),b.dropna(),equal_var=False).pvalue))
    longitudinal=[]
    for (axis,mask),d in p.groupby(['axis','mask']):
        for endpoint in METRICS:
            b=d.pivot(index='person',columns='visit',values=endpoint).dropna()
            longitudinal.append(dict(axis=axis,mask=mask,endpoint=endpoint,**compare(b[1]-b[2])))
    assert len(primary)==4
    primary=pd.DataFrame(primary);primary['holm']=holm(primary.p)
    dest.mkdir(exist_ok=True,parents=True)
    for key,d in dict(within_day=allrows,between_days=longitudinal,group_means=means,between_groups=effects,
                      change_in_contrast=changes,primary=primary).items():
        pd.DataFrame(d).to_csv(dest/(key+'.csv'),index=False,float_format='%.10g')
    print(primary.round(3).to_string(index=False))
    z=pd.DataFrame(effects)
    print(z[(z.source=='workbook')&(z.endpoint=='pvc')][['visit','axis','mask','n_a','n_b','estimate','lo','hi']].round(2).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))

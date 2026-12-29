"""S610 and S611. Transport from yesterday, all known single-site counterfactuals.
Weights are equal for sites within dates, dates within people and people within
cohorts. Keep assignments and opportunity sets separate.
"""
import numpy as np
import pandas as pd
from multiday_blind import BASE,ROOT,SEVEN,tab,sealed,CHECK,hashfile
from multiday_rest import truth
from meaning_blind import EXTRA,STORE
from meaning_score import rosters
from rest_compare import true_metrics,auc,assess,holm
import bipolar_score as bp

FOLDER=BASE/'s610score'
FIELDS='ba lower left right gap accuracy agree corrected broken bias auc'.split()


def physical():
    f=STORE/'extra.csv'
    assert hashfile(f)==pd.read_csv(ROOT/'results/S615/physical.csv').roster.item()
    roster=pd.read_csv(f).set_index('code')
    for r,_ in sealed(1):
        flags=roster.loc[r.code]
        file=STORE/'extra'/(r.code+'.npz')
        assert hashfile(file)==flags.sha256
        blocks=[]
        for name in r.records.split():
            prior=EXTRA/(name+'_truth.npz')
            if prior.is_file():
                with np.load(prior)as w:blocks.append(w['y'].astype(int))
            with np.load(CHECK/'d1'/(name+'.npz'))as w:blocks.append(w['y'].astype(int))
        y=np.concatenate(blocks)
        assert len(y)==flags.n and flags.n-r.n==flags.extra
        with np.load(file)as w:yield r,{k:w[k]for k in w.files},y


def records(restart):
    if restart:yield from physical();return
    for d in [1,2,3,4]:
        for r,u in sealed(d):
            yield r,u,truth(r)[0]


def rows(restart):
    group=[];primary=[]
    known={};last={};high={}
    for r,u,y0 in records(restart):
        main=r.d==1
        y=y0.copy()
        key=(r.d,r.person)
        assert len(y)==len(u['execution_7'])
        if not main:assert high.setdefault(r.person,r.d)==r.d
        if key in last:
            expected,end=last[key]
            assert expected==r.previous and end<r.first_time
        else:assert not r.previous
        last[key]=(r.code,r.last_time)
        base=u['execution_7']-u.get('post_7',0)
        data={'zero':u['bipolar_zero']}
        if not main:
            data['ready']=u['bipolar_ready']
            comp=dict(quiet=u['quiet_pair'][0],keep=base)
        else:comp=None
        model='TESSmain'if main else 'TESShigh'
        for flip,assignment in [(False,'gdf'),(True,'course')]:
            y=1-y0 if flip else y0
            ident=f'group-{r.person}-{r.code}'
            a=bp.evaluate(model,ident,y,data,comp)
            for entry in a:group.append(dict(assignment=assignment,archive=r.d,**entry))
            if main and not r.previous:continue
            condition='past'if main else 'quiet'
            p=u[condition+'_pair']
            assert p.shape==(2,7,len(y))and len(y)>20
            for subset,offset in [('full',0),('after20',20)]:
                if restart and offset:continue
                methods={condition:p[0],'spline':p[1],'refit':u['refit'],'intact':np.broadcast_to(base,p[0].shape)}
                if offset:
                    methods.update(today=u['today'][0],today_spline=u['today'][1])
                pred=np.stack(list(methods.values()))[...,offset:]
                v=true_metrics(y[offset:],pred,base[offset:])
                v['auc']=auc(y[offset:],pred)
                np.testing.assert_allclose(v['accuracy']-v['accuracy'][3],v['corrected']-v['broken'],atol=1.e-13)
                np.testing.assert_allclose(v['agree'],1-v['corrected']-v['broken'],atol=1.e-13)
                for j,name in enumerate(methods):
                    for n,site in enumerate(SEVEN):
                        primary.append(dict(assignment=assignment,archive=r.d,i=r.person,key=r.code,
                            subset=subset,trials=len(y)-offset,method=name,loss=site,**{k:x[j,n]for k,x in v.items()}))
    return pd.DataFrame(primary),pd.DataFrame(group)


def invariant(a):
    x=a[a.assignment=='gdf'].reset_index(drop=True)
    z=a[a.assignment=='course'].reset_index(drop=True)
    assert len(a)==len(x)*2
    assert (x.i==z.i).all()and(x.method==z.method).all()
    for f in ['ba','auc','accuracy']:np.testing.assert_allclose(x[f]+z[f],1.,atol=1.e-13)
    for f in ['gap','agree']:np.testing.assert_allclose(x[f],z[f],atol=1.e-13)
    np.testing.assert_allclose(x.broken,z.corrected,atol=1.e-13)


def report(a,physical_only=False):
    repeated,_,exercise=rosters()
    results=[];levels=[];specific=[]
    for (assignment,subset),part in a.groupby(['assignment','subset']):
        for panel,src in [('main',part[part.archive==1]),('unseen',part[(part.archive==1)&~part.i.isin(repeated|exercise)]),
                 ('high',part[part.archive>1]),('returnees',part[part.archive==2]),
                 ('single',part[part.archive==3]),('SCI',part[part.archive==4])]:
            if not len(src):continue
            per=src.groupby(['method','i','key'])[FIELDS].mean()
            assert (src.groupby(['method','i','key']).size()==7).all()
            per=per.groupby(['method','i']).mean()
            data={k:p.droplevel('method')for k,p in per.groupby('method')}
            candidate='past'if panel in ('main','unseen')else 'quiet'
            meta=dict(assignment=assignment,panel=panel,subset=subset,days=src.key.nunique(),
                trials=src.drop_duplicates('key').trials.sum(),method=candidate)
            for key,v in data.items():
                levels.append(dict(**{**meta,'method':key},n=len(v),**v.mean().to_dict()))
                if key==candidate:continue
                diff=data[candidate]-v
                for field in FIELDS:
                    results.append(dict(**meta,reference=key,metric=field,**assess(diff[field].values,610)))
            if panel in ('main','high')and subset=='full':
                means=src.groupby(['method','loss','i'])[FIELDS].mean()
                for site in SEVEN:
                    g=means.xs(site,level='loss')
                    b=g.loc[candidate]
                    for ref in ['refit','spline','intact']:
                        z=g.loc[ref]
                        for metric in ['agree','ba','lower']:
                            q=b[metric]-z[metric]
                            specific.append(dict(**meta,reference=ref,loss=site,metric=metric,level=b[metric].mean(),
                                 control=z[metric].mean(),**assess(q.values,610)))
    suffix='_all_attempts'if physical_only else ''
    e=pd.DataFrame(results)
    for tag,df in [('levels',levels),('effects',e),('sites',specific)]:tab(610,tag+suffix,df)
    p=e[(e.panel=='main')&(e.subset=='full')&
        (((e.metric=='agree')&(e.reference=='spline'))|((e.metric=='ba')&(e.reference=='refit')))].copy()
    assert len(p)==4 and p.n.eq(20).all() and p.days.eq(60).all()
    for assignment,g in p.groupby('assignment'):
        u=g.copy()
        u['holm']=holm(u.p_sign.values)
        tab(610,('primary'if assignment=='gdf'else 'course')+suffix,u)
    print(p[['assignment','reference','metric','days','trials','n','mean','lo','hi','better','worse','p_sign']].round(6).to_string(index=False))


def execute(restart):
    FOLDER.mkdir(exist_ok=True)
    a,b=rows(restart)
    invariant(a);invariant(b)
    a.to_csv(FOLDER/('attempts.csv'if restart else 'visits.csv'),index=False)
    report(a,restart)
    for assignment,g in b.groupby('assignment'):
        label='external'+('_course'if assignment=='course'else '')+('_all_attempts'if restart else '')
        bp.compare(g,label)
    if not restart:bp.family()


if __name__=='__main__':
    execute(False)
    execute(True)

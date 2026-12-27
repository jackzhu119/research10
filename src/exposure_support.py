"""S453. Identify which held commands actually have a within-person crossover."""
import hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
from conditional_choices import check,votes
from first_order import BASE,LCD,blocks,load_records,tab
from marker_inference import adjust
from external_readout import BNCI,TU
from composition_scores import sign_test
from appliance_eeg import idx,interval

OUT=BASE/'s453out'

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def timekey(t):
    v=np.asarray(t)
    assert np.array_equal(v,v.astype(np.int64))
    a=np.diff(v.astype('<i8'))
    if not np.all(a>0):raise ValueError('duplicated or nonchronological events')
    return digest(a)

def bnci(tag):
    from panel_native import masks
    records=[]
    for fn in sorted((BASE/'s293features').glob(tag+'-*.npz')):
        _,person,run=fn.stem.split('-')
        who=int(person);s=int(run)
        with np.load(fn)as d:
            for j,(t,x)in enumerate(zip(d['ticks'],d['physical'],strict=True)):
                A=masks(x,int(x.max()+1))
                records.append((who,s,j,digest(np.asarray(A,'u1')),timekey(t)))
    rows=[]
    q=pd.DataFrame(records,columns=['person','run','trial','sequence','timing'])
    for _,f in q.groupby('person'):
        g=f[f.run==f.run.max()].copy()if f.run.nunique()>1 else f.iloc[len(f)//2:].copy()
        g['number']=np.arange(len(g))
        rows.append(g)
    return pd.concat(rows,ignore_index=True)

def tu(tag):
    from tu_panels import folders,ITEMS
    file=BASE/('s295checks-'+tag)/'episodes.csv.gz'
    q=pd.read_csv(file).set_index(['person','stage','trial'])
    rows=[]
    for i,path in enumerate(folders(BASE,tag)):
        with np.load(path/'view1.npz')as z:
            trials=z['trial'];t=z['ticks'];index=z['physical'].astype(int)
            ok=z['complete_pre']&z['complete_post']
            for j in np.unique(trials):
                info=q.loc[(i,1,int(j))]
                u=np.flatnonzero(trials==j)
                u=u[np.argsort(t[u])]
                if not info.score or not ok[u].all() or len(np.unique(t[u]))!=len(u):continue
                A=np.eye(ITEMS[tag],dtype='u1')[index[u]]
                if not np.all(A.sum(0)):continue
                rows.append(dict(person=i,number=int(info.order),sequence=digest(A),timing=timekey(t[u])))
    return pd.DataFrame(rows)

def appliance():
    raw=load_records(BASE/'s281')
    frames=[];rows=[]
    for tag in LCD:
        lookup={(d.stream,d.number):d for d in blocks(raw,tag,'Q')}
        for file in sorted((BASE/'s378out'/tag).glob('*.npz')):
            who=int(file.stem)
            with np.load(file)as z:
                for j,(s,i)in enumerate(zip(z['key'],z['frame'],strict=True)):
                    q=lookup[s,i]
                    y=z['answer'][j]
                    assert q.cue==y+1 and np.array_equal(z['ids'][j]+1,q.digits)
                    tags=dict(tag=tag,person=who,number=j,k=4,y=y,
                           sequence=digest(np.asarray(q.digits,'u1')),timing=timekey(q.ticks),
                           first=int(q.digits[0]-1))
                    for key,source in [('eeg','eeg'),('pre','pre_routed'),('joint','joint'),
                               ('order','order'),('sym_joint','sym_joint'),('zero_eeg','zero_eeg')]:
                        p=votes(z[source+'_10'][j:j+1])[0]
                        rows.append(dict(**tags,model=key,**{'p%d'%c:v for c,v in enumerate(p)}))
                    p=np.eye(4)[q.digits[0]-1]
                    rows.append(dict(**tags,model='first',**{'p%d'%c:v for c,v in enumerate(p)}))
    d=pd.DataFrame(rows)
    assert (d.model=='first').sum()==1796
    assert (d['first']==d.y).all()
    return d

def inputs():
    for tag,a in appliance().groupby('tag'):yield tag,a
    for src in ['EP','SP']:
        d=pd.read_csv(BASE/'s395out'/(src+'_accuracy.csv'))
        for name,a in d[d.budget=='all'].groupby('tag'):
            q=a.rename(columns={'cue':'y'}).copy()
            q['k']=int(round(1/q.chance.iloc[0]))
            yield name,q
    for tag in BNCI+TU:
        d=pd.read_csv(BASE/'s386out'/(tag+'.csv'))
        if tag in BNCI+('Center','AMUSE'):
            r=bnci(tag)if tag in BNCI else tu(tag)
            total=len(d)
            d=d.merge(r,on=['person','number','sequence'],how='left',validate='many_to_one')
            assert len(d)==total and d.timing.notna().all() and len(r)==(d.model=='eeg').sum(),tag
        yield tag,d

def study(tag,d):
    ways={'participant':[],'mask':['sequence'],'mask_ordinal':['sequence','number']}
    if 'timing'in d:ways['mask_gaps']=['sequence','timing']
    assert d.k.nunique()==1
    k=int(d.k.iloc[0])
    out=[]
    for p,a in d.groupby('person'):
        truth=a[a.model=='eeg'].sort_values('number')
        assert not truth.number.duplicated().any()
        table=['number','y','sequence']+(['timing']if 'timing'in a else [])
        for model,q in a.groupby('model'):
            q=q.sort_values('number')
            if len(q)!=len(truth):raise ValueError((tag,model,len(q),len(truth)))
            assert q[table].reset_index(drop=True).equals(truth[table].reset_index(drop=True))
            v=q[['p%d'%c for c in range(k)]].to_numpy()
            y=q['y'].to_numpy()
            for mode,cols in ways.items():
                assert q[cols].notna().all().all()
                w=check(v,y,*(q[c].to_numpy(dtype=str)for c in cols),is_vote=True)
                if mode=='mask_ordinal':assert w['varying']==0
                if model in ('order','first','first_axis','prior','same_script','zero_eeg')and mode!='participant':
                    assert abs(w['excess'])<1e-10,(tag,model,p,mode,w['excess'])
                out.append(dict(tag=tag,mode=mode,person=p,model=model,**w))
    return pd.DataFrame(out)

def report(d):
    cov=[];out=[];effects=[]
    for (tag,mode),g in d.groupby(['tag','mode']):
        a=g[g.model=='eeg']
        supported=a.varying>0
        N=int(a.trials.sum())
        meta=dict(tag=tag,key=mode,people=len(a),supported=int(supported.sum()),k=int(a.k.iloc[0]),n=N)
        cov.append(dict(**meta,keys=a['keys'].sum(),varying=a.varying.sum(),supported_fraction=a.varying.sum()/N,
                   fully_supported=a.all_choices.sum(),balanced_max=a.balanced_max.sum(),
                   mean_distinct=np.average(a.mean_distinct,weights=a.trials),
                   span=a.span.mean(),span_micro=np.average(a.span,weights=a.trials)))
        for m,r in g.groupby('model'):
            s=r[r.varying>0]
            w=dict(**meta,model=m,hit=r.hit.mean(),exchange=r.exchange.mean(),excess=r.excess.mean(),
                   span=r.span.mean(),hit_supported=s.hit_on_support.mean(),fraction=s.fraction.mean(),
                   person_excess=s.excess.mean())
            if len(s)>0:
                v=interval(s.excess.to_numpy(),idx(tag,[0]*len(s),seed=453))
                w.update(lo=v['ci025'],hi=v['ci975'])
            out.append(w)
        if not supported.any():continue
        h=g[g.varying>0].pivot(index='person',columns='model',values='excess')
        for r,t in [('eeg','zero'),('eeg','pre'),('joint','eeg'),('ordinal','eeg')]:
            if r not in h or (t!='zero' and t not in h):continue
            v=(h[r]-(0 if t=='zero'else h[t])).to_numpy()
            pos,neg,p=sign_test(v)
            effects.append(dict(**meta,contrast=r+'_minus_'+t,pos=pos,neg=neg,p=p,
                              **interval(v,idx(tag,[0]*len(v),seed=453))))
    P=[r for r in effects if r['key']=='mask'and r['contrast'].startswith('eeg_minus_')]
    for item,b in zip(P,adjust([r['p']for r in P])):item['holm']=b
    for name,x in [('coverage',cov),('scores',out),('effects',effects),('primary',P)]:tab(453,name,x)
    print(pd.DataFrame(cov).query("key in ('mask','mask_gaps') and varying>0")[
        ['tag','key','people','supported','n','varying','fully_supported','balanced_max','span']].round(4).to_string(index=False))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    units=[]
    for name,z in inputs():
        a=study(name,z)
        a.to_csv(OUT/(name+'.csv.gz'),index=False)
        units.append(a)
    report(pd.concat(units,ignore_index=True))

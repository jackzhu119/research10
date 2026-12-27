"""S451. Frozen transfer tests with no annotation-derived clock features.

Timing and cross-epoch weights travel from BI2012. Within-epoch EEG directions are
learned in the target population without any participant overlap between folds.
The hybrid is a controlled comparison, NOT zero-shot EEG recognition.
"""
import sys
from math import comb
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_inference import (read, metrics, physical_scores, folds_by_subject,
                              sufficient,direction,event_fit,adjust)
from marker_substitution import load
from appliance_eeg import interval,idx
from neighbor_spans import tests
from composition_scores import sign_test
from rotation_decomposition import save

OUT=BASE/'s451out'
EXTERNAL=['bi2014','bi2013','bi2015','vr']
PRIMARY=['gap_over_chance','timing_over_chance','cosine_over_chance',
         'timing_gain','cosine_gain','timing_context','cosine_clock']

def clock(gaps):
    """Blind marker observer from 11 incoming/outgoing intervals, seconds."""
    if gaps.ndim!=2 or gaps.shape[1]!=11 or not np.isfinite(gaps).all() or (gaps<=0).any():
        raise ValueError('expected eleven positive finite intervals in seconds')
    x=np.log(gaps)
    q=np.stack((np.pad(x,((0,0),(1,0))),np.pad(x,((0,0),(0,1)))),axis=-1)
    t=np.concatenate([np.broadcast_to(np.eye(12),(len(x),12,12)),q,q*q],axis=-1)
    return t,np.column_stack([x,x.mean(1)])

def exact_two(score,Y):
    """Probability that random tie breaking returns both actual targets."""
    if Y.shape!=score.shape or not np.all(Y.sum(1)==2):raise ValueError('not two targets')
    q=np.partition(score,-2,axis=1)[:,-2,None]
    tied=np.isclose(score,q,atol=1.e-10,rtol=0)
    upper=score>q+1.e-10
    ok=(~upper|Y).all(1)&((tied|upper)|~Y).all(1)
    count=tied.sum(1)
    high=upper.sum(1)
    total=np.where(high==1,count,count*(count-1)/2)
    if (total<1).any():raise ValueError('empty tie')
    return ok/total

def rotate(sources):
    """Deterministic previous repetition within file. Mark unmovable rows."""
    j=np.arange(len(sources))
    for name in np.unique(sources):
        ii=np.flatnonzero(sources==name)
        j[ii]=np.roll(ii,1)
    assert np.all(sources[j]==sources)
    return j

def erp_cache(post,Y,h):
    return [sufficient(post[h==f],Y[h==f])for f in range(5)]

def nested_erp(post,h,cache,held=None):
    """Cross-fitted training predictions. Exclude both held and inner fold."""
    values=np.full(post.shape[:2],np.nan)
    for k in range(5):
        use=h==k
        if use.any():
            w=direction([c for j,c in enumerate(cache)if j!=held and j!=k])
            values[use]=post[use]@w
    assert np.isfinite(values).all()
    return values

def train_source(erp,T,F,Y):
    d={}
    for name,u in [('timing',T),('cosine',F)]:
        d[name]=event_fit(u,Y)
        d['joint_'+name]=event_fit(np.concatenate([erp[:,:,None],u],axis=2),Y)
    return d

def score(model,erp,T,F):
    result=dict(eeg=erp)
    for key,a in [('timing',T),('cosine',F)]:
        w=model['joint_'+key]
        result[key]=a@model[key]
        result['joint_'+key]=erp*w[0]+a@w[1:]
    return result

def source():
    g='bi2012'
    r,m,z=read(g)
    ids=next(i for n,s,i in tests(g,m,z)if (n,s)==('online','no_pilot'))
    a=load(g,m)['cross'][ids,0].astype(float)
    assert len(ids)==1076
    P=z['post'][ids]
    T=clock(z['gaps'][ids])[0]
    Y=z['labels'][ids]
    h=folds_by_subject(m.person.to_numpy()[ids])
    erp=nested_erp(P,h,erp_cache(P,Y,h))
    model=train_source(erp,T,a,Y)
    save(OUT/'frozen.npz',**model)
    return model

def infer(g,m,z,d,I,model=None):
    y=z['labels'][I]
    assert (y.sum(1)==2).all()
    P=z['post'][I]
    T,gap=clock(z['gaps'][I])
    a=d['cross'][I].astype(float)
    real=a[:,0]
    who=m.person.to_numpy()[I]
    h=folds_by_subject(who)
    cache=erp_cache(P,y,h)
    src=m.source.to_numpy()[I]
    R=rotate(src)
    assert (h[R]==h).all()
    scores=dict(gap=gap,chance=np.zeros_like(gap))
    for k in range(5):
        tr=h!=k;te=~tr
        assert not set(who[tr])&set(who[te])
        E=nested_erp(P,h,cache,k)
        W=train_source(E[tr],T[tr],real[tr],y[tr])if model is None else model
        base=score(W,E[te],T[te],real[te])
        moved=score(W,E[te],T[R[te]],real[R[te]])
        for key in ['timing','cosine']:
            base['shift_'+key]=moved[key]
            base['shift_joint_'+key]=moved['joint_'+key]
        for key,q in [('clock',a[:,1]),('disjoint',a[:,2]),('mirror',np.roll(real,18,axis=-1))]:
            v=score(W,E[te],T[te],q[te])
            base[key]=v['cosine']
            base['joint_'+key]=v['joint_cosine']
        if model is not None:
            for name,u in [('timing',T),('cosine',real)]:
                cal=np.stack((E,u@W[name]),axis=2)
                coef=event_fit(cal[tr],y[tr])
                base['recal_'+name]=cal[te]@coef
        for key,x in base.items():
            scores.setdefault(key,np.full_like(E,np.nan))[te]=x
    assert all(np.isfinite(v).all()for v in scores.values())
    return scores,h,R

def analyze(g):
    model=None
    if g!='bi2012':
        with np.load(OUT/'frozen.npz')as z:model=dict(z)
    r,m,z=read(g);d=load(g,m)
    out=[];contrasts=[];qc=[]
    for phase,subset,I in tests(g,m,z):
        if subset!='no_pilot' or (g=='bi2012' and phase!='online'):continue
        S,h,R=infer(g,m,z,d,I,model)
        y=z['labels'][I];who=m.person.to_numpy()[I]
        save(OUT/(g+'_'+phase+'.npz'),I=I,who=who,Y=y,h=h,R=R,**S)
        valid=(y[:,:6].sum(1)==1)&(y[:,6:].sum(1)==1)&m.canonical.to_numpy()[I]
        qc.append(dict(g=g,phase=phase,people=len(set(who)),groups=len(I),roster=valid.sum(),
                       shiftable=(R!=np.arange(len(I))).sum(),graph_match=d['blind_equal'][I].sum(),
                       train='outer_train'if g=='bi2012'else 'BI2012online'))
        values={}
        for key,s in S.items():
            vals=dict(auc=metrics(s,y)['auc'],both=exact_two(s,y))
            if g in ('bi2014','vr'):
                vals['pair']=np.where(valid,physical_scores(s,y)['pair'],np.nan)
            for metric,a in vals.items():values.setdefault(metric,{})[key]=a
        for metric,data in values.items():
            full=pd.DataFrame(data).dropna()
            b=full.groupby(who[full.index]).mean()
            indices=idx(g,[0]*len(b),seed=451)
            meta=dict(g=g,phase=phase,metric=metric,people=len(b),groups=len(full))
            for name,x in b.items():out.append(dict(**meta,model=name,**interval(x.to_numpy(),indices)))
            cmp=[('gap','chance','gap_over_chance'),('timing','chance','timing_over_chance'),
                 ('cosine','chance','cosine_over_chance'),('eeg','chance','eeg_over_chance'),
                 ('joint_timing','eeg','timing_gain'),('joint_cosine','eeg','cosine_gain'),
                 ('joint_timing','shift_joint_timing','timing_context'),
                 ('joint_cosine','shift_joint_cosine','cosine_context'),
                 ('joint_clock','joint_disjoint','cosine_clock'),
                 ('joint_cosine','joint_mirror','cosine_direction'),
                 ('joint_cosine','joint_clock','real_over_clock')]
            if model is not None:cmp += [('recal_timing','eeg','timing_local_gain'),('recal_cosine','eeg','cosine_local_gain')]
            for l,r,k in cmp:
                if k.endswith('_context'):
                    movable=(R!=np.arange(len(R)))[full.index]
                    ff=full[movable]
                    if not len(ff):continue
                    z0=ff.groupby(who[ff.index]).mean()
                    record=dict(meta,people=len(z0),groups=len(ff))
                else:z0=b;record=meta
                v=(z0[l]-z0[r]).to_numpy()
                ii=indices if len(v)==len(b)else idx(g,[0]*len(v),seed=451)
                pos,neg,p=sign_test(v)
                contrasts.append(dict(**record,contrast=k,pos=pos,neg=neg,p=p,**interval(v,ii)))
    for name,rows in [('scores',out),('changes',contrasts),('checks',qc)]:tab(451,g+'_'+name,rows)
    print(pd.DataFrame(out).query("metric=='auc'").pivot(index='phase',columns='model',values='estimate')[
        ['gap','timing','cosine','eeg','joint_timing','joint_cosine','joint_clock','joint_disjoint']].round(4).to_string(),flush=True)

def report():
    from first_order import ROOT
    P=ROOT/'results/S451'
    d=pd.concat(pd.read_csv(P/(g+'_changes.csv'))for g in EXTERNAL)
    a=d[(d.metric=='auc')&d.contrast.isin(PRIMARY)].copy()
    assert not a.duplicated(['g','phase','contrast']).any()
    a['holm']=adjust(a.p.to_numpy())
    tab(451,'primary',a)

if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='source':source()
        elif g=='report':report()
        else:analyze(g)

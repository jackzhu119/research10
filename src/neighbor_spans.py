"""S434 and S436. A label-blind two-neighbor span omits the candidate's own marker."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from marker_inference import read,folds_by_subject,metrics,PUBLIC
from marker_views import CFG
from first_order import BASE,tab
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust

OUT=BASE/'s436out'
INSIDE=np.r_[1:5,7:11]
POINTS={'out':np.arange(11),'in':np.arange(1,12),
        'span':np.arange(1,11),'twostep':np.arange(2,10)}


def tests(g,m,z):
    valid=z['labels'].sum(1)==2
    if g=='bi2012':
        groups={'online':(m.phase=='online').to_numpy(),
                'clean_training':((m.phase=='training')&m.clean).to_numpy()}
    elif g=='bi2014':
        groups={'recorded':m.canonical.to_numpy()}
    else:
        groups={phase:(m.phase==phase).to_numpy()for phase in sorted(m.phase.unique())}
    for phase,v in groups.items():
        for subset,sel in [('no_pilot',m.person.to_numpy()!=1),('all',np.ones(len(m),bool))]:
            ix=np.where(v&valid&sel)[0]
            if not len(ix):continue
            yield phase,subset,ix


def auc(x,y):
    nt=y.sum();nf=len(y)-nt
    return (rankdata(x)[y].sum()-nt*(nt+1)/2)/(nt*nf) if nt*nf else np.nan


def times(G,key):
    n=len(G)
    t=np.column_stack([np.zeros(n,int),G.cumsum(1)])
    left,right={'out':(0,1),'in':(1,0),'span':(1,1),'twostep':(2,2)}[key]
    valid=POINTS[key]
    x=np.full((n,12),np.nan)
    x[:,valid]=t[:,valid+right]-t[:,valid-left]
    return x


def betas(G,Y):
    v=np.stack([Y[:,:-1],Y[:,1:]],axis=2).astype(float)
    X=(v-v.mean(0)).reshape(-1,2)
    y=(G-G.mean(0)).ravel()
    if np.linalg.matrix_rank(X)!=2:return None
    a,b=np.linalg.lstsq(X,y,rcond=None)[0]
    return dict(from_ms=a,to_ms=b,sum_ms=a+b)


def span_rows(G,Y,people,rate):
    rows=[]
    for person in sorted(set(people)):
        use=people==person
        y=Y[use];g=G[use]
        scale=1000/rate
        c=betas(g*scale,y)
        if c:rows.append(dict(person=person,field='regression',selection='all',**c))
        for key in POINTS:
            val=times(g,key)
            for label in ('all_internal','isolated','boundary_included'):
                if label=='isolated'and key=='twostep':continue
                j=POINTS[key] if label=='boundary_included'else np.intersect1d(POINTS[key],INSIDE)
                valid=np.ones((len(y),len(j)),bool)
                if label=='isolated':valid=~(y[:,j-1]|y[:,j+1])
                a=val[:,j];b=y[:,j]
                assert np.isfinite(a).all()
                x=a[b&valid];z=a[~b&valid]
                if len(x)==0 or len(z)==0:continue
                slots=[]
                for h in range(len(j)):
                    ok=valid[:,h]
                    u=a[ok,h];r=b[ok,h]
                    if r.any()and not r.all():
                        slots.append([auc(u,r),scale*(u[r].mean()-u[~r].mean())])
                if not slots:continue
                d=np.mean(slots,axis=0)
                rows.append(dict(person=person,field=key,selection=label,positive=len(x),negative=len(z),
                      mean_diff_ms=scale*(x.mean()-z.mean()),median_diff_ms=scale*(np.median(x)-np.median(z)),
                      same_slot_auc=d[0],same_slot_diff_ms=d[1],pooled_auc=auc(a[valid],b[valid])))
    return pd.DataFrame(rows)


def histogram(x,y,t):
    # Every native sample has its own cell, a fixed half-count for each class.
    hi=int(max(np.max(x),np.max(t)))+1
    pos=np.bincount(x[y],minlength=hi);neg=np.bincount(x[~y],minlength=hi)
    return np.log((pos[t]+.5)/(neg[t]+.5))-np.log((y.sum()+.5*hi)/((~y).sum()+.5*hi))


def raw_observers(G,Y,people):
    fold=folds_by_subject(people)
    out=[]
    for key in POINTS:
        X=times(G,key)
        # Eligibility and missing endpoints fixed without labels. Non-estimable
        # endpoints in a tuple receive zero additional evidence.
        known=np.isfinite(X)
        bins=np.where(known,X,0).astype(int)
        for sign in ('raw','fit_hist'):
            s=np.zeros_like(X)
            for f in range(5):
                tr=fold!=f
                y=Y[tr][known[tr]]
                x=bins[tr][known[tr]]
                t=bins[~tr]
                if sign=='raw':
                    z=(t-x.mean())/x.std()
                else:z=histogram(x,y,t)
                s[~tr]=np.where(known[~tr],z,0.)
            for selection,j in [('all',np.arange(12)),('interior',np.intersect1d(INSIDE,POINTS[key]))]:
                valid=Y[:,j].any(1)&~Y[:,j].all(1)
                x=s[valid][:,j];y=Y[valid][:,j]
                if not len(x):continue
                delta=x[:,:,None]-x[:,None,:]
                z=(delta>1e-10)+.5*(abs(delta)<=1e-10)
                h=y.sum(1);a=(z*(y[:,:,None]&~y[:,None,:])).sum((1,2))/(h*(len(j)-h))
                out.append(pd.DataFrame(dict(person=people[valid],field=key,selection=selection,model=sign,auc=a)))
    return pd.concat(out,ignore_index=True)


def run(g):
    OUT.mkdir(exist_ok=True)
    r,m,z=read(g);fs=CFG[g][0]
    out=[];pred=[]
    for phase,subset,ix in tests(g,m,z):
        meta=dict(dataset=g,phase=phase,subset=subset,groups=len(ix))
        G=np.rint(z['gaps'][ix]*fs).astype(int)
        Y=z['labels'][ix]
        people=m.person.to_numpy()[ix]
        d=span_rows(G,Y,people,fs)
        d.to_csv(OUT/(g+'-'+phase+'-'+subset+'.csv'),index=False)
        for (field,label),v in d.groupby(['field','selection']):
            columns=['from_ms','to_ms','sum_ms']if field=='regression'else [
                            'same_slot_diff_ms','mean_diff_ms','median_diff_ms','same_slot_auc','pooled_auc']
            for metric in columns:
                a=v[metric].to_numpy()
                p,n,pv=sign_test(a-(.5 if 'auc'in metric else 0.))
                out.append(dict(**meta,field=field,selection=label,metric=metric,people=len(a),pos=p,neg=n,p=pv,
                         **interval(a,idx(g,[g]*len(a),seed=436))))
        obs=raw_observers(G,Y,people)
        for (field,label,model),v in obs.groupby(['field','selection','model']):
            a=v.groupby('person').auc.mean().to_numpy()
            p,n,pv=sign_test(a-.5)
            pred.append(dict(**meta,field=field,selection=label,model=model,people=len(a),pos=p,neg=n,p=pv,
                         **interval(a,idx(g,[g]*len(a),seed=436))))
    for name,records in [('time',out),('predict',pred)]:
        for subset in ('all','no_pilot'):
            a=[d for d in records if d['subset']==subset]
            for r,p in zip(a,adjust([s['p']for s in a])):r['holm']=p
        tab(436,g+'_'+name,records)
    print(pd.DataFrame(out).query("subset=='no_pilot'and (field=='regression' or (field=='span' and selection=='isolated' and metric in ['same_slot_diff_ms','same_slot_auc']))")[['phase','field','metric','people','pos','neg','estimate','ci025','ci975','holm']].round(5).to_string(index=False))
    print(pd.DataFrame(pred).query("subset=='no_pilot' and selection=='all'").pivot(index='phase',columns=['field','model'],values='estimate').round(4).to_string())


if __name__=='__main__':
    for g in sys.argv[1:]:run(g)

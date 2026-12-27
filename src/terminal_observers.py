"""S449, S452. Evaluate twelve-event clocks, including the repetition stop, and ERP.

Protocol-specific single repetition targets only. The last gap ends at the
recorded stop; it has its own likelihood, independent of ordinary intervals.
"""
import sys
from itertools import product
import numpy as np
import pandas as pd
from marker_inference import (read,metrics,features,physical_scores,folds_by_subject,
                              event_fit,adjust,direction)
from terminal_views import STORE,FS
from frozen_schedule import rotate,nested_erp,erp_cache
from neighbor_spans import auc
from composition_scores import sign_test
from appliance_eeg import idx,interval
from first_order import BASE,tab
from rotation_decomposition import save

OUT=BASE/'s452out'

def join(g):
    r,m,z=read(g)
    terminal=np.full(len(m),-1,dtype=int)
    rec=[];units=[];integrity=[]
    for row in r.itertuples():
        path,=list((STORE/g).glob('??/'+row.key+'.npz'))
        with np.load(path)as d:
            q=d['ticks'];Y=d['labels'];C=d['clean']
            ii=np.flatnonzero(m.source==row.key)
            sel=m['index'].to_numpy()[ii]
            assert np.array_equal(z['clean'][ii],C[sel])and np.array_equal(z['labels'][ii],Y[sel])
            assert np.array_equal(z['gaps'][ii],np.diff(q[sel])/FS)
            ends=d['stop'];valid=d['has_stop']
            assert np.all(ends[valid]>q[valid,-1])
            terminal[ii]=np.where(valid[sel],ends[sel]-q[sel,-1],-1)
            J=np.where(valid)[0]
            a=(ends-q[:,-1])[valid]
            u=Y[valid,-1]
            base=dict(person=row.person,phase=row.phase)
            integrity.append(dict(**base,total=len(q),stops=valid.sum(),last=u.sum(),
                   invalid_pairs=np.sum((Y[:,:6].sum(1)!=1)|(Y[:,6:].sum(1)!=1))))
            for scope,x,y in [('terminal',a,u),('earlier',np.diff(q).ravel(),Y[:,:-1].ravel())]:
                h=dict(**base,scope=scope,n=len(y),targets=y.sum())
                if y.any()and (~y).any():
                    xx=x*(1000/FS)
                    h.update(auc=auc(x,y),after50=auc(xx-50*y,y),difference=xx[y].mean()-xx[~y].mean(),
                             median=np.median(xx[y])-np.median(xx[~y]),
                             q10=np.quantile(xx[y],.1)-np.quantile(xx[~y],.1),
                             q90=np.quantile(xx[y],.9)-np.quantile(xx[~y],.9))
                rec.append(h)
            if g=='vr':
                for b in np.unique(d['block']):
                    j=np.flatnonzero(d['block']==b)
                    chrom=np.sort(C[j][Y[j]].reshape(len(j),2),axis=1)if np.all(Y[j].sum(1)==2)else np.empty((0,2))
                    units.append(dict(**base,block=b,roster=len(j),
                        labeled=len(chrom),valid_order=np.array_equal(d['rep'][j],np.arange(1,6)),
                        stable=len(j)==5 and len(chrom)==5 and np.all(chrom==chrom[0]),
                        distinct=len(np.unique(chrom,axis=0)),wave=np.isin(j,sel).sum()))
    data=pd.DataFrame(rec);e=pd.DataFrame(integrity)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/(g+'_terminal.csv'),index=False)
    e.to_csv(OUT/(g+'_counts.csv'),index=False)
    merged=[];effects=[];coverage=[]
    U=pd.DataFrame(units)
    if len(U):U.to_csv(OUT/(g+'_rosters.csv'),index=False)
    for subset,keep in sets(g):
        eligible=e[e.person.map(keep)]
        for phase,x in eligible.groupby('phase'):
            meta=dict(g=g,phase=phase,subset=subset,people=x.person.nunique())
            h=dict(**meta,**x[['total','stops','last','invalid_pairs']].sum().to_dict())
            if len(U):
                cells=U[U.person.map(keep)&(U.phase==phase)]
                h.update(blocks=len(cells),five=np.sum(cells.roster==5),stable=cells.stable.sum(),
                         perfect_code=cells.valid_order.sum(),all_eeg=np.sum(cells.wave==5))
            coverage.append(h)
            for scope,f in data[(data.phase==phase)&data.person.map(keep)].groupby('scope'):
                for key in ['auc','after50','difference','median','q10','q90']:
                    v=f[key].dropna().to_numpy()
                    if len(v)==0:continue
                    ii=idx(g,[0]*len(v),seed=449)
                    pos,neg,p=sign_test(v-(.5 if key in ('auc','after50')else 0))
                    effects.append(dict(**meta,scope=scope,eligible=len(v),metric=key,
                              n=f.n.sum(),targets=f.targets.sum(),pos=pos,neg=neg,p=p,**interval(v,ii)))
    tab(449,g+'_latencies',effects)
    tab(449,g+'_coverage',coverage)
    return r,m,z,terminal

def sets(g):
    if g=='bi2014':
        return [('primary',lambda v:v not in (1,61,62)),('nonpilot',lambda v:v!=1),
                ('all',lambda v:True)]
    return [('primary',lambda v:v!=1),('all',lambda v:True)]

def density(train,Y,test):
    """Laplace-smoothed log likelihood ratio, unseen bins joined, per timing process."""
    train=np.asarray(train).ravel();target=np.asarray(Y).ravel()
    assert train.size==target.size
    support,k=np.unique(train,return_inverse=True)
    h=np.searchsorted(support,test)
    unknown=(h==len(support))|(support[h.clip(max=len(support)-1)]!=test)
    h[unknown]=len(support)
    f=np.stack([np.bincount(k[target==j],minlength=len(support)+1)+1. for j in range(2)])
    f/=f.sum(1,keepdims=True)
    return np.log(f[1]/f[0])[h]

def clocks(D,Y,train,test):
    assert D.shape==Y.shape and D.shape[1]==12 and (D>0).all()
    D1=density(D[train,:11],Y[train,:11],D[test,:11])
    D2=density(D[train,11],Y[train,11],D[test,11])
    d11=np.column_stack([D1,np.zeros(len(test))])
    d12=np.column_stack([D1,D2])
    return d11,d12

def linear(D):
    slot=np.broadcast_to(np.eye(12),(len(D),12,12))
    interior=(np.arange(12)<11).astype(float)
    gap=D/FS
    def part(v):return np.stack([v*interior,v*(1-interior)],axis=2)
    return {'linear':np.concatenate([slot,part(gap)],axis=2),
            'curved':np.concatenate([slot,part(np.log(gap)),part(np.log(gap)**2)],axis=2)}

def individual(r,m,z,terminal,train,test):
    T=np.column_stack([np.rint(z['gaps']*FS).astype(int),terminal])
    people=m.person.to_numpy()
    assert set(people[train])==set(people[test])
    hf=folds_by_subject(people[train]);h=folds_by_subject(people[test])
    P=z['post'];Y=z['labels'];n=len(test)
    cache=erp_cache(P[train],Y[train],hf)
    src=m.source.to_numpy()[test]
    change=rotate(src)
    assert np.all(h[change]==h)
    S={'chance':np.zeros((n,12)),'first':np.broadcast_to(np.isin(np.arange(12),[0,6]).astype(float),(n,12)),
       'outgoing':T[test].astype(float)}
    for k in range(5):
        a=train[hf!=k];b=test[h==k]
        assert not set(people[a])&set(people[b])
        pre=hf!=k
        E=nested_erp(P[train],hf,cache,k)[pre]
        V=P[b]@direction([c for i,c in enumerate(cache)if i!=k])
        sub=np.concatenate([a,b])
        Q=T[sub];Z=Y[sub]
        d11,d12=clocks(Q,Z,np.arange(len(a)),np.arange(len(a),len(sub)))
        # For each training participant and held device, never estimate an
        # interval density on any of the outcomes used to calibrate it.
        oof=np.full(E.shape+(2,),np.nan)
        fold=hf[pre]
        for j in np.unique(fold):
            tr=np.flatnonzero(fold!=j);te=np.flatnonzero(fold==j)
            oof[te]=np.stack(clocks(Q[:len(a)],Y[a],tr,te),axis=-1)
        assert np.isfinite(oof).all()
        pred=dict(eeg=V,density11=d11,density12=d12)
        frame=features('vr',z,sub)
        for name,q in {**linear(Q),**{key:frame[key]for key in ['position','physical','identity','order']}}.items():
            w=event_fit(q[:len(a)],Y[a])
            pred[name]=q[len(a):]@w
        # Position in the source file, learned only from other participants.
        ordinal=m['index'].to_numpy()
        def lookup(zero):
            out={}
            for j in np.unique(ordinal[a]):
                ix=a[ordinal[a]==j]
                out[j]=(Y[ix].mean(0)if zero else (Y[ix,:,None]*np.eye(12)[z['clean'][ix]]).sum(1).mean(0))
            return np.array([out.get(ordinal[i],np.full(12,1/6))for i in b])
        pred['ordinal']=lookup(True)
        pred['ordinal_group']=np.take_along_axis(lookup(False),z['clean'][b],axis=1)
        ix=np.flatnonzero(h==k)
        rotated=np.searchsorted(ix,change[ix])
        assert np.array_equal(ix[rotated],change[ix])
        for j,name,D in [(0,'11',d11),(1,'12',d12)]:
            beta=event_fit(np.stack([E,oof[:,:,j]],axis=-1),Y[a])
            pred['joint'+name]=beta[0]*V+beta[1]*D
            if j==1:
                pred['shift_time']=D[rotated]
                pred['shift_joint']=beta[0]*V+beta[1]*D[rotated]
                pred['role_time']=np.roll(D,1,axis=1)
                pred['role_joint']=beta[0]*V+beta[1]*pred['role_time']
                end=D.copy();end[:,-1]=D[rotated,-1]
                pred['swap_terminal']=beta[0]*V+beta[1]*end
        for name,q in pred.items():S.setdefault(name,np.full((n,12),np.nan))[ix]=q
    assert all(np.isfinite(s).all()for s in S.values())
    return S,h,change

def run(g):
    r,m,z,terminal=join(g)
    p=m.person.to_numpy();target=z['labels'];phase=m.phase.to_numpy()
    eligible=(terminal>0)&m.canonical.to_numpy()&(target[:,:6].sum(1)==1)&(target[:,6:].sum(1)==1)
    out=[];effect=[];check=[]
    for subset,keep in sets(g):
        phases=np.unique(phase)
        for source,dest in product(phases,repeat=2):
            sel=eligible&m.person.map(keep).to_numpy()
            ids=np.flatnonzero(sel&(phase==source))
            test=np.flatnonzero(sel&(phase==dest))
            people=np.intersect1d(p[ids],p[test])
            tr=ids[np.isin(p[ids],people)];te=test[np.isin(p[test],people)]
            S,h,shift=individual(r,m,z,terminal,tr,te)
            Y=target[te];who=p[te]
            key=g+'_'+source+'_'+dest+'_'+subset
            save(OUT/(key+'.npz'),ix=te,train=tr,fold=h,people=who,Y=Y,rot=shift,**S)
            base=dict(g=g,subset=subset,train=source,test=dest,people=len(people),n=len(te))
            check.append(dict(**base,available=len(test),fitted=len(tr),moved=(shift!=np.arange(len(te))).sum(),
                         groups_matched=np.sum(np.all(np.sort(z['clean'][te])==np.arange(12),axis=1))))
            metrics_out={}
            for name,x in S.items():
                vals=dict(auc=metrics(x,Y)['auc'],pair=physical_scores(x,Y)['pair'])
                for u,v in vals.items():metrics_out.setdefault(u,{})[name]=v
            for metric,res in metrics_out.items():
                sub=dict(**base,metric=metric)
                b=pd.DataFrame(res).groupby(who).mean()
                ii=idx(g,[0]*len(b),seed=452)
                for name,v in b.items():
                    out.append(dict(**sub,model=name,**interval(v.to_numpy(),ii)))
                c=[('density12','chance','timing'),('joint12','eeg','gain'),
                   ('density12','density11','last'),('joint12','shift_joint','context'),
                   ('joint12','joint11','joint_last'),('joint12','swap_terminal','end_swap'),
                   ('joint12','role_joint','role'),('density12','shift_time','time_shift'),
                   ('physical','identity','order'),('ordinal','chance','ordinal'),
                   ('ordinal_group','chance','ordinal_group'),('first','chance','first')]
                for a,d,k in c:
                    v=(b[a]-b[d]).to_numpy()
                    pos,neg,pu=sign_test(v)
                    effect.append(dict(**sub,contrast=k,pos=pos,neg=neg,p=pu,**interval(v,ii)))
    for n,v in [('accuracy',out),('effects',effect),('checks',check)]:tab(452,g+'_'+n,v)
    print(pd.DataFrame(out).query("subset=='primary' and metric=='pair'").pivot(index=['train','test'],
        columns='model',values='estimate')[['first','position','physical','density11','density12','eeg','joint12','shift_joint']].round(4).to_string(),flush=True)

def summarise():
    from first_order import ROOT
    v=pd.concat(pd.read_csv(ROOT/'results/S452'/(g+'_effects.csv'))for g in ['bi2014','vr'])
    w=v[(v.metric=='pair')&(v.subset=='primary')&v.contrast.isin(['timing','gain','last','context'])].copy()
    assert len(w)==20
    w['holm']=adjust(w.p)
    tab(452,'primary',w)
    with np.load(OUT/'vr_PC_PC_primary.npz')as a,np.load(OUT/'vr_VR_VR_primary.npz')as b:
        rows=[]
        for name in ['density12','eeg','joint12','physical','position','ordinal','ordinal_group']:
            for metric in ['auc','pair']:
                def get(x):
                    score=metrics(x[name],x['Y'])['auc']if metric=='auc' else physical_scores(x[name],x['Y'])['pair']
                    return pd.Series(score).groupby(x['people']).mean()
                y=(get(b)-get(a)).dropna().to_numpy()
                pos,neg,p=sign_test(y)
                rows.append(dict(model=name,metric=metric,people=len(y),pos=pos,neg=neg,p=p,**interval(y,idx('vr',[0]*len(y),seed=452))))
        tab(452,'VR_minus_PC',rows)

if __name__=='__main__':
    for group in sys.argv[1:]:
        if group=='report':summarise()
        else:run(group)

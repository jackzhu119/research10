"""S435. Identical impulses timed by recorded onsets. No test amplitude in clock models."""
import numpy as np
import pandas as pd
from marker_inference import read,folds_by_subject,metrics,direction,sufficient
from marker_views import OUT as S433
from common_response import DEST,unit
from first_order import BASE,tab
from rotation_decomposition import save
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust
OUT=BASE/'s435out'


def carriers(m,ix):
    d=m.iloc[ix]
    banks=[]
    for key,p in d.groupby('source',sort=False):
        who=int(p.person.iloc[0])
        path=DEST/('%02d'%((who-1)//4+1))
        with np.load(path/(key+'.npz'))as a:
            v={k:a[k]for k in ('Y','earlier','later')}
            n=len(v['Y'])
            assert n==len(p)
            v['template']=np.broadcast_to(a['template'],v['Y'].shape)
            v['scale']=np.full((n,1,1,1),float(a['train_scale']))
            v['ix']=p.index.to_numpy()
            banks.append(v)
    z={k:np.concatenate([a[k]for a in banks])for k in banks[0]}
    np.testing.assert_array_equal(z.pop('ix'),ix)
    return z


def flatten(x):
    return x.reshape(len(x),12,-1)


def fit(x,y,h):
    u=flatten(x)
    cache=[sufficient(u[h==f],y[h==f])for f in range(5)]
    return np.array([direction(cache[:i]+cache[i+1:])for i in range(5)])


def project(x,w,h):
    x=flatten(x)
    out=np.empty(x.shape[:2])
    for i,b in enumerate(w):
        use=h==i
        out[use]=x[use]@b
    return out


def margin(s,y):
    return (s*y).sum(1)/y.sum(1)-(s*~y).sum(1)/(~y).sum(1)


def paired(s,y,key):
    """Same stratum pairs vs independent draws with identical endpoint marginals."""
    a=np.flatnonzero(y);b=np.flatnonzero(~y)
    d=s[a,None]-s[b]
    V=(d>1.e-10)+.5*(abs(d)<=1.e-10)
    same=key[a,None]==key[b]
    n=same.sum()
    W=same.sum(1);W0=same.sum(0)
    res=dict(pos=len(a),neg=len(b),pos_in=(W>0).sum(),neg_in=(W0>0).sum(),pairs=n,
             strata=len(np.unique(key)),overlap=len(np.unique(key[a][W>0])),all_pairs=V.mean())
    if n==0:return res
    r=V[same].mean()
    q=(W/n)@V@(W0/n)
    return dict(**res,exact=r,independent=q,delta=r-q)


def balances(s,y,g,person):
    records=[]
    for who in sorted(set(person)):
        t=person==who
        G=np.rint(128*g[t]).astype(int)
        np.testing.assert_array_equal(G,128*g[t])
        for mode in ['out','in']:
            u=slice(0,11) if mode=='out'else slice(1,None)
            Y=y[t,u].ravel()
            for block,key in [('integer',G),('integer_slot',G*12+np.arange(11))]:
                for model in ('real','clock_unit_refit','no_both_refit','no_both','gap'):
                    v=s[model][t,u].ravel() if model!='gap' else G.ravel()
                    row=paired(v,Y,key.ravel())
                    if model=='gap'and row['pairs']:assert abs(row['exact']-.5)<1.e-12
                    records.append(dict(mode=mode,match=block,model=model,person=who,**row))
    return records


def run(subset,ix,m,z):
    who=m.person.to_numpy()[ix]
    h=folds_by_subject(who)
    y=z['labels'][ix]
    assert (y.sum(1)==2).all()
    B=carriers(m,ix)
    X=B['Y'];A=B['earlier'];D=B['later'];C=A+D
    scale=np.sqrt(np.mean(X*X,axis=(2,3),keepdims=True))
    assert scale.min()>0
    x=unit(X).astype('float32')
    np.testing.assert_array_equal(flatten(x),z['post'][ix])
    W=fit(x,y,h)
    def fixed(a):return project(a,W,h)
    def refit(a):return project(a,fit(a,y,h),h)
    real=fixed(x.astype(float))
    old=pd.read_csv(S433/'bi2012/scored.csv.gz')
    prev=old[(old['subset']==subset)&(old.tag=='online')&(old.model=='eeg')].set_index('ix')
    for k,v in metrics(real,y).items():np.testing.assert_allclose(v,prev.loc[ix,k],atol=1.e-10)
    S=dict(real=real)
    def both(name,u):
        S[name+'_frozen']=fixed(u)
        S[name+'_refit']=refit(u)
    for name,p in [('earlier',A),('later',D),('both',C)]:
        S[name]=fixed(p/scale)
        S['no_'+name]=real-S[name]
        both('no_'+name,unit(X-p))
    np.testing.assert_allclose(S['both'],S['earlier']+S['later'],atol=1.e-10)
    # S['both'] still uses test amplitude. Only following clocks are independent of test EEG.
    for name,p in [('clock_scale',(B['template']+C)/B['scale']),
                   ('clock_unit',unit(B['template']+C)),
                   ('earlier_clock',A/B['scale']),('later_clock',D/B['scale']),
                   ('neighbors_clock',C/B['scale'])]:
        both(name,p)
    # Blind constant template, averaged over rotations, contributes no ranking.
    avg=np.broadcast_to(C.mean(1,keepdims=True),C.shape)
    both('flat_clock',unit(B['template']+avg))
    both('remove_centered',unit(X-C+avg))
    both('remove_mean',unit(X-avg))
    # Sensor reference sensitivity fixed from author metadata + acquisition audit.
    for nm,drop in [('author_drop3',[2]),('drop3_4_14',[2,3,13])]:
        a=np.delete(X,drop,axis=-1)
        S[nm]=refit(unit(a-a.mean(-1,keepdims=True)))
    for i in range(1,12):
        u=np.roll(C,i,axis=1)
        key='rot%02d'%i
        S[key]=real-fixed(u/scale)
        both(key,unit(X-u))
        S[key+'_clock']=fixed(unit(B['template']+u))
    rows=[]
    for k,v in S.items():
        outcome=metrics(v,y)
        rows.append(pd.DataFrame(dict(subset=subset,person=who,ix=ix,fold=h,model=k,
                                  margin=margin(v,y),**outcome)))
    tmp=pd.concat(rows,ignore_index=True)
    for suffix in ['','_refit','_frozen','_clock']:
        keys=['rot%02d%s'%(i,suffix)for i in range(1,12)]
        v=tmp[tmp.model.isin(keys)].groupby(['subset','person','ix','fold'],as_index=False)[['margin','auc','recall']].mean()
        v['model']='misaligned'+suffix
        rows.append(v)
    result=pd.concat(rows,ignore_index=True)
    save(OUT/(subset+'_logits.npz'),ix=ix,weights=W,**S)
    result.to_csv(OUT/(subset+'_scores.csv.gz'),index=False)
    b=pd.DataFrame(balances(S,y,z['gaps'][ix],who))
    b['subset']=subset
    b.to_csv(OUT/(subset+'_pair.csv'),index=False)
    return result,b


def main():
    OUT.mkdir(exist_ok=True)
    r,m,z=read('bi2012')
    q=pd.concat([pd.read_csv(p)for p in sorted(DEST.glob('*/verified.csv'))])
    assert q.person.nunique()==len(q)==25
    q['flat']=q.filter(regex='^flat_').sum(1)
    tab(435,'diagnostic',[dict(field=k,count=len(q),minimum=q[k].min(),median=q[k].median(),
            mean=q[k].mean(),maximum=q[k].max(),total=q[k].sum())for k in q if k not in ['source','person']])
    results=[];deltas=[];pairs=[]
    for subset,people in [('no_pilot',m.person!=1),('all',m.person>0)]:
        ix=np.flatnonzero(people&(m.phase=='online'))
        d,b=run(subset,ix,m,z)
        for metric in ('auc','recall','margin'):
            V=d.groupby(['person','model'])[metric].mean().unstack()
            ii=idx(subset,[subset]*len(V),seed=435)
            meta=dict(subset=subset,people=len(V),groups=len(ix),metric=metric)
            for name,v in V.items():
                if not name.startswith('rot'):
                    results.append(dict(**meta,model=name,**interval(v.to_numpy(),ii)))
            if metric=='margin':
                np.testing.assert_allclose(V.real,V.no_both+V.earlier+V.later,atol=1.e-11)
            for a,ref in ([(s,'chance')for s in ['earlier','later','both','clock_unit_refit','clock_scale_refit',
                                          'clock_unit_frozen','clock_scale_frozen','earlier_clock_refit','later_clock_refit']]
                       +[(s,'real')for s in ['no_earlier','no_later','no_both','no_earlier_refit','no_later_refit',
                           'no_both_refit','no_both_frozen','remove_centered_refit','remove_mean_refit','author_drop3','drop3_4_14']]
                       +[('no_both'+k,'misaligned'+k)for k in ('','_refit','_frozen')]
                       +[('clock_unit_frozen','misaligned_clock')]):
                base={'margin':0.,'auc':.5,'recall':1/6}[metric]if ref=='chance'else V[ref]
                diff=(V[a]-base).to_numpy()
                pos,neg,p=sign_test(diff)
                deltas.append(dict(**meta,model=a,ref=ref,pos=pos,neg=neg,p=p,**interval(diff,ii)))
        for keys,u in b.groupby(['mode','match','model']):
            ok=u[u.pairs>0]
            info=dict(subset=subset,mode=keys[0],match=keys[1],model=keys[2],participants=len(u),people=len(ok))
            for k in ('pos','neg','pos_in','neg_in','strata','overlap','pairs'):info[k]=int(u[k].sum())
            if len(ok):
                t=ok.delta.to_numpy()
                pos,neg,p=sign_test(t)
                pairs.append(dict(**info,higher=pos,lower=neg,p=p,exact=ok.exact.mean(),independent=ok.independent.mean(),
                         all_pairs=ok.all_pairs.mean(),**interval(t,idx('pair',['pair']*len(ok),seed=435))))
        for L in (deltas,pairs):
            sel=[a for a in L if a['subset']==subset]
            for a,n in zip(sel,adjust([v['p']for v in sel])):a['holm']=n
    for key,L in [('performance',results),('effects',deltas),('pair',pairs)]:tab(435,key,L)
    print(pd.DataFrame(results).query("subset=='no_pilot'").pivot(index='model',columns='metric',values='estimate').round(5).to_string())
    print(pd.DataFrame(deltas).query("subset=='no_pilot' and metric=='auc'")[['model','ref','estimate','ci025','ci975','pos','neg','holm']].round(5).to_string(index=False))


if __name__=='__main__':main()

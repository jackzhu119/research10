"""S456. Frozen 512-Hz time likelihoods across releases with device-specific EEG."""
import numpy as np
import pandas as pd
from types import SimpleNamespace
from first_order import BASE,tab
from terminal_observers import join,clocks,density,OUT as BENCH
from frozen_schedule import rotate,nested_erp,erp_cache
from marker_inference import folds_by_subject,event_fit,physical_scores,adjust
from five_codes import summarize,data
from composition_scores import sign_test
from appliance_eeg import interval,idx
from rotation_decomposition import save

OUT=BASE/'s456out'

def site(g):
    r,m,z,t=join(g)
    y=z['labels'];p=m.person.to_numpy()
    sel=(t>0)&m.canonical.to_numpy()&(y[:,:6].sum(1)==1)&(y[:,6:].sum(1)==1)&(p!=1)
    if g=='bi2014':sel&=~np.isin(p,[61,62])
    D=np.column_stack([np.rint(z['gaps']*512).astype(int),t])
    assert (D[sel]>0).all()
    return SimpleNamespace(m=m,Y=y,D=D,P=z['post'],who=p,mask=z['clean'],sel=sel)

def learning(src):
    ix=np.flatnonzero(src.sel)
    y=src.Y[ix];P=src.P[ix];who=src.who[ix];d=src.D[ix]
    h=folds_by_subject(who)
    e=nested_erp(P,h,erp_cache(P,y,h))
    ans=np.zeros((*e.shape,2))
    for f in range(5):
        tr=np.flatnonzero(h!=f);te=np.flatnonzero(h==f)
        ans[te]=np.stack(clocks(d,y,tr,te),axis=-1)
    mix=[event_fit(np.stack([e,ans[:,:,j]],axis=-1),y)for j in range(2)]
    return d,y,np.stack(mix)

def apply(model,D,E,sources):
    # No evaluation annotations, subject indicators or location intercepts.
    t,y,w=model
    dt=density(t[:,:11],y[:,:11],D[:,:11])
    last=density(t[:,11],y[:,11],D[:,11])
    U=np.column_stack([dt,np.zeros(len(D))])
    V=np.column_stack([dt,last])
    R=rotate(sources)
    return dict(chance=np.zeros(E.shape),density11=U,density12=V,eeg=E,
             joint11=w[0,0]*E+w[0,1]*U,joint12=w[1,0]*E+w[1,1]*V,
             shifted=V[R],shift_joint=w[1,0]*E+w[1,1]*V[R],terminal=V-U)

def run():
    trials={'BI2014a':site('bi2014'),'Cattan':site('vr')}
    m=trials['Cattan'].m
    x=m[trials['Cattan'].sel].groupby(['person','phase']).size()
    assert len(x)==40 and (x==60).all()
    models={k:learning(v)for k,v in trials.items()}
    checks=[];out=[];changes=[];five=[];effects=[]
    for src,dest,tag in [('BI2014a','Cattan','PC'),('BI2014a','Cattan','VR'),('Cattan','BI2014a','recorded')]:
        a=trials[dest]
        I=np.flatnonzero(a.sel&(a.m.phase==tag).to_numpy())
        name=('vr'if dest=='Cattan'else 'bi2014')+'_'+tag+'_'+tag+'_primary.npz'
        with np.load(BENCH/name)as z:
            assert np.array_equal(I,z['ix'])
            E=z['eeg']
            parity=z['density12']
            h=z['fold']
        who=a.who[I];D=a.D[I];model=models[src]
        S=apply(model,D,E,a.m.source.to_numpy()[I])
        y=a.Y[I]
        save(OUT/(src+'_'+tag+'.npz'),Y=y,who=who,ix=I,**S)
        meta=dict(train=src,test=tag,people=len(np.unique(who)),groups=len(I))
        t,beta,coef=model
        checks.append(dict(**meta,source_n=len(t),unseen=np.sum(~np.isin(D[:,:11],t[:,:11])),
                   unseen_terminal=np.sum(~np.isin(D[:,11],t[:,11])),coef_eeg=coef[1,0],coef_time=coef[1,1],
                   local_disagreement=np.sum(physical_scores(S['density12'],y)['pair']!=physical_scores(parity,y)['pair'])))
        f=pd.DataFrame({k:physical_scores(v,y)['pair']for k,v in S.items()}).groupby(who).mean()
        ii=idx(tag,[0]*len(f),seed=456)
        for key,g in f.items():out.append(dict(**meta,model=key,**interval(g.to_numpy(),ii)))
        for l,r,key in [('density12','chance','timing'),('joint12','eeg','gain'),('density11','chance','timing11'),
                         ('joint11','eeg','gain11'),('joint12','shift_joint','yoke'),('density12','shifted','time_yoke')]:
            v=(f[l]-f[r]).to_numpy()
            pos,neg,p=sign_test(v)
            changes.append(dict(**meta,contrast=key,pos=pos,neg=neg,p=p,**interval(v,ii)))
        if dest=='Cattan':
            extra=dict(S,people=who,Y=y,fold=h)
            s,e,q=summarize(src,tag,extra,*data(tag,np.unique(who)),external=True)
            five.extend(s);effects.extend(e)
    P=[row for row in changes if row['contrast']in ('timing','gain')]
    assert len(P)==6
    for q,v in zip(P,adjust([w['p']for w in P])):q['holm']=v
    for k,l in [('scores',out),('checks',checks),('effects',changes),('primary',P),('blocks',five),('block_effects',effects)]:tab(456,k,l)
    print(pd.DataFrame(out).pivot(index=['train','test'],columns='model',values='estimate').round(4).to_string())
    print(pd.DataFrame(five).query("m==5").pivot(index=['train','test'],columns='model',values='estimate').round(4).to_string())

if __name__=='__main__':run()

"""External validation of physiological and prompt transfer. Binary-coded and figure-derived outcomes stay apart."""
import numpy as np
import pandas as pd
from types import SimpleNamespace
from first_order import BASE,tab
from keyboard_views import DATA
from marker_inference import direction,sufficient
from appliance_eeg import idx,interval
from composition_scores import sign_test
from whole_run_inference import auc
from instruction_positions import winner
from rotation_decomposition import save
OUT=BASE/'s496out'


def full_design():
    frame=pd.read_csv(DATA/'catalog.csv').query("role!='absent'")
    views=[]
    for a in frame.itertuples():
        with np.load(DATA/f'{a.who}-{a.session}.npz')as z:
            v=SimpleNamespace(**{k:z[k]for k in ['mask','post','pz','order','labels','coords']})
        v.who=a.who;v.session=a.session;v.role=a.role;v.key=f'{a.who}-{a.session}'
        assert v.labels.dtype==bool
        v.truth=v.labels[v.mask]
        v.target=coordinates(v.coords)
        v.summary=sufficient(v.post,v.truth)
        views.append(v)
    return views


def coordinates(u):
    if u.ndim!=2 or u.shape[1]!=2 or not ((u[:,0]>0)&(u[:,0]<6)&(u[:,1]>=6)&(u[:,1]<12)).all():
        raise ValueError('coordinates')
    return u[:,0]-1+5*(u[:,1]-6)


def panel_score(codes,index,scores):
    if codes.size!=len(index)or index.sum()!=len(scores)or not np.isfinite(scores).all():
        raise ValueError('signal support')
    table=np.column_stack([np.bincount(np.arange(len(index))[index]//codes.shape[1],
          weights=weights,minlength=len(codes)) for weights in [np.ones(len(scores)),scores]])
    mob=np.zeros(len(index));mob[index]=scores
    output=[]
    for row,use,s,(n,total)in zip(codes,index.reshape(codes.shape),mob.reshape(codes.shape),table):
        assert len(row)==165 and np.isclose(s.sum(),total)and n==use.sum()
        if not use.any():output.append(np.zeros(30));continue
        q=np.bincount(row[use]-1,minlength=11)
        if np.min(q)==0:output.append(np.zeros(30));continue
        v=np.bincount(row[use]-1,weights=s[use],minlength=11)/q
        output.append((v[5:,None]+v[None,:5]).reshape(30))
    return np.stack(output)


def prior(scores,other):
    if other.ndim!=2 or not len(other)or other.shape[1]!=len(scores)or scores.shape[1]!=30:
        raise ValueError('source panel')
    ordered=np.eye(30)[other].sum(axis=0)
    pooled=ordered.sum(axis=0)
    q=pooled/pooled.sum()
    return dict(wave=winner(scores),position=winner(ordered),pool_mode=np.tile(winner(pooled),(len(scores),1)),
         pool_frequency=np.tile(q,(len(scores),1)),uniform=np.full_like(scores,1/30.),
         joint_position=winner(np.where(ordered>0,scores,-np.inf)),
         joint_set=winner(np.where(pooled>0,scores,-np.inf)))


def physiology(v):
    z=v.pz;labels=v.truth
    change=z[labels].mean()-z[~labels].mean()
    tr=np.arange(len(v.mask))[v.mask]//165
    chars=np.array([z[(tr==i)&labels].mean()-z[(tr==i)&~labels].mean() for i in range(14)])
    return dict(pz_delta=change,pz_auc=auc(z,labels),positive_commands=np.mean(chars>0),
           command_pz_delta=chars.mean(),positive=int(change>0))


def audit(views):
    metrics=[];observed=[];safeguard=[]
    for v in views:
        who=v.who;s=v.session
        meta=dict(who=who,session=s,role=v.role)
        observed.append(dict(**meta,**physiology(v)))
        other=[a for a in views if a.role=='binary' and a.who!=who and a.session!=s]
        refs=[a for a in views if a.role=='binary' and a.who!=who and a.session==s]
        stored={}
        assert len(other)>0 and all(a.who!=who and a.session!=s for a in other)
        if v.role=='binary':
            assert refs
            other_t=np.stack([a.target for a in refs])
            # Test the repeated prompt directly against recorded flags without converting to pairs.
            bitvotes=np.stack([a.labels for a in refs]).mean(0)
            b=bitvotes==v.labels
            safeguard.append(dict(who=who,session=s,donors=len(refs),positions=len(v.target),events=len(b),
                         equal=b.sum(),command_matches=b.reshape(len(v.target),-1).all(1).sum()))
        training={'cross':other}
        if v.role=='binary':training['sessionone']=[a for a in views if a.who==who and a.session==1]
        for label,bank in training.items():
            if label=='sessionone':
                assert len(bank)==1 and bank[0].session!=s and bank[0].role=='display'
            w=direction([a.summary for a in bank])
            event=v.post.astype(float)@w
            scores=panel_score(v.order,v.mask,event)
            preds=prior(scores,other_t)if v.role=='binary'else dict(wave=winner(scores))
            row=dict(**meta,source=label,different_people=len(set(a.who for a in bank)-{who}),
                     training_records=len(bank),commands=len(scores),flashes=len(event),auc=auc(event,v.truth))
            for tag,p in preds.items():
                hit=p[np.arange(len(p)),v.target]
                row[tag]=hit.mean();stored[label+'_'+tag]=hit
            metrics.append(row)
            stored[label+'_event']=event;stored[label+'_scores']=scores;stored[label+'_weights']=w
        save(OUT/(v.key+'.npz'),**stored)
    for data,f in [(metrics,'wave'),(observed,'pz'),(safeguard,'bits')]:
        pd.DataFrame(data).to_csv(OUT/(f+'.csv'),index=False)
    return map(pd.DataFrame,(metrics,observed,safeguard))


def summary():
    m,z,b=audit(full_design())
    tab(496,'binary_alignment',[dict(people=b.who.nunique(),runs=len(b),total_events=b.events.sum(),
             marker_hits=b.equal.sum(),commands=b.positions.sum(),perfect=b.command_matches.sum())])
    rows=[]
    def add(d,source,keys):
        u=d.groupby('who')[keys].mean()
        n=len(u);I=idx('Arabic',[0]*n,seed=496)
        for metric,series in u.items():
            if series.isna().all():continue
            assert series.notna().all()
            count=(d[metric]*14).sum() if metric in d and metric in (
               'wave','joint_position','joint_set','position','positive_commands','pool_mode','pool_frequency','uniform')else np.nan
            rows.append(dict(role=d.role.iloc[0],model=source,people=n,files=len(d),commands=len(d)*14,metric=metric,credit=count,
                       **interval(series.to_numpy(),I)))
    for role,u in z.groupby('role'):
        add(u,'native',['pz_delta','pz_auc','command_pz_delta','positive_commands','positive'])
    delta=[]
    for (role,k),u in m.groupby(['role','source']):
        add(u,k,['auc','wave','position','pool_mode','pool_frequency','joint_position','joint_set','uniform'])
        if role=='binary':
            for tag in ('joint_position','joint_set'):
                s=u.groupby('who')[[tag,'wave']].mean()
                v=(s[tag]-s.wave).to_numpy()
                delta.append(dict(model=k,left=tag,right='wave',people=len(s),**interval(v,idx(k,[0]*len(s),seed=496))))
    tab(496,'readout',rows)
    tab(496,'contrast',delta)
    print(pd.DataFrame(rows).query("metric in ['pz_delta','positive_commands','auc','wave','joint_position','joint_set','pool_frequency']")[
        ['role','model','people','files','metric','credit','estimate','ci025','ci975']].round(4).to_string(index=False))
    print(pd.DataFrame(delta).round(4).to_string(index=False))


if __name__=='__main__':summary()

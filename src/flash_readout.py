"""S619 and S620. Score sealed projections and certify native full-budget decisions."""
import numpy as np
import pandas as pd
from flash_forecast import OUT,ARMS,signature,ROOT,BASE,tab,S605
from unlit_score import target_map
from openbmi_table import instruction
from board_records import TRUTH
from rest_compare import assess,holm
SAVE=BASE/'s619readout'


def read():
    assert signature()==pd.read_csv(ROOT/'results/S619/seal.csv').iloc[0].to_dict()
    labels=target_map()
    projections=[];cert=[]
    for q in pd.read_csv(S605/'record.csv').itertuples():
        if q.panel=='Lee':y=instruction('test')
        elif q.setting==0:y=labels[q.panel,q.person,q.visit]
        else:
            with np.load(TRUTH/(q.key+'.npz'))as t:y=t['y']
        with np.load(OUT/'all'/(q.key+'.npz'))as u:z=dict(u)
        ix=np.arange(q.n),y
        assert len(y)==q.n
        a=z['decision'][ix];b=z['rank_choice'][ix]
        loss=z['loss2'][ix]
        m=z['m'][ix]
        safe=loss<z['bound_sum'][ix];robust=loss<z['bound_rank'][ix]
        assert np.array_equal(loss<np.minimum(2*m,m*m),safe)
        assert np.array_equal(loss<m*m,robust)
        # Independently verify the pairwise incompatibility even for ties.
        assert np.all((loss[:,None]+z['loss2']+np.eye(36,dtype=int)[y]*100000)>=2*m[:,None]**2)
        raw=z['auc'][ix]
        np.testing.assert_allclose(raw,1-loss/(2*z['p']*(z['f']-z['p'])),rtol=0,atol=1.e-14)
        assert np.all(a[safe]==1)and np.all(b[robust]==1)
        for j in range(q.n):
            info=dict(panel=q.panel,i=q.person,key=q.key,t=j)
            cert.append(dict(**info,flash=raw[j],m=m[j],sum_acc=a[j],rank_acc=b[j],
                     sum_guarantee=int(safe[j]),rank_guarantee=int(robust[j]),
                     rank_wrong=int(b[j]<1),sum_wrong=int(a[j]<1),delta=b[j]-a[j],
                     repairs=max(b[j]-a[j],0.),damage=max(a[j]-b[j],0.)))
            if 'positions'not in z:continue
            f=z['flash'][j,:,y[j]];pos=z['positions'][j,:,y[j]]
            np.testing.assert_allclose(f[0],raw[j],atol=1.e-13)
            assert pos[0]==pos[4]==pos[5]==a[j]and pos[2]==pos[3]
            assert (pos[[0,2]]==1).sum()+(pos[[0,2]]==0).sum()==2
            state='repaired'if pos[2]>pos[0]else 'damaged'if pos[2]<pos[0]else 'correct'if pos[0]else 'incorrect'
            visible=(f[3]-f[0]+f[2]-f[4])/2
            residual=(f[4]-f[0]+f[2]-f[3])/2
            shift=z['margins'][j,1]
            margin=z['margins'][j,0]
            rival=z['margins'][j,2].argmax()
            loss_to_rival=margin[y[j]]-margin[rival]
            prior_credit=shift[rival]-shift[y[j]]
            if state=='damaged':assert prior_credit>loss_to_rival>0
            projections.append(dict(**info,state=state,flash_gain=f[2]-f[0],choice_gain=pos[2]-pos[0],
                    visible_auc=visible,null_auc=residual,loss_to_rival=loss_to_rival,prior_credit=prior_credit,
                    **{'auc_'+k:v for k,v in zip(ARMS,f)},**{'choice_'+k:v for k,v in zip(ARMS,pos)}))
    SAVE.mkdir(exist_ok=True)
    evidence=pd.DataFrame(projections);bounds=pd.DataFrame(cert)
    assert len(evidence)==3904 and len(bounds)==5324
    evidence.to_csv(SAVE/'terms.csv',index=False)
    bounds.to_csv(SAVE/'certification.csv',index=False)
    return evidence,bounds


def projections(a):
    summaries=[];changes=[];states=[];e=[]
    for panel,p in a.groupby('panel'):
        g=p.groupby('i').mean(numeric_only=True)
        for k in ARMS:
            summaries.append(dict(panel=panel,method=k,n=len(g),commands=len(p),auc=g['auc_'+k].mean(),
                choice=g['choice_'+k].mean(),correct=p['choice_'+k].sum(),
                repairs=(p['choice_'+k]-p.choice_eeg).clip(lower=0).sum(),
                damage=(p.choice_eeg-p['choice_'+k]).clip(lower=0).sum(),
                changed_auc=int(((p['auc_'+k]-p.auc_eeg).abs()>1.e-13).sum())))
        np.testing.assert_allclose(g.flash_gain,g.visible_auc+g.null_auc,atol=1.e-13)
        for f in ['choice_gain','flash_gain','visible_auc','null_auc']:
            changes.append(dict(panel=panel,metric=f,**assess(g[f].values,619)))
        for label,d in p.groupby('state'):
            states.append(dict(panel=panel,state=label,commands=len(d),people=d.i.nunique(),
                higher=int((d.flash_gain>1.e-13).sum()),lower=int((d.flash_gain< -1.e-13).sum()),
                equal=int((d.flash_gain.abs()<=1.e-13).sum()),gain=d.flash_gain.mean(),
                contribution=d.flash_gain.sum()/len(p),mean_margin_vs_joint_winner=d.loss_to_rival.mean(),
                mean_prior_advantage=d.prior_credit.mean()))
        # The result rows were reported in the two original evaluations, before S619.
        if panel=='Lee':
            t=pd.read_csv(ROOT/'results/S585/commands.csv')
            u=t[(t['head']=='shrink32')&(t.seq==5)&(t.model=='personal')].iloc[0]
            original=[u['EEG'],u.joint,u.flash,u.flash_joint]
        else:
            t=pd.read_csv(ROOT/'results/S602/als.csv')
            w=t[t.budget=='full'].set_index('method')
            original=[w.loc['eeg','accuracy'],w.loc['joint','accuracy'],w.loc['eeg','flash'],w.loc['joint','flash']]
        measured=g[['choice_eeg','choice_joint','auc_eeg','auc_joint']].mean()
        np.testing.assert_allclose(measured,original,rtol=0.,atol=1.e-11)
    d=pd.DataFrame(changes)
    main=d[d.metric.isin(['choice_gain','flash_gain'])].copy()
    main['holm']=holm(main.p_sign.values)
    tab(619,'metrics',summaries);tab(619,'decomposition',d);tab(619,'primary',main);tab(619,'outcomes',states)
    print(main.round(6).to_string(index=False))
    print(pd.DataFrame(states).round(5).to_string(index=False))


def empirical(b):
    out=[];comparisons=[]
    ref=pd.read_csv(BASE/'s605score/records.csv')
    for panel,t in b.groupby('panel'):
        a=t.groupby('i').mean(numeric_only=True)
        v=ref[(ref.panel==panel)&(ref.budget=='full')&(ref['head']=='legacy')].groupby('person').direct.mean()
        np.testing.assert_allclose(a.sum_acc,v,atol=1.e-12)
        out.append(dict(panel=panel,n=len(a),commands=len(t),auc=a.flash.mean(),minimum=t.m.min(),
                    raw=a.sum_acc.mean(),rank=a.rank_acc.mean(),repairs=t.repairs.sum(),damaged=t.damage.sum(),
                    wrong=t.sum_wrong.sum(),rank_wrong=t.rank_wrong.sum(),
                    sum_guaranteed=t.sum_guarantee.sum(),rank_guaranteed=t.rank_guarantee.sum(),
                    sum_violation=t[t.sum_guarantee==1].sum_wrong.sum(),
                    rank_violation=t[t.rank_guarantee==1].rank_wrong.sum(),
                    max_auc_sum_error=t.loc[t.sum_wrong==1,'flash'].max(),
                    max_auc_rank_error=t.loc[t.rank_wrong==1,'flash'].max()))
        comparisons.append(dict(panel=panel,**assess(a.delta.values,620)))
    u=pd.DataFrame(comparisons)
    assert len(u)==9
    u['holm']=holm(u.p_sign.values)
    tab(620,'native',out);tab(620,'primary',u)
    print(pd.DataFrame(out)[['panel','commands','raw','rank','sum_guaranteed','rank_guaranteed']].round(5).to_string(index=False))
    print(u.round(5).to_string(index=False))


if __name__=='__main__':
    a,b=read()
    projections(a);empirical(b)

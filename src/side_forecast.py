"""S582. Evaluate baseline warnings against uncorrected, fixed future errors."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from rest_compare import (read,assess,donor_test,holm,BASE,ROOT,tab,VIEWS)
from transport_blind import ROOT2,verified

SAVE=BASE/'s582score'
LOCK=['Lee2_test','Cho1_MI','Dreyer1_MI']


def mark(x):
    # Treat finite-precision ties in averaged fractions as ties.
    return np.where(abs(x)<1.e-12,0,np.sign(x))


def correlation(a,b):
    if np.ptp(a)*np.ptp(b)==0:return np.nan
    return np.corrcoef(a,b)[0,1]


def measures(x,y):
    """x: pre-task warning. y: right minus left recall without correction."""
    if len(x)!=len(y):raise ValueError('unpaired')
    n=len(x)
    p=mark(x);t=mark(y)
    # Both truths and predictions give 1/2 credit for ties.
    hit=.5+.5*p*t
    own=np.mean(hit)
    left=t==1;right=t==-1
    l=np.sum(left);r=np.sum(right);ties=n-l-r
    if l and r:
        ba=(hit[left].mean()+hit[right].mean())/2
        z=rankdata(x[t!=0]);u=t[t!=0]
        auc=(z[u>0].sum()-l*(l+1)/2)/(l*r)
        np.testing.assert_allclose(auc,(.5+.5*np.sign(x[left,None]-x[None,right])).mean())
    else:ba=auc=np.nan
    return dict(hit=own,n_left=l,n_right=r,n_tie=ties,predict_left=np.sum(p>0),
        predict_right=np.sum(p<0),predict_tie=np.sum(p==0),
        correct=int(sum(hit==1)),wrong=int(sum(hit==0)),neutral=int(sum(hit==.5)),
        majority=(max(l,r)+ties/2)/n,balanced_hit=ba,auc=auc,correlation=correlation(x,y))


def pairs(x,y):
    return .5+.5*mark(x[None,:])*mark(y[:,None])


def appearance(y,d,h,take):
    v=d[h][:,take]
    yy=y[take]
    if set(yy)!={0,1}:return np.nan,np.nan
    gap=(v[:,yy==1]>0).mean()-(v[:,yy==0]<=0).mean()
    target=.5*(v[:,yy==1].mean()+v[:,yy==0].mean())
    return gap,target


def table(name,keys):
    data=[]
    for i,k in enumerate(keys):
        y,d=read(k)
        with np.load(ROOT2/(k+'.npz'))as z:
            forecast={h:float(z[h+'_warning'])for h in ('full','intact')}
        group=('A'if i+2<=60 else 'B'if i+2<=81 else 'C')if name.startswith('Dreyer')else 'all'
        for h,pred in forecast.items():
            assert pred==d[h+'_rest'].mean()
            clock=dict(all=np.ones(len(y),bool),first=d['prefix'],later=~d['prefix'])
            if name.startswith('Dreyer'):
                with np.load(VIEWS/'inputs'/(k+'.npz'))as z:clock['feedback']=z['run']>=3
            for moment,take in clock.items():
                g,c=appearance(y,d,h,take)
                data.append(dict(i=i,dataset=name,head=h,window=moment,group=group,
                  baseline=pred,error_direction=g,balanced_center=c,n=int(take.sum())))
    return pd.DataFrame(data)


def summary(g,reference,goal='error_direction',assign=False):
    x=g[reference].to_numpy();y=g[goal].to_numpy()
    a=pairs(x,y)
    stat=measures(x,y)
    h=assess(a.diagonal(),582)
    v=dict(reference=reference,goal=goal,n=len(x),**stat,hit_low=h['lo'],hit_high=h['hi'])
    v['mismatch']=(a.sum()-a.trace())/(len(x)*(len(x)-1))
    v['excess']=stat['hit']-v['mismatch']
    if assign:
        b=donor_test(a,582)
        np.testing.assert_allclose(v['excess'],b['mean'],atol=1.e-12)
        v.update(lo=b['lo'],hi=b['hi'],p_assign=b['p_assign'])
    return v


def run(tag):
    SAVE.mkdir(exist_ok=True)
    out=[];changes=[]
    for name,keys in verified(tag):
        data=table(name,keys)
        data.to_csv(SAVE/(name+'.csv'),index=False)
        previous=table('Lee1_test',[k.replace('-2-','-1-')for k in keys])if name=='Lee2_test'else None
        for (head,moment),a in data.groupby(['head','window']):
            q=a.dropna().copy()
            info=dict(dataset=name,head=head,window=moment,excluded=len(a)-len(q))
            out.append(dict(**info,subset='all',**summary(q,'baseline',assign=moment=='all')))
            if name.startswith('Dreyer')and moment=='all'and head=='full':
                for group,g in q.groupby('group'):
                    if len(g)<3:continue
                    out.append(dict(**info,subset=group,**summary(g,'baseline',assign=True)))
            if previous is not None:
                g=previous[(previous['head']==head)&(previous.window==moment)].set_index('i')
                for k in ['baseline','balanced_center','error_direction']:
                    q['previous_'+k]=g.loc[q.i,k].values
                    q['change_'+k]=q[k]-q['previous_'+k]
                out.append(dict(**info,subset='all',**summary(q,'previous_baseline',assign=moment=='all')))
                if moment!='all':continue
                for goal in ['balanced_center','error_direction']:
                    out.append(dict(**info,subset='changes',
                        **summary(q,'change_baseline','change_'+goal,assign=True)))
                    ref=q.baseline.to_numpy();older=q.previous_baseline.to_numpy()
                    truth=q[goal].to_numpy();past=q['previous_'+goal].to_numpy()
                    hit=pairs(ref,truth).diagonal()-pairs(older,truth).diagonal()
                    diff=ref-older;delta=truth-past
                    matched=-np.square(delta[:,None]-diff[None,:])
                    test=donor_test(matched,582)
                    cov=2*np.cov(delta,diff)[0,1]
                    np.testing.assert_allclose(test['mean'],cov,atol=2.e-12)
                    changes.append(dict(**info,goal=goal,
                       offset_correlation=correlation(ref,older),truth_correlation=correlation(truth,past),
                       offset_stability=pairs(ref,older).diagonal().mean(),
                       direction_stability=pairs(truth,past).diagonal().mean(),
                       r_change=correlation(diff,delta),matched_reduction=test['mean'],
                       covariance_p=test['p_assign'],**assess(hit,582)))
    tab(582,'warnings_'+tag,out)
    if changes:tab(582,'visits',changes)
    show=pd.DataFrame(out)
    print(show[(show['head']=='full')&(show.window=='all')][
        ['dataset','subset','reference','goal','n','hit','majority','balanced_hit','auc','excess','p_assign']].round(5).to_string(index=False))


def finish():
    t=pd.concat([pd.read_csv(ROOT/f'results/S582/warnings_{tag}.csv')for tag in ('cho','dreyer','2')])
    t=t[(t['head']=='full')&(t.window=='all')&(t.subset=='all')&(t.reference=='baseline')].copy()
    assert sorted(t.dataset)==sorted(LOCK)
    t['holm']=holm(t.p_assign.to_numpy())
    tab(582,'primary',t)
    print(t[['dataset','hit','n_left','n_right','auc','excess','holm']].round(6).to_string(index=False))


if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='primary':finish()
        else:run(tag)

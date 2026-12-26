"""S399. Counterfactual design benchmarks, explicitly synthetic except frozen access summaries."""
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from sequence_audit import experiment,audit_crossed,isolated_split,uniform_value,bounds,invariant_readout

OUT=BASE/'s399out'


def bench(k,repeats=256,n=512):
    """Common potential outcomes. Uniform assignment, positivity loss, and no clipping."""
    rows=[]
    for r in range(repeats):
        e=experiment([399,r,k],n,k,scheme='independent',jitter=7)
        rng=np.random.default_rng(39901000+1000*k+r)
        f=e.order[:,0]
        target=np.arange(k)
        raw=rng.standard_normal((n,k))
        # Shared fluctuations across potential outcomes of the same synthetic design.
        neural=raw[:,None,:]+1.5*np.eye(k)[None,:,:]
        joint=neural+2*np.eye(k)[f][:,None,:]
        policy=dict(first=(f[:,None]==target),eeg=(neural.argmax(2)==target),joint=(joint.argmax(2)==target))
        trust=rng.random(n)
        for a in [0.,.5,.9,.99,1.]:
            y=np.where(trust<a,f,e.cue)
            q=a*(f[:,None]==target)+(1-a)/k
            p=q[np.arange(n),y]
            for model,D in policy.items():
                z=D[np.arange(n),y]
                value=D.mean()
                lo,hi=bounds(D,q>0)
                if model=='first':lo=hi=1/k
                assert lo-1e-12<=value<=hi+1e-12
                if a<1.:
                    ht,ess=uniform_value(z,p,k,(1-a)/k)
                    assert np.isclose(lo,hi)
                else:ht=ess=np.nan
                rows.append(dict(k=k,rep=r,n=n,model=model,alpha=a,supported=a<1.,observed=z.mean(),
                          uniform=value,policy_mean=(D*q).sum(1).mean(),minimum=lo,maximum=hi,
                          ipw=ht,ess=ess,delta=z.mean()-value,ipw_delta=ht-value))
    return rows


def design_check():
    out=[]
    for k in (4,6,12):
        for jitter in [0,7]:
            n=192
            for scheme in ['independent','coupled','crossed']:
                e=experiment([39902000,k,jitter],n,k,scheme=scheme,alpha=1.,jitter=jitter)
                rng=np.random.default_rng(39902)
                order=e.order;tick=e.ticks
                assert np.all(np.sort(order.reshape(-1,k),1)==np.arange(k)) and (np.diff(order)!=0).all()
                if scheme=='crossed':audit_crossed(e,k)
                assert isolated_split(e,e.family<n//2)
                # A held-replay waveform surrogate held exactly constant inside each family.
                # The guarantee is exact regardless of the predictor's complexity.
                raw=rng.normal(size=(n,k*10))
                prob=invariant_readout(raw[e.family],order,k)
                j=np.stack([rng.permutation(k*10)for _ in range(len(order))])
                again=invariant_readout(np.take_along_axis(raw[e.family],j,1),np.take_along_axis(order,j,1),k)
                assert np.array_equal(prob,again)
                refs={'first':np.eye(k)[order[:,0]],
                      'uniform':np.ones_like(prob)/k,'last':np.eye(k)[order[:,-1]],'null_replay':prob,
                      'clock':np.eye(k)[order[np.arange(len(tick)),np.argmax(np.diff(tick),1)]]}
                for method,p in refs.items():
                    score=p[np.arange(len(p)),e.cue].mean()
                    if scheme=='crossed':assert np.isclose(score,1/k)
                    out.append(dict(k=k,n=n,jitter=jitter,scheme=scheme,method=method,
                        accuracy=score,exposures=len(p),guarantee=1/k if scheme=='crossed'else np.nan))
            # Negative design: all 8 test scripts agree. Physical schedules generated independently.
            answers=rng.integers(k,size=n)
            scripts=np.tile(answers,(8,1))
            repeated=np.stack([experiment([39903,k,jitter,i],n,k,jitter=jitter).order[:,0]for i in range(8)])
            for method,score in [('first',(repeated==scripts).mean()),('ordinal_reference',(np.roll(scripts,1,0)==scripts).mean())]:
                out.append(dict(k=k,n=n,jitter=jitter,scheme='repeated_text',method=method,
                     accuracy=score,exposures=8*n,guarantee=np.nan))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    d=pd.DataFrame([a for k in [4,6,12]for a in bench(k)])
    d.to_csv(OUT/'draws.csv',index=False)
    summary=[]
    for (k,alpha,model),v in d.groupby(['k','alpha','model']):
        summary.append(dict(k=k,alpha=alpha,model=model,trials=v.n.iloc[0],repeats=len(v),observed=v.observed.mean(),
            policy_mean=v.policy_mean.mean(),target=v.uniform.mean(),naive_error=v.delta.mean(),ipw=v.ipw.mean(),
            ipw_bias=v.ipw_delta.mean(),estimated_ess=v.ess.mean(),ipw_rmse=np.sqrt((v.ipw_delta**2).mean()),
            naive_rmse=np.sqrt((v.delta**2).mean()),min=v.minimum.mean(),max=v.maximum.mean(),
            mean_width=(v.maximum-v.minimum).mean()))
    tab(399,'policy',summary)
    tab(399,'checks',design_check())
    refs=[]
    d=pd.read_csv(ROOT/'results/S387/observed.csv')
    for a in d[(d.stat=='command')&(d['view']!='same')].itertuples():
        k=6 if a.g=='BS'else 4
        refs.append(dict(g=a.g,model=a.model,control=a.view,records=a.n,
             fixed_observed=a.estimate,crossed_replay=1/k,access_delta=a.estimate-1/k,
             crossed_replay_basis='identity_given_fixed_replay_output'))
    # This is a hypothetical re-score of exactly the same mismatched/no-response output.
    # Real EEG would change under another cue. Report consistency bounds only for real EEG.
    b=pd.read_csv(ROOT/'results/S394/identification.csv')
    b=b[b.budget=='all']
    tab(399,'replay_identity',refs)
    tab(399,'real_bounds',b.to_dict('records'))
    print(pd.DataFrame(summary).query("k==4 and model=='joint'")[['alpha','observed','target','ipw','estimated_ess','mean_width']].round(4).to_string(index=False))


if __name__=='__main__':main()

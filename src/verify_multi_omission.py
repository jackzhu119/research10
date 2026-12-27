"""S545: independent scorer for paired complete vs selectively removed context."""
from concurrent.futures import ProcessPoolExecutor
from math import comb
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from multi_omission import OUT,ARMS,CASES,KEY,load
from zheng_blind import graph
from zheng_forecast import check
from zheng_design import OUT as PHYS
from won_markers import original
from verify_pooled_epochs import physical,match
from typing_packets import digest
from appliance_eeg import interval,idx
from composition_scores import sign_test


def credit(s,y,m=4):
    cutoff=np.partition(s,len(s)-m)[-m]
    correct=int(((s>cutoff)&y).sum())
    ties=s==cutoff
    free=m-(s>cutoff).sum()
    use=int((y&ties).sum())
    return correct+free*use/ties.sum()


def metric(s,y):
    """Account for tie choices including complete set probability at fixed budget."""
    k=int(y.sum())
    if not k:return dict(positives=0,recovered=0.,recall=np.nan,complete=np.nan,perfect=0,auc=np.nan,recall9=np.nan)
    a=s[y];b=s[~y]
    wins=credit(s,y)
    ties=np.sum(b==a.min());last=np.sum(a==a.min())
    complete=0. if k!=4 or b.max()>a.min()else 1/comb(int(ties+last),int(last))
    return dict(positives=k,recovered=wins,recall=wins/k,complete=complete if k==4 else np.nan,
           perfect=int(k==4 and a.min()>b.max()),auc=((a[:,None]>b)+.5*(a[:,None]==b)).mean(),
           recall9=credit(s,y,9)/k)


def validate(j,z,a,m,order,t):
    key=a+'_'+m+'_'
    h=np.argsort(order)
    ii=order[h]
    y=ii//100
    expected=np.repeat(np.arange(14),76)
    np.testing.assert_array_equal(y,expected)
    p=t[ii]
    u=z[key+'edges'].astype(int)
    g=z[key+'group'][h];w=z[key+'time'][h]
    # Compare exact lags against the original unmodified match set too.
    e=u.copy()
    e[:,:2]=order[e[:,:2]]
    original=graph(j,m)
    orig=original[np.isin(original[:,0],ii)&np.isin(original[:,1],ii)]
    A=set(map(tuple,e))
    B=set(map(tuple,orig))
    base=physical(p,800)if m!='independent'else np.empty((0,3),int)
    base[:,:2]=ii[base[:,:2]]
    ok=len(set(map(tuple,base))&A)
    return dict(file=j,context=a,mode=m,events=len(p),matches=len(e),physical=len(base),common=ok,
            missing=len(base)-ok,extra=len(e)-ok,induced_error=len(A^B),valid=int(z[key+'used'].sum()),
            **match(expected,p,g,w))


def file_metrics(j):
    d=load([j]);f=f'{j:03d}.npz'
    person=j//6+1
    meta=dict(file=j,person=person,dyad=(person+1)//2)
    g=[];v=[]
    y=d['y'].ravel();times=d['tick'].ravel()
    with np.load(PHYS/'scores'/f'{person:03d}.npz')as x:
        eeg=x['eeg'].reshape(6,1400)[j%6]
    def stat(context,mode,score,use=y,label='observed'):
        for h,(pred,targ)in enumerate(zip(score.reshape(14,-1),use.reshape(14,-1))):
            v.append(dict(**meta,context=context,mode=mode,stream=h,label=label,**metric(pred,targ)))
    stat('whole','eeg',eeg)
    with np.load(OUT/'keys'/f)as k,np.load(OUT/'calls'/f)as z:
        for mode in CASES:
            full=z['full_'+mode+'_score']
            stat('whole',mode,full)
            for a in ARMS:
                p=k[a]
                ix=np.argsort(p);selected=p[ix]
                scores=z[a+'_'+mode+'_score'][ix]
                truth=y[selected]
                g.append(validate(j,z,a,mode,p,times))
                stat(a,mode,scores,truth)
                if mode=='recorded':stat(a,'eeg',eeg[selected],truth)
                if a=='pruned':
                    stat('restored',mode,full[selected],truth)
                    if mode=='recorded':stat('restored','eeg',eeg[selected],truth)
                if a=='sham':stat(a,mode,scores,k['surrogate'].ravel()[selected],label='surrogate')
    return g,v


def won_check():
    out=[]
    for k in range(1,56):
        f=f'{k:03d}.npz'
        y=original(k)[3]
        with np.load(OUT/'won'/f)as z,np.load(KEY/f)as m:
            for mode in CASES:
                s=z[mode][np.argsort(m[mode])].reshape(-1,15)
                for a,b in zip(s,y):
                    out.append(dict(part='pilot'if k==4 else 'held',mode=mode,
                         top=credit(a,b,1),correct=int(a[b].item()>a[~b].max()),
                         auc=metric(a,b)['auc']))
    d=pd.DataFrame(out)
    tab(545,'won',d.groupby(['part','mode']).agg(trials=('top','size'),hits=('top','sum'),
           perfect=('correct','sum'),rate=('top','mean'),auc=('auc','mean')).reset_index())


def summarize(v):
    rows=[]
    for (context,m,target),h in v.groupby(['context','mode','label']):
        with_target=h[h.positives>0]
        all_four=h[h.positives==4]
        rows.append(dict(context=context,mode=m,label=target,streams=len(h),valid=len(with_target),full=len(all_four),
             targets=h.positives.sum(),hits=h.recovered.sum(),recall_at4=h.recovered.sum()/h.positives.sum(),
             all_4_untied=h.perfect.sum(),exact=all_four.complete.mean(),auc=with_target.auc.mean(),
             recall_at9=(h.recall9*h.positives).sum()/h.positives.sum()))
    tab(545,'outcomes',rows)
    h=v[(v.label=='observed')&v.context.isin(['pruned','restored','random'])]
    x=h.pivot(index=['file','stream','dyad','person'],columns=['mode','context'],values='recall')
    np.testing.assert_array_equal(x['eeg','pruned'],x['eeg','restored'])
    tests=[]
    for m in CASES:
        for ctrl in ('restored','random'):
            w=x[m,'pruned']-x[m,ctrl]
            a=w.groupby('dyad').mean().to_numpy()
            assert len(a)==7
            pos,neg,p=sign_test(a)
            tests.append(dict(arm=m,reference=ctrl,dyads=len(a),positive=pos,negative=neg,
                              **interval(a,idx('zheng',[0]*7,seed=545)),descriptive_p=p))
    tab(545,'paired',tests)
    print(pd.DataFrame(rows).query("mode in ('recorded','eeg')").round(5).to_string(index=False))


def run():
    check()
    assert digest(list((OUT/'keys').glob('*.npz')))==pd.read_csv(ROOT/'results/S545/inputs.csv').iloc[0].to_dict()
    assert digest(list((OUT/'calls').glob('*.npz'))+list((OUT/'won').glob('*.npz')))==pd.read_csv(ROOT/'results/S545/seal.csv').iloc[0].to_dict()
    won_check()
    with ProcessPoolExecutor(3)as pool:data=list(pool.map(file_metrics,range(84)))
    g=pd.DataFrame([r for a,_ in data for r in a]);v=pd.DataFrame([r for _,a in data for r in a])
    g.to_csv(OUT/'edges.csv',index=False);v.to_csv(OUT/'metrics.csv.gz',index=False)
    tab(545,'graph',g.drop(columns='file').groupby(['context','mode']).sum().reset_index())
    summarize(v)


if __name__=='__main__':run()

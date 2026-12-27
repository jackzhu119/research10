"""S498. Explain template-only event AUC under an identity-balanced comparison."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from reciprocal_auc import audit,fixed_auc
from anonymous_readout import priors,apply,check,OUT,VIEWS,SCORES
from keyboard_readout import OUT as EEG
from appliance_eeg import interval,idx
from arabic_prompts import table
from whole_run_inference import auc
from rotation_decomposition import save
DEST=BASE/'s498out'


def closed_form(p,q):
    """Each state occurs equally in each packet and exactly q states are positive."""
    k=len(p)
    gap=np.triu(abs(p[:,None]-p[None,:]),1).sum()
    return .5+gap/(2*q*(k-q))


def frequency(z,word):
    probs=np.array([word[z==j].mean()for j in range(1,12)])
    np.testing.assert_allclose(word,probs[z-1],atol=1.e-14,rtol=0)
    return probs


def packets(a,views,previous):
    who=int(a.who.iloc[0]);s=int(a.session.iloc[0])
    f=a.key.iloc[0]
    with np.load(EEG/f'{who}-{s}.npz')as data:erp=data['cross_event']
    display=priors(views,who,s,'physical')
    aligned,word=priors(views,who,s,'binary')
    p=frequency(display,word)
    labels=views[who,s][1]
    cursor=0
    forecasts=[];visible=[];censored=[];alignment=[];skipped=0
    actual=[];predicted=[];oracle=[];marginal=[]
    prior=previous[(previous.who==who)&(previous.session==s)]
    with np.load(OUT/(f+'.npz'))as z,np.load(VIEWS/(f+'-scoring.npz'))as e:
        for b in a.itertuples():
            j=b.packet;n=b.supported
            perm=e[f'{j}_perm']
            path=z[f'{j}_recorded_native']
            y=labels[j,-n:].astype(bool);codes=display[-n:]
            rank=p[codes-1]
            u=apply(path,word,word.mean())[np.argsort(perm)]
            pos=apply(path,aligned[j],aligned[j].mean())[np.argsort(perm)]
            if path[0]>=0:
                np.testing.assert_array_equal(perm[path],np.arange(n))
                this=auc(rank,y)
            else:
                this=.5;skipped+=1
            fixed=prior[prior.trial==j].iloc[0]
            predicted.append(this)
            actual.append(float(fixed.anonymous))
            oracle.append(auc(rank,y))
            marginal.append(auc(p[display-1],labels[j].astype(bool)))
            calls=dict(empirical_rank=rank,restored=u,position=pos,held_eeg=erp[cursor:cursor+n])
            forecasts.append((y,codes,calls))
            visible.append((labels[j],display,dict(empirical_rank=p[display-1])))
            alignment.append((y,codes+11*j,calls))
            if n==len(display):censored.append((y,codes,calls))
            cursor+=n
    assert cursor==len(erp)
    np.testing.assert_allclose(predicted,actual,atol=5.e-12,rtol=0)
    static=closed_form(p,2)
    assert abs(np.mean(marginal)-static)<1.e-12
    result=[]
    exact={}
    for tag,v in [('display',forecasts),('position_and_display',alignment),('complete_only',censored),
            ('all_marker_reference',visible)]:
        q=audit(v,solve=tag!='position_and_display')
        if tag=='display':
            np.testing.assert_allclose(q['raw']['empirical_rank'],np.mean(oracle))
            np.testing.assert_allclose(q['raw']['restored'],np.mean(actual))
        if tag=='all_marker_reference':
            assert abs(q['maximum']-static)<1.e-12 and abs(q['retained']-2*(1-static))<1.e-12
        if tag=='position_and_display'and q['retained']!=0.:raise ValueError('alignment support')
        if q['retained'] and abs(q['balanced']['empirical_rank']-.5)>1.e-12:
            raise ValueError('imbalance')
        for model,score in q['raw'].items():
            result.append(dict(person=who,session=s,scope=tag,model=model,commands=len(v),raw=score,
                   corrected=q['balanced'][model],retention=q['retained'],bound=q['upper'],optimum=q['maximum'],
                   acyclic=q['acyclic'],covered=q['positive_support']))
        exact.update({tag+'_'+k:q[k]for k in ('states','w','keep','scale')})
    save(DEST/(f+'.npz'),**exact)
    return result,dict(person=who,session=s,failed=skipped,formula=static,exact_support=np.mean(oracle),
        with_abstention=np.mean(predicted),observed=np.mean(actual),max_diff=np.max(abs(np.array(predicted)-actual)))


def summary():
    panel=check()
    all_vis=table()
    earlier=pd.read_csv(SCORES/'packets.csv.gz').query("tag=='binary' and signal=='recorded' and method=='native'")
    rows=[];prior=[]
    for (who,s),u in panel[panel.study=='Kabbara'].groupby(['who','session']):
        if all_vis[who,s][1].max()!=1:continue
        r,m=packets(u,all_vis,earlier)
        prior.append(m);rows.extend(r)
    d=pd.DataFrame(rows);t=pd.DataFrame(prior)
    assert len(t)==8 and t.person.nunique()==5
    d.to_csv(DEST/'metrics.csv',index=False)
    t.to_csv(DEST/'formula.csv',index=False)
    records=[];metrics=[]
    for session,y in [('all',t),*t.groupby('session')]:
        v=y.groupby('person')[['formula','exact_support','with_abstention','observed']].mean()
        records.append(dict(session=session,people=len(v),files=len(y),commands=14*len(y),failed=y.failed.sum(),
           max_prediction_error=y.max_diff.max(),**v.mean().to_dict()))
    tab(498,'prediction',records)
    for (scope,model),u in d.groupby(['scope','model']):
        q=u.groupby('person')[['raw','corrected','retention','bound','optimum']].mean()
        I=idx('Kabbara',[0]*len(q),seed=498)
        for k,v in q.items():
            allok=v.dropna().to_numpy()
            assert len(allok)in (0,len(q))
            stats=interval(allok,I)if len(allok)else dict(estimate=np.nan,ci025=np.nan,ci975=np.nan)
            metrics.append(dict(scope=scope,model=model,people=len(q),units=len(allok),files=len(u),
                commands=u.commands.sum(),supported=u.covered.sum(),acyclic_files=u.acyclic.sum(),metric=k,**stats))
    tab(498,'balance',metrics)
    print(pd.DataFrame(records).to_string(index=False))
    print(pd.DataFrame(metrics).pivot(index=['scope','model'],columns='metric',values='estimate').round(6).to_string())


if __name__=='__main__':summary()

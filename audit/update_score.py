"""S685. Actual later hand prompts, grouped by people, no refit on recipients."""
import numpy as np,pandas as pd
from update_lock import hold,MODES,OUT,BASE,ROOT,tab,verify
from quiet_risk import rates,brier
from impact_value import stats,finish

READ=BASE/'s685read'
NAMES=['current','outside','prior_quiet','prior_error','innovation']
CONTROL=[('current','outside'),('current','prior_quiet'),('current','prior_error'),('innovation','prior_error')]


def read(k,j):
    with np.load(OUT/(k+'.npz'))as a:
        y=hold.target(k)
        output=a['task'][j]
        rate=rates(y,output)
        forecast,base,raw=a['forecasts'][j,:3]
        q=a['bits'][j]
    assert output.shape==y.shape and len(q)==20
    np.testing.assert_allclose(raw,[(q!=b).mean()for b in (0,1)],rtol=0,atol=1.e-15)
    return y,output,rate,forecast,base,raw


def compare(i,r,previous,now,j):
    _,_,last,past,_,_=read(previous,j)
    y,p,e,cur,base,dis=read(now,j)
    dp=cur-past;de=e-last
    shift=np.clip(last+dp,0,1)-last
    v=np.stack([cur,base,past,last,last+shift])
    first=int(y[0])
    wrong=(y!=p).astype(int)
    alert=.5+.5*np.sign(dis[first]-.5)
    a=dict(person=i,visit=r,events=len(y),first=first,failed=wrong[0],alert=alert,
           detected=wrong[0]*alert,tie=int(alert==.5),ba=1-e.mean(),
           left_change=de[0],right_change=de[1],left_prediction=dp[0],right_prediction=dp[1],
           product=(de@dp)/2,change_power=dp@dp/2,error_power=de@de/2,
           projected_product=de@shift/2,projected_power=shift@shift/2,clipped=np.sum((last+dp<0)|(last+dp>1)))
    full=brier(v,e).mean(1)
    np.testing.assert_allclose(full,np.mean([((v[:,c,None]-wrong[None,y==c])**2).mean(1)for c in [0,1]],0),
                               atol=1.e-14,rtol=0)
    early=brier(v[:,first],wrong[0])
    np.testing.assert_allclose(full[3]-full[4],2*a['projected_product']-a['projected_power'],atol=1e-14,rtol=0)
    a.update({'full_'+k:z for k,z in zip(NAMES,full)})
    a.update({'first_'+k:z for k,z in zip(NAMES,early)})
    return a


def process(g,j):
    a=[]
    for i,(keys,ok)in enumerate(hold.roster(g)):
        for r,(prev,current,take)in enumerate(zip(keys,keys[1:],ok)):
            if take:a.append(compare(i,r,prev,current,j))
    t=pd.DataFrame(a)
    t.to_csv(READ/f'{g}-{MODES[j]}.csv',index=False,float_format='%.17g')
    d=t.groupby('person').mean()
    assert len(d)==hold.SETS[g][0]
    meta=dict(panel=g,route=MODES[j],updates=len(t),events=t.events.sum())
    # All longitudinal contrasts average eligible updates within person first.
    info=dict(**meta,people=len(d),ba=d.ba.mean(),errors=t.failed.sum(),reviews=t.alert.sum(),
           detected=t.detected.sum(),false_alerts=t.alert.sum()-t.detected.sum(),first_error=d.failed.mean(),
           review_rate=d.alert.mean(),detection_rate=d.detected.mean(),tied=t.tie.sum())
    info['random_detected']=sum(v.failed.mean()*v.alert.sum()for _,v in t.groupby('first'))
    info['missed']=info['errors']-info['detected']
    z=d.mean();changes=dict(**meta,people=len(d),inner=z['product'],
          cosine=z['product']/np.sqrt(z.change_power*z.error_power),predicted_square=z.change_power,
          measured_square=z.error_power,projected_inner=z.projected_product,projected_square=z.projected_power,
          contribution=2*z.projected_product-z.projected_power,clipped=int(t.clipped.sum()))
    rows=[]
    for where in ['full','first']:
        for ours,control in CONTROL:
            x=d[where+'_'+ours]
            y=d[where+'_'+control]
            rows.append(dict(**meta,window=where,method=ours,control=control,loss=x.mean(),baseline=y.mean(),
                              **stats(y-x,685)))
    return info,changes,rows


def main():
    verify();READ.mkdir(exist_ok=True)
    a,b,c=zip(*[process(g,j)for g in hold.SETS for j in range(2)])
    cols=[r for d in c for r in d]
    pri=[r for r in cols if r['window']=='full']
    assert len(pri)==16
    finish(685,pri)
    tab(685,'first',[{k:v for k,v in r.items()if k!='p_sign'}for r in cols if r['window']=='first'])
    tab(685,'operating',a);tab(685,'changes',b)
    x=pd.read_csv(ROOT/'results/S685/primary.csv')
    print(x[['panel','route','method','control','loss','baseline','mean','lo','hi','holm']].round(5).to_string(index=False))


if __name__=='__main__':main()

"""S233. Tie-aware within-cell predictions across ROIs and times."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from iackd_factors import KEY,ROOT,cohorts,estimates,tests
from iackd_validate import files
from iackd_native import ROI,BANDS,PHASE
from motion_ranks import correlations
from paired_movement import adjacent,predict

def energies(v,phase,roi,bands):
    d={}
    for b in bands:
        for c in roi:
            for p in phase:
                a=v[:,phase.index(p),bands.index(b),roi.index(c)]
                d[b+'_'+c+'_'+p]=a.mean(axis=1)
    return pd.DataFrame(d)
def matrices(base,x):
    signals=[]
    for k,t in x.groupby(KEY):
        p,_=files(base,k)
        with np.load(p)as z:
            s=energies(z['energy'],PHASE,ROI,BANDS)
            signals.append(s.assign(**dict(zip(KEY,k)),event=t.event.values))
    return pd.concat(signals,ignore_index=True)

METHOD=['beta_central_H','beta_front_H','beta_parietal_H','mu_central_H','high_central_H','beta_central_A','beta_central_R']
def main(base):
    private=base/'s233';private.mkdir(exist_ok=True)
    out=ROOT/'results/S233';out.mkdir(exist_ok=True)
    x=pd.read_csv(base/'s227/features.csv',float_precision='round_trip')
    f=matrices(base,x)
    f.to_csv(private/'energy.csv',index=False)
    # Replace S227 lateral contrasts with mean bilateral powers.
    x=x.drop(columns=[k for k in x if k.startswith(('beta_','mu_'))])
    x=x.merge(f,on=KEY+['event'],validate='one_to_one')
    kin=pd.read_csv(base/'s232/motion.csv',float_precision='round_trip').rename(columns={'trial':'lm_trial'})
    pulses=pd.read_csv(base/'s226/pulses.csv')
    good=pulses[pulses.code==66][KEY+['tick']].rename(columns={'tick':'end'})
    good['end']+=54
    fields=[k for k in f if k.endswith(('_A','_R','_H'))]
    rows=[];rank=[];pairs=[]
    for name,u in cohorts(base,x):
        if not name.startswith('raw'):continue
        z=u[u.r_hit&u.beta].merge(good,on=KEY+['end'],validate='one_to_one')
        m=z.merge(kin,on=KEY+['lm_trial'],validate='one_to_one')
        d=m.dropna(subset=[k for k in kin if k not in KEY+['lm_trial']])
        a,b=adjacent(d,KEY+['ds','dc'],'lm_trial')
        for label in ['velocity_H','travel_H','displacement_H']:
            p=predict(a,b,label,fields)
            p['person']=a.person
            w=p.groupby('person')[fields].mean()
            w['n']=p.groupby('person').size()
            rows.append(w.reset_index().assign(cohort=name,outcome=label))
            v=correlations(d,KEY+['ds','dc'],{k:(label,k) for k in fields})
            rank.append(v.assign(cohort=name,outcome=label))
            if label=='velocity_H':
                pairs.append(pd.concat([a[KEY+['lm_trial','ds','dc']],b[['lm_trial']].rename(columns={'lm_trial':'second'}),
                                        p[fields]],axis=1).assign(cohort=name))
    t=pd.concat(rows,ignore_index=True);r=pd.concat(rank,ignore_index=True)
    t.to_csv(private/'people.csv',index=False);r.to_csv(private/'rank.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(private/'pairs.csv',index=False)
    z=estimates(t.groupby(['cohort','outcome']),fields,['n'])
    z.to_csv(out/'ordinal.csv',index=False)
    estimates(r.groupby(['cohort','outcome']),fields,['n']).to_csv(out/'rank.csv',index=False)
    sel=lambda w:w[(w.cohort=='raw_frame')&(w.outcome=='velocity_H')]
    primary=sel(t)
    hist=pd.read_csv(base/'s232/people.csv');hist=hist[(hist.cohort=='raw_frame')&(hist.metric=='velocity')]
    np.testing.assert_allclose(sel(r).beta_central_H,hist.mean_H,rtol=0,atol=1.e-10)
    w=tests(primary,{name:primary[METHOD[0]]-(.5 if j==0 else primary[name]) for j,name in enumerate(METHOD)})
    w.to_csv(out/'tests.csv',index=False)
    print(z[z.schedule=='all'][['keys','people','n']+METHOD].round(4).to_string(index=False))
    print(w[['test','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))

"""S229. Past-only HEOG signs and experimental sequence design."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from iackd_eye import calibrated,supported
from iackd_factors import ROOT,KEY,cohorts,tests,estimates

MEASURES=['screen','hand_motion','oracle_screen','previous_screen','uniform','uniform_error','table_screen','zero']
def credit(a,b):return .5*(1+np.sign(a)*np.sign(b))

def past(d,order='true',complete=False):
    allrows=[]
    for k,g in d.groupby(KEY):
        idx='lm_trial' if order=='true' else 'event'
        v={getattr(x,idx):x for x in g.itertuples()}
        for j,t in v.items():
            slot=j%4
            if j-1 not in v:continue
            u=v[j-1]
            if u.tick>=t.pre:raise ValueError('Overlapping previous observation')
            if complete and not all(h in v for h in range(j-slot,j-slot+4)):continue
            methods={'previous':[u]}
            if slot>0 and all(h in v for h in range(j-slot,j)):
                methods['sum']=[v[h]for h in range(j-slot,j)]
            for m,hist in methods.items():
                vote=-sum(z.vote for z in hist)
                oracle=-sum(z.ds for z in hist)
                base=credit(u.vote,u.ds)
                uniform=.5+(base-.5)/3 if m=='previous' and slot else (.5 if not slot else np.nan)
                out=credit(vote,t.ds)
                allrows.append(dict(**dict(zip(KEY,k)),trial=t.lm_trial,slot=slot+1,method=m,order=order,complete=complete,
                   screen=out,hand_motion=credit(vote,t.action),previous_screen=base,uniform=uniform,uniform_error=out-uniform,
                   oracle_screen=credit(oracle,t.ds),table_screen=credit(vote,t.target),zero=vote==0))
    return pd.DataFrame(allrows)

def aggregate(t):
    keys=['cohort','order','complete','person','method']
    def avg(q,group):
        return q.groupby(keys+group).agg(n=('trial','size'),**{k:(k,'mean') for k in MEASURES}).reset_index()
    u=avg(t,['slot'])
    return pd.concat([u,avg(t[t.slot>1],[]).assign(slot=0)],ignore_index=True)

def main(base):
    out=ROOT/'results/S229';out.mkdir(exist_ok=True);private=base/'s229';private.mkdir(exist_ok=True)
    x=pd.read_csv(base/'s227/features.csv',float_precision='round_trip')
    data=[]
    for name,d in cohorts(base,x):
        u=pd.concat([calibrated(g,'HEOG_prepare')[0] for p,g in d[d.eye].groupby('person')if supported(g)])
        for order,complete in [('true',False),('true',True),('tsv',False)]:
            data.append(past(u,order,complete).assign(cohort=name))
    a=pd.concat(data,ignore_index=True);a.to_csv(private/'scores.csv',index=False)
    t=aggregate(a);t.to_csv(private/'people.csv',index=False)
    z=estimates(t.groupby(['cohort','order','complete','method','slot']),MEASURES,['n'])
    z.to_csv(out/'estimates.csv',index=False)
    main=t[(t.cohort=='clock')&~t.complete&(t.order=='true')]
    q=lambda m,k:main[(main.method==m)&(main.slot==k)].set_index('person')
    u=q('previous',0);four=q('sum',4)
    s=tests(u,dict(within=u.screen-.5,within_minus_palm=u.screen-u.hand_motion,
        within_minus_boundary=u.screen-q('previous',1).screen,fourth=four.screen-.5,fourth_minus_palm=four.screen-four.hand_motion))
    s['interpretation']='descriptive_only_fixed_order'
    s.to_csv(out/'tests.csv',index=False)
    print(z[z['keys'].str.startswith('clock.true.False')&z.schedule.eq('all')].round(4).to_string(index=False))
    print(s[['test','n','estimate','lo','hi','holm_p','holm_sign_p']].round(4).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))

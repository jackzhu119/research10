"""S374. Verify independently simulated full-menu assignment laws."""
from io import StringIO
import tempfile,subprocess
from pathlib import Path
from math import comb,log2
import pandas as pd
import numpy as np
from measure_source import ROOT
def run():
    out=ROOT/'results/S374';out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory()as d:
        p=d+'/physical'
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-O3',str(ROOT/'src/physical_tour.cpp'),'-o',p],check=True)
        s=subprocess.check_output([p],text=True)
    h=pd.read_csv(StringIO(s))
    t=pd.read_csv(ROOT/'results/S365/tour.csv')
    errors=[]
    for r in (10,12):
        v=t[(t.intervals==128)&(t.quota==r)].iloc[0]
        for row in h[h.r==r].itertuples():
            n=8*r;name=row.order
            key={'uniform':'shuffle','reserved':'reserved','single':'single','pair':'pair'}[name]
            if row.metric=='pair':
                y=v['feasible'if name=='pair'else key+'_pair']
            elif row.metric=='guess'and name!='pair':y=v[key+'_guess']
            elif row.metric=='menu'and name!='pair':y=v[key+'_coverage']*(n-1)
            elif row.metric=='entropy'and name in ['uniform','reserved']and row.bits=='shuffle':
                y=v['log_paths'if name=='uniform'else'log_reserved']+4*log2(comb(2*r,r))
            else:continue
            assert abs(row.mean-y)<=6*row.se+1.e-8,(row,y)
            errors.append(dict(r=r,order=name,bits=row.bits,metric=row.metric,sim=row.mean,
               exact=y,error=row.mean-y,se=row.se))
    h.to_csv(out/'laws.csv',index=False)
    x=pd.DataFrame(errors);x.to_csv(out/'expected.csv',index=False)
    print('checks',len(x),'largest MC z',abs(x.error/x.se).max())
    print(h[h.metric=='physical'][['r','order','bits','mean','se','vs_reserved','vs_uniform','vs_bits']].round(5).to_string(index=False))
    b=pd.read_csv(ROOT/'results/S357/coverage.csv')
    rows=[]
    for z in b[(b['sample']=='all_unique')&b.method.isin(['physical','congruency'])].itertuples():
        n=int(z.positions/(z.n*4));r=n//8
        u=h[(h.r==r)&(h.bits=='shuffle')&(h.order=='reserved')].set_index('metric')
        w=u.loc['physical'if z.method=='physical'else'pair']
        c=u.loc['full'if z.method=='physical'else'menu']
        rows.append(dict(study=z.study,method=z.method,blocks=z.n*4,n=n,
              observed=z.weight/(z.n*4),simulation=w['mean'],coverage=z.coverage,
              simulated_coverage=c['mean']/n))
    a=pd.DataFrame(rows)
    a.to_csv(out/'transport.csv',index=False);print(a.round(5).to_string(index=False))
if __name__=='__main__':run()

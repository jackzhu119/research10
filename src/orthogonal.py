"""S11. Orthogonal-axis history in natural four-goal runs. No feature fitting."""
import sys
from pathlib import Path
import hashlib,json
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
import numpy as np
import pandas as pd
from stats_common import describe,holm
R=['person','session','run']
def read_one(args):
    # Import archived code only for the native-file route.
    from s8_source import load_trial,sampling_rate
    from s8_timing import sample
    from validate_mat import direct
    root,person,v=args
    folder='S8Source' if v==5 else 'S10Source'
    name=f'S{person}_Session_{v}'
    with ZipFile(root/folder/(name+'-Clock-and-Cursor.zip')) as z:
        m=json.loads(z.read('Provenance.json'))
        assert m['person']==person and m['visit']==v
        a={}
        for k,h in m['source_fields_sha256'].items():
            data=z.read(k+'.miMATRIX')
            assert hashlib.sha256(data).hexdigest()==h
            a[k]=sampling_rate(data,b'MATLAB 5.0 MAT-file')
    b=load_trial(name+'.mat',root/'StiegerEvents/StiegerEvents-Later.zip')
    assert hashlib.sha256(b).hexdigest()==m['native_trialdata_sha256']
    assert a['SRATE']==1000
    t=direct(b)
    records=[]
    for i,r in enumerate(t.itertuples()):
        if r.tasknumber!=3:continue
        y=int(r.targetnumber);u=0 if np.isnan(r.targethitnumber) else int(r.targethitnumber)
        assert y in (1,2,3,4) and u in (0,1,2,3,4)
        assert (u==0)==np.isnan(r.result) and (u==y)==(r.result==1)
        e=int(r.resultind)-1
        clk=a['time'][i].ravel()
        assert 4000<e<len(clk) and e==r.resultind-1
        assert np.array_equal(clk,np.arange(len(clk))-2000)
        row=dict(person=person,session=v,run=int(r.runnumber),native_index=i,Y=y,U=u,
                 end_ms=e-4000,artifact=int(r.artifact))
        for c in 'xy':
            pos=a['position'+c][i].ravel()
            assert len(pos)==len(clk) and not np.isfinite(pos[:4000]).any()
            val,ms,cap,status=sample(pos,e,'1000')
            row[c]=2*(val-.5)
            row[c+'_ms']=ms
            row[c+'_cap']=cap
        records.append(row)
    return records

def read_all(root,visits,persons):
    with ProcessPoolExecutor(max_workers=3) as ex:
        d=pd.DataFrame([r for b in ex.map(read_one,[(root,p,v) for v in visits for p in persons]) for r in b])
    d=d.sort_values(R+['native_index']).reset_index(drop=True)
    g=d.groupby(R)
    assert g.native_index.diff().dropna().eq(1).all()
    assert len(d)==len(visits)*len(persons)*150 and g.size().eq(25).all()
    d['slot']=g.cumcount()+1
    d['prior']=g.Y.shift().fillna(0).astype(int)
    return d

def get_edges(d,c,lag=1,mode='primary'):
    plus,minus=(1,2) if c=='x' else (3,4)
    # Form original edges before eligibility. Never close gaps.
    ok=~d.Y.isin([plus,minus])&d[c].notna()
    if mode=='both_uncapped':ok &= d[c+'_cap'].eq(0)
    e=d[ok].copy()
    e['wrong']=(e.U==plus).astype(int)-(e.U==minus).astype(int)
    groups=R+['Y']+(['prior'] if mode=='prior_matched' else [])
    g=e.groupby(groups)
    e['n']=g.Y.transform('size')
    e['cell']=g.ngroup()
    left=e.index[(e.slot<=25-lag)&(e.index+lag).isin(e.index)].to_numpy()
    right=left+lag
    a=e.loc[left];b=e.loc[right]
    assert (a[R].values==b[R].values).all()
    z=a[R].copy()
    z['count']=1
    z['previous_wrong']=a.wrong.abs()
    z['next_wrong']=b.wrong.abs().values
    z['capped_either']=np.maximum(a[c+'_cap'].values,b[c+'_cap'].values)
    same=a.cell.values==b.cell.values
    n=a.n.values
    assert (n[same]>1).all()
    for j,k,name in [(c,c,'motion'),(c,'wrong','side'),('wrong',c,'reverse')]:
        first=g[j].transform('mean').loc[left].values
        second=g[k].transform('mean').loc[right].values
        expect=first*second
        cross=(e[j]*e[k]).groupby(e.cell).transform('mean').loc[left].values
        expect[same]=(n[same]*expect[same]-cross[same])/(n[same]-1)
        z[name+'_observed']=100*a[j].values*b[k].values
        z[name+'_reference']=100*expect
        z[name]=z[name+'_observed']-z[name+'_reference']
    z['time_difference']=z.side-z.reverse
    return z

def score(data,out):
    rows=[];counts=[]
    for c in 'xy':
        for mode in ['primary','both_uncapped','prior_matched']:
            for lag in (range(1,7) if mode=='primary' else [1]):
                z=get_edges(data,c,lag,mode)
                counts.append(dict(axis=c,mode=mode,lag=lag,n=len(z),unique_people=z.person.nunique(),
                   earlier_wrong=z.previous_wrong.sum(),later_wrong=z.next_wrong.sum(),capped=z.capped_either.sum()))
                p=z.groupby('person').mean()
                assert len(p)==data.person.nunique()
                for k in ['motion','side','reverse','time_difference']+([] if lag>1 else ['motion_observed','motion_reference','side_observed','side_reference']):
                    rows.append(dict(axis=c,lag=lag,mode=mode,measure=k,
                        primary=(lag==1 and mode=='primary' and k in ('motion','side')),**describe(p[k])))
    tab=pd.DataFrame(rows)
    assert tab.primary.sum()==4
    tab.loc[tab.primary,'holm']=holm(tab.loc[tab.primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    tab.to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'support.csv',index=False)
    print(tab[(tab.lag==1)&tab.measure.isin(['motion','side','time_difference'])][['axis','mode','measure','estimate','lo','hi','positive','holm']].round(4).to_string(index=False))
if __name__=='__main__':
    root,cache,out=map(Path,sys.argv[1:4])
    d=read_all(root,[5,6,7],range(1,63))
    d.to_csv(cache,index=False,float_format='%.17g')
    print(d.groupby('session')[['x','y']].count())
    assert d[['x','y']].isna().sum().tolist()==[45,160]
    score(d,out)

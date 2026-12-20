"""Read native session clocks under the S8 rules. Requires the restored S8 code in PYTHONPATH."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from zipfile import ZipFile
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from s8_source import load_trial,sampling_rate
from s8_timing import sample
from validate_mat import direct

def process(arg):
    root,person,v=arg
    p=root/('S8Source' if v==5 else 'S10Source')/f'S{person}_Session_{v}-Clock-and-Cursor.zip'
    with ZipFile(p) as z:
        m=json.loads(z.read('Provenance.json'))
        assert m['person']==person and m['visit']==v
        assert m['source']['name']==f'S{person}_Session_{v}.mat'
        a={}
        for k,h in m['source_fields_sha256'].items():
            data=z.read(k+'.miMATRIX')
            assert sha256(data).hexdigest()==h
            a[k]=sampling_rate(data,b'MATLAB 5.0 MAT-file')
    b=load_trial(m['source']['name'],root/'StiegerEvents/StiegerEvents-Later.zip')
    assert sha256(b).hexdigest()==m['native_trialdata_sha256']
    t=direct(b)
    assert a['SRATE']==1000 and len(t)==len(a['time'])==len(a['positionx'])==len(a['positiony'])
    records=[]
    for i,r in enumerate(t.itertuples()):
        if r.tasknumber==3:continue
        assert r.tasknumber in [1,2]
        lr=r.tasknumber==1
        sign={1:1,2:-1} if lr else {3:1,4:-1}
        y=sign[r.targetnumber]
        u=0 if np.isnan(r.targethitnumber) else sign[r.targethitnumber]
        assert (u==0)==np.isnan(r.result) and (u==y)==(r.result==1) and (u==-y)==(r.result==0)
        clock=a['time'][i].ravel()
        pos=a['positionx' if lr else 'positiony'][i].ravel()
        e=int(r.resultind)-1
        assert len(pos)==len(clock) and 4000<e<len(clock) and e==r.resultind-1
        assert np.array_equal(clock,np.arange(len(clock))-2000)
        active=np.isfinite(pos)
        assert not active[:4000].any() and np.nanmin(pos)>=0 and np.nanmax(pos)<=1
        record=dict(axis='LR' if lr else 'UD',person=person,session=v,run=int(r.runnumber),
            native_index=i,Y=y,U=u,artifact=int(r.artifact),trialnumber=int(r.trialnumber),end_ms=e-4000)
        for h in (40,1000):
            val,ms,cap,status=sample(pos,e,str(h))
            record[str(h)]=np.sign(val-.5)
            record['cap'+str(h)]=cap
            record['ms'+str(h)]=ms
            record['status'+str(h)]=status
            if h==1000:record['X']=2*(val-.5)
        records.append(record)
    return records

def main(root,out,vv):
    args=[(root,i,v) for v in vv for i in range(1,63)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        df=pd.DataFrame([row for batch in pool.map(process,args) for row in batch])
    keys=['axis','person','session','run']
    df=df.sort_values(keys+['native_index']).reset_index(drop=True)
    g=df.groupby(keys)
    df['slot']=g.cumcount()+1
    df['previous_Y']=g.Y.shift().fillna(0).astype(int)
    out.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(out,index=False,float_format='%.17g')
    print(df.groupby(['session','axis']).agg(trials=('Y','size'),people=('person','nunique'),observed=('X','count'),capped=('cap1000','sum'),early=('40','count')))
    print('run sizes',g.size().value_counts().to_dict())
    assert g.native_index.diff().dropna().eq(1).all()
    if 5 in vv:
        prev=pd.read_csv(root/'S8/paths.csv.gz',dtype={'h':str},float_precision='round_trip')
        a=prev[prev.h=='1000'].sort_values(keys+['slot'])
        x=df[df.session==5]
        assert np.array_equal(a[keys+['slot','Y','U']].values,x[keys+['slot','Y','U']].values)
        np.testing.assert_allclose(a.distance.values,x.X.values,atol=1e-12,rtol=0)
    assert g.size().eq(25).all() and len(df)==18600*len(vv)
    assert df[['X','40','1000']].notna().all().all()
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),list(map(int,sys.argv[3:])))

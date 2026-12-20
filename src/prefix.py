"""S15. Exact 40 ms grid of logged positions. All data files outside repository."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, hashlib, json
from zipfile import ZipFile
import numpy as np
import pandas as pd
import orthogonal, bounds

def verify(root, visits):
    names=[]
    for v in visits:
        a=root/('S8Source' if v==5 else 'S10Source')
        files=sorted(a.glob(f'S*_Session_{v}-Clock-and-Cursor.zip'))
        assert len(files)==(62 if v<=7 else 41)
        names.extend([(v,int(f.name.split('_')[0][1:]),f) for f in files])
    groups=[set(p for v,p,_ in names if v==k) for k in visits]
    assert all(g==set(range(1,63)) for k,g in zip(visits,groups) if k<=7)
    assert all(g==groups[-1] for k,g in zip(visits,groups) if k>7)
    return names

def one(args):
    from s8_source import sampling_rate,load_trial
    from validate_mat import direct
    root,(v,p,zpath)=args
    name=f'S{p}_Session_{v}.mat'
    with ZipFile(zpath) as z:
        m=json.loads(z.read('Provenance.json'))
        assert m['source']['name']==name
        a={}
        for k,expected in m['source_fields_sha256'].items():
            blob=z.read(k+'.miMATRIX')
            assert hashlib.sha256(blob).hexdigest()==expected
            a[k]=sampling_rate(blob,b'MATLAB 5.0 MAT-file')
    b=load_trial(name,root/'StiegerEvents/StiegerEvents-Later.zip')
    assert hashlib.sha256(b).hexdigest()==m['native_trialdata_sha256']
    t=direct(b)
    assert a['SRATE']==1000 and len(t)==len(a['time'])==len(a['positionx'])==len(a['positiony'])
    d=[]
    for i,r in enumerate(t.itertuples()):
        if r.tasknumber!=3: continue
        y=int(r.targetnumber)
        u=0 if np.isnan(r.targethitnumber) else int(r.targethitnumber)
        assert y in range(1,5) and u in range(5)
        assert (u==0)==np.isnan(r.result) and (u==y)==(r.result==1)
        e=int(r.resultind)-1
        clk=a['time'][i].ravel()
        assert e>4000 and e<len(clk) and e==r.resultind-1
        assert np.array_equal(clk,np.arange(len(clk))-2000)
        q=np.full((26,2),np.nan)
        grid=np.arange(4000,5001,40)
        usable=grid<e
        for j,c in enumerate('xy'):
            x=a['position'+c][i].ravel()
            assert len(x)==len(clk) and not np.isfinite(x[:4000]).any()
            q[usable,j]=2*(x[grid[usable]]-.5)
        d.append(((p,v,int(r.runnumber),i,y,u,e-4000,int(r.artifact)),q))
    assert len(d)==150
    return d

def prepare(root,cache,out):
    names=verify(root,range(5,12))
    ids=sorted(p for v,p,_ in names if v==8)
    assert len(set(ids))==41
    scheduling=sorted([(v,p,k) for v,p,k in names if (p in ids)==(v>7)])
    assert len(scheduling)==21*3+41*4
    with ProcessPoolExecutor(max_workers=3) as ex:
        rows=[x for l in ex.map(one,[(root,f) for f in scheduling]) for x in l]
    m=np.asarray([r for r,x in rows],int)
    q=np.asarray([x for r,x in rows])
    assert len(m)==34050
    cache.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(cache/'prefix.npz',keys=m,points=q)
    late=orthogonal.read_all(root,[8,9,10,11],ids)
    late.to_csv(cache/'late.csv',index=False,float_format='%.17g')
    # The uncapped 1000 ms observation must agree with the other path reader.
    j=m[:,1]>7
    key=['person','session','run','native_index','Y','U','end_ms','artifact']
    t=pd.DataFrame(m[j],columns=key)
    t[['a','b']]=q[j,-1,:]
    chk=t.merge(late,on=key,validate='one_to_one',how='outer',indicator=True)
    assert chk._merge.eq('both').all()
    for label,c in zip('ab','xy'):
        s=chk.end_ms>1000
        np.testing.assert_array_equal(chk.loc[s,label].to_numpy(),chk.loc[s,c].to_numpy())
        assert chk.loc[~s,label].isna().all()
    orthogonal.score(late,out/'extension')
    bounds.evaluate(late,out/'extension')
    receipt=json.loads((root/'S10Source/receipt-8-9-10-11.json').read_bytes())
    assert len(receipt)==164 and all(r['verified'] for r in receipt)
    (out/'source_fields.json').write_text(json.dumps([{k:r[k] for k in ('name','verified','fields','method')} for r in receipt],indent=2)+'\n')

if __name__=='__main__':prepare(*map(Path,sys.argv[1:4]))

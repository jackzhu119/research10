"""S765: state encoding audit, no response-dependent format selection."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from grid_states import OUT as STATE
from panel_clock import (ROOT,BASE,tab,inputs,truth,frame,name,rows,verify,digest,TIMES)
from grid_identity import encoding
from stop_clock import clocks
from layout_readout import paired,correct

SAVE=BASE/'s765grid'


def check(r):
    t=frame(r)
    g=r['panel']
    if r['phase']!='Test':return []
    assert t.valid.all()and t.coordinate_known.all()
    proxy=g in 'ALO'
    if proxy:
        with np.load(name(r,STATE))as z:
            h,w=int(z['nrow']),int(z['ncol'])
            c=z['first'];assert z['spans']and z['missing']==0
            assert z['sha256'].item()==r['sha256']
            codes,rr,cc=c[:,:3].T
            u=encoding(codes,rr,cc,h,w)
            assert u['mode']=='quotient'
            for idx,f in [(3,'ordinary'),(4,'quotient')]:np.testing.assert_array_equal(c[:,idx],u[f])
            np.testing.assert_array_equal(c[:,5],~u['valid_position'])
            assert z['active'][4]==int(z['ticks'])
            assert np.array_equal(codes,t.code.values+1)
            assert np.array_equal(t.coordinate_mismatch,~u['ordinary'])
            coord=u['coordinate_code']
            assert np.array_equal(coord,np.where(codes==h*w,0,codes+1))
    else:
        # Only compare the archived row-major consistency certificate. No
        # manufacturing a second coordinate series from the numeric code.
        assert not t.coordinate_mismatch.any()
        codes=t.code.values+1
        coord=None
    y,b=truth(r)
    assert len(y)==len(t)
    if g=='O':
        v=inputs(r)
        assert v['rate']==256 and t.exposures.nunique()==1
        np.testing.assert_array_equal(v['mask'][np.arange(len(b)),y[v['trial']]],b)
    answer=[]
    for j,target in enumerate(y):
        item=dict(panel=g,person=r['person'],session=r['session'],condition=r['condition'],
              file=r['index'],index=j,numeric=int(codes[j]==target+1),
              mismatch=int(t.coordinate_mismatch[j]),flashes=int(t.exposures[j]))
        if coord is not None:
            item.update(invalid=int(coord[j]==0),coordinate=int(coord[j]==target+1),
                  gain=int(coord[j]==target+1 and codes[j]!=target+1),
                  loss=int(coord[j]!=target+1 and codes[j]==target+1))
        if g=='O':
            use=v['trial']==j
            m=v['mask'][use];tick=v['tick'][use]
            k,z,p=clocks(m,tick,int(t.end[j]),256)
            assert k==len(tick)-7 and np.all(np.diff(tick)==32)
            for label,ix in [('cue',target),('numeric',codes[j]-1)]:
                for metric,q in [('membership',z),('credit',p)]:
                    for x,l in enumerate(['nominal','same','last','first','uniform']):
                        item['_'.join((label,metric,l))]=q[x,ix]
        answer.append(item)
    return answer


def main():
    todo=[]
    for g in 'ALOJH':
        verify(g)
        r=rows(g)
        if g in 'ALO':
            s=pd.read_csv(ROOT/f'results/S758/codes_{g}.csv').iloc[0]
            assert digest([name(a,STATE)for a in r])==s.to_dict()
        todo+=r
    with ProcessPoolExecutor(3)as pool:
        data=pd.DataFrame([s for t in pool.map(check,todo,chunksize=6)for s in t])
    SAVE.mkdir(exist_ok=True);f=SAVE/'commands.csv';data.to_csv(f,index=False)
    assert len(data)==990+1404+1202+1926+1812
    result=[];est=[];test=[]
    for (g,c),r in data.groupby(['panel','condition']):
        a=r.groupby('person').mean(numeric_only=True)
        meta=dict(panel=g,condition=c,participants=len(a),commands=len(r),
             files=r.file.nunique(),sensitivity=int(g in 'ALO'))
        row=dict(**meta,conflict=r.mismatch.sum(),numeric_hits=r.numeric.sum(),numeric_mean=a.numeric.mean())
        if g in 'ALO':
            row.update(off_grid=r.invalid.sum(),coordinate_hits=r.coordinate.sum(),
                 hits_lost=r.loss.sum(),hits_gained=r.gain.sum(),
                 coordinate_mean=a.coordinate.mean(),change=(a.coordinate-a.numeric).mean(),
                 coordinate_given_valid=r.coordinate.sum()/(len(r)-r.invalid.sum()))
        result.append(row)
        if g!='O':continue
        for key in ['cue','numeric']:
            for typ in ['membership','credit']:
                labels=['nominal','same','last','first','uniform']
                b=a[['_'.join((key,typ,j))for j in labels]].copy();b.columns=labels
                v=dict(**meta,endpoint=key,metric=typ,**b.mean().to_dict(),**paired(b.nominal-b.same,765))
                if key=='cue':test.append(v.copy())
                v.pop('p');est.append(v)
    assert len(test)==4
    correct(test)
    s=pd.DataFrame(result)
    for k,r in [('state',result),('primary',test),('sensitivity',est),('readout',[digest([f])])]:tab(765,k,r)
    print(s.groupby('panel')[['commands','conflict','numeric_hits','coordinate_hits','off_grid',
        'hits_lost','hits_gained']].sum(min_count=1).to_string())
    print(pd.DataFrame(test)[['condition','metric','nominal','same','n','change','lo','hi','holm']].round(5).to_string(index=False))


if __name__=='__main__':main()

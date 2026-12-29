"""S595. Verify the emitted sets, the independent lower bound and the schedules.

From a clean results/S595 and with SHM pointing at RAM:
  mkdir -p results/S595 "$SHM"/s595work
  g++ -std=c++17 -O3 -march=native audit/space_bound.cpp -o "$SHM"/counter
  g++ -std=c++17 -O3 -march=native audit/torus_pack.cpp -o "$SHM"/pack
  "$SHM"/counter > results/S595/symmetry.csv
  for i in 0 1; do "$SHM"/pack "$i" > "$SHM"/s595work/All"$i"; done
  PYTHONPATH=src python audit/board_certificate.py

Counts are sets admitting at least one linear ordering, one orientation
per symmetry class. There are two axial and two diagonal directions.
Within the eligible class they never double count a board: two distinct
order-three subgroups would generate a group of nine translations. Its
orbits on the 12 flashes cannot all have size nine, forcing at least
one flash fixed by some order-three translation, ruled out below.
"""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from speller_layout import base,metrics
from spatial_speller import family,spatial
from openbmi_table import codebook


def recheck(k):
    raw=np.fromfile(BASE/'s595work'/('All'+str(k)),dtype=np.uint64).reshape(-1,12)
    sets=np.sort(raw,axis=1)
    n=len(raw)
    assert len(np.unique(sets,axis=0))==n and (sets[:,-1]<1<<36).all()
    assert np.all(sets[:,1:]>sets[:,:-1])
    shift=np.arange(36,dtype=np.uint64)
    tr=((shift//6+2*k)%6)*6+(shift%6+2)%6
    # Evaluate every unordered board pair using a direct integer weight table.
    i,j=np.triu_indices(36,1)
    r,c=abs(i//6-j//6),abs(i%6-j%6)
    r,c=np.minimum(r,6-r),np.minimum(c,6-c)
    near=np.maximum(r,c)<=1
    w=np.zeros(len(i),int)
    for a,b in [(0,4),(1,3),(2,1)]:
        w[((r==2)&(c==a))|((r==a)&(c==2))]=b
    assert [sum(w==x)for x in (4,3,1)]==[72,144,72]
    low=10**6;freq={}
    for start in range(0,n,2000):
        x=raw[start:start+2000]
        v=((x[:,:,None]>>shift)&1).astype(np.int8)
        assert (v.sum(2)==6).all()and (v.sum(1)==2).all()
        # No cell repeats in a window of three.
        assert not np.any(x[:,:-1]&x[:,1:])and not np.any(x[:,:-2]&x[:,2:])
        changed=v.astype(np.uint64)@(np.uint64(1)<<tr)
        assert np.array_equal(np.sort(changed,axis=1),np.sort(x,axis=1))
        assert not np.any(changed==x)
        pairs=(v.transpose(0,2,1)@v)[:,i,j]
        assert pairs.max()==1 and not np.any(pairs[:,near])
        cost=pairs@w
        low=min(low,int(cost.min()))
        for score,num in zip(*np.unique(cost,return_counts=True)):
            freq[int(score)]=freq.get(int(score),0)+int(num)
    return n,low,freq


def certify():
    data=pd.read_csv(ROOT/'results/S595/symmetry.csv')
    out=[];hist=[]
    for k,t in enumerate(['axis','diagonal']):
        n,m,histogram=recheck(k)
        rows=data[data['class']==t]
        assert list(rows.fixed_slots)==[0,3,6]and list(rows.ordered)==[n,0,0]
        assert list(rows.minimum_weight)==[m,-1,-1]and m==336
        out.append(dict(symmetry=t,sets_one_direction=n,directions=2,
                sets_two_directions=2*n,minimum_weight=m,minimum_weight_five=5*m,
                cap_two_budget=2*(4*72+3*144+72),shortfall=5*m-1584,
                min_forced_triples_if_capped_at_three=(5*m-1584+3)//4,
                upper_distance=20-2*3))
        hist.extend(dict(symmetry=t,weight=x,sets=h)for x,h in sorted(histogram.items()))
    tab(595,'limits',out)
    tab(595,'weights',hist)
    print(pd.DataFrame(out).to_string(index=False))


def boards():
    out=[];prefix=[]
    samples=[('Lee_fixed',[codebook()]),('S587_before_permutation',[base()])]
    samples.extend((mode,family(mode))for mode in ('sides','all'))
    for name,items in samples:
        for j,m in enumerate(items):
            hdr=dict(layout=name,map_index=j)
            out.append({**hdr,**spatial(m)})
            for k in range(1,6):
                p=metrics(m[:12*k],6)
                prefix.append({**hdr,**p})
    tab(595,'layout',out);tab(595,'prefix',prefix)
    print(pd.DataFrame(out).groupby('layout').mean().T.round(3).to_string())


if __name__=='__main__':
    certify()
    boards()

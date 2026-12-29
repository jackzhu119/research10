"""S595. Two spatially constrained 6-by-6 speller schedules.

sides: no simultaneous horizontal or vertical neighbors, min distance 16.
all: also no simultaneous diagonal neighbors, min distance 14. The second
bound applies to the periodic class below. We make no claim of superiority
on people, of fixing near-target distraction, or about arbitrary layouts.

For all, each sequence as a set is invariant under an order-three
translation of the torus. Give an unordered pair of cells weight 4, 3 or
1 when the sorted toroidal axial distances (larger first) are (2,0),
(2,1) or (2,2). Set all other weights to 0. The numbers of these pairs
are 72, 144 and 72. Independent exhaustive checks in audit/space_bound.cpp
and audit/torus_pack.cpp give weight >=336 for every eligible sequence
with 12 size-six flashes, unique two-flash codes and slot gap >=3.
Hence the total must be >=1680. If no pair co-flashed more than twice,
the total could be at most 2*(4*72+3*144+72)=1584. Thus at least one
pair has distance <=20-2*3=14. Without diagonals excluded the elementary
bound is 16 since 60*15>630. The provided witnesses attain their bounds.

The 36 maps form a regular action on the 36 fixed physical board cells.
For 'all' this is translation on the torus. For 'sides', advancing a
column through the right edge adds three rows. Verify all maps, do not
arbitrarily permute cells within either schedule. A fresh uniform choice
for each command gives any fixed target the same distribution of full
role sequences as every other target, with marginal probability 1/6 per
rank. This result concerns the hidden assignment, not observers with
the displayed table or copy-text information. Keep the table for scoring.

Research scheduling only. The file lists flashes, not targets. Cells
1..36 are in row-major order. Use a pause between separate commands.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from speller_layout import metrics

# 36-bit masks, least significant bit is the top left, 12 rows per sequence.
BITS={
    'sides':(
        '120010121 200060242 440080484 880100908 101201210 202402420 '
        '404844800 809088001 012111002 024222004 048404048 090808090 '
        '421202002 802404044 004809088 008012111 010024222 060048404 '
        '080090848 101120090 242200120 484440200 908880400 210101801 '
        '00400a064 008054088 502200201 a04400402 0100a8110 408801804 '
        '060110220 811002009 080260440 022005012 140480880 281900100 '
        '004021409 048002812 091004024 122048008 204090050 4081200a0 '
        '850240100 0a0481200 100902440 200204881 401408102 802810204 '
        '0a4004011 108008062 210050084 4200a0108 840100250 0802014a0 '
        '100442900 201884200 402108401 804210802 009421004 052802008 '),
    'all':(
        '000150015 02a004808 804802202 240240140 501015000 0100a002a '
        '088808090 900500900 015000444 20202a001 0a0201220 440480480 '
        '80a010044 02400a009 110040a80 080480150 401222004 012009022 '
        'a80044400 444800900 0011100a8 028024012 100a80401 240501200 '
        '024028024 880202808 140900050 201404401 8080a0280 022012012 '
        '480101500 050044804 202a000a0 00900900a 404440240 110090101 '
        '048802404 004444012 011120088 220280240 088050120 150009010 '
        '402220005 a00900802 101402220 024001501 802014048 480088880 '
        '015020201 802201500 500888040 201402022 090015008 140220090 '
        '400140a02 028090120 002804015 804440088 2a0100440 04800a804 '),
}


def original(mode):
    if mode not in BITS:raise ValueError('Choose sides or all')
    u=np.array([int(t,16)for t in BITS[mode].split()],dtype=np.int64)
    return (u[:,None]>>np.arange(36))&1


def maps(mode):
    if mode not in BITS:raise ValueError('Unknown geometry')
    i=np.arange(36);r,c=np.divmod(i,6)
    x=c[:,None]+c[None,:];y=r[:,None]+r[None,:]
    if mode=='sides':y=y+3*(x//6)
    return (y%6)*6+x%6


def spatial(a):
    if np.shape(a)!=(60,36):raise ValueError('Need a full 60x36 schedule')
    m=metrics(a,6)
    a=np.asarray(a,dtype=int)
    i,j=np.triu_indices(36,1)
    dx=abs(i//6-j//6);dy=abs(i%6-j%6)
    co=(a.T@a)[i,j]
    x=np.minimum(dx,6-dx);y=np.minimum(dy,6-dy)
    d=np.sort(np.stack([x,y]),axis=0)
    w=np.where(d[1]==2,np.array([4,3,1,0])[d[0]],0)
    m.update(side=int(co[dx+dy==1].sum()),diagonal=int(co[(dx==1)&(dy==1)].sum()),
             triple=int((co==3).sum()),toroidal_neighbors=int(co[d[1]==1].sum()),
             pair_weight=int(co@w))
    return m


def verify(a,mode):
    m=spatial(a)
    if mode not in BITS or m['min_gap']<3 or m['side']:
        raise ValueError('Time or side-adjacency violation')
    if m['min_distance']!={'sides':16,'all':14}[mode]:
        raise ValueError('Wrong distance')
    for q in np.split(a,5):
        if metrics(q,6)['distinct']!=36:raise ValueError('Ambiguous sequence')
        if mode=='all':
            z=maps(mode)[14]
            if set(map(tuple,q))!=set(map(tuple,q[:,z])):
                raise ValueError('Order-three symmetry missing')
    if mode=='all'and (m['toroidal_neighbors']or m['pair_weight']<1680):
        raise ValueError('Eight-neighbor or weight certificate violation')
    return m


def family(mode):
    a=original(mode);u=maps(mode)
    if not (np.all(np.sort(u,axis=0)==np.arange(36)[:,None]) and
            np.all(np.sort(u,axis=1)==np.arange(36)[None,:])):
        raise ValueError('Maps do not balance targets')
    batch=np.stack([a[:,h]for h in u])
    for q in batch:verify(q,mode)
    if not np.all(batch.sum(0)==6):raise ValueError('Target role imbalance')
    return batch


def schedule(n,mode,seed=None):
    if not isinstance(n,(int,np.integer))or n<1:raise ValueError('Positive command count needed')
    bank=family(mode)
    rng=np.random.default_rng(seed)
    for ix in rng.integers(36,size=n):
        yield bank[ix].copy()


def export(path,n,mode,seed=None):
    rows=iter(schedule(n,mode,seed))
    first=next(rows)
    from itertools import chain
    with Path(path).open('x',encoding='utf-8',newline='')as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['command','sequence','slot']+[f'option_{q+1}'for q in range(6)])
        for i,grid in enumerate(chain([first],rows),1):
            for j,row in enumerate(grid):
                out.writerow([i,j//12+1,j%12+1,*(np.flatnonzero(row)+1)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Offline 36-option allocation, no target key')
    p.add_argument('output')
    p.add_argument('--mode',choices=sorted(BITS),required=True)
    p.add_argument('--commands',type=int,default=1)
    p.add_argument('--seed',type=int,help='Simulation only. Do not reuse the mapping.')
    a=p.parse_args()
    export(a.output,a.commands,a.mode,a.seed)
    print('validated commands',a.commands)

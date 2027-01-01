"""S743. Restore the first day under the same source and waveform checks."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
import numpy as np,pandas as pd
from return_source import (BASE,MI,LEE,triples,sha,info,phase,retrieve,digest,tab,MOTOR)
from power_lock import load,inspect

INPUT=BASE/'s743inputs'
RAW=BASE/'s743raw'


def names():
    return [(old.replace('-test','-train'),old,prior,end)for old,prior,end in triples(LEE)]


def first(k):
    assert '-1-' in k
    return INPUT/(k+'.npz')


def one(pair):
    a,b=pair
    row,h=info(a)
    assert row==info(b)[0]and h==info(b)[1]
    original=BASE/'s573raw'/MI/row['file']
    path=original if original.exists()else RAW/MI/row['file']
    if path!=original:
        if not RAW.resolve().is_relative_to(BASE.resolve()):raise ValueError('Unsafe scratch')
        assert retrieve((RAW,row))['sha256']==h
    assert h==sha(path) and path.stat().st_size==row['bytes']
    for k in pair:phase(k,path,h,row,first(k))
    gap=verify(b)
    if path!=original:
        assert not path.is_symlink() and path.resolve().is_relative_to(RAW.resolve())and h==sha(path)
        path.unlink()
    return b,gap


def verify(b):
    ref=load(b)
    with np.load(first(b))as z:
        np.testing.assert_array_equal(z['one'],ref['quiet'])
        np.testing.assert_array_equal(z['task'],ref['x'])
        return float(np.max(z['ref']))


def receipt():
    return digest([first(k)for a,b,_,_ in names()for k in [a,b]])


def seal():
    inspect(LEE,664)
    sizes=0;errs=[]
    for a,b,*_ in names():
        verify(b)
        for k in (a,b):
            row,h=info(k)
            with np.load(first(k))as z:
                assert z['sites'].tolist()==MOTOR and z['source'].item()==h
                assert z['quiet'].shape==(10,6,6)and z['one'].shape==(20,6,6)and z['task'].shape==(100,6,6)
                assert z['size'].item()==row['bytes']
                errs.append(z['ref'])
        sizes+=row['bytes']
    assert len(errs)==106 and np.max(errs)<2e-10
    r=dict(panel=LEE,people=len(names()),source_bytes=sizes,checked_records=len(errs),
           largest_error=np.max(errs),identical_tasks=5300,**receipt())
    tab(743,'inputs',[r]);print(r)


if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:
        lo,hi,workers=map(int,sys.argv[1:])
        pairs=[(a,b)for a,b,*_ in names()if lo<=int(a.split('-')[1])<=hi
               and not(first(a).is_file()and first(b).is_file())]
        with ProcessPoolExecutor(workers)as pool:
            things=[pool.submit(one,p)for p in pairs]
            for t in as_completed(things):
                try:print(*t.result(),flush=True)
                except BaseException:
                    for v in things:v.cancel()
                    raise

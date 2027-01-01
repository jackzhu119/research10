"""S745. Official 1.0.0 eye tracker bytes and declared sensor geometry."""
from concurrent.futures import ThreadPoolExecutor
from matrix_replication import objects
from first_order import BASE,ROOT,tab
from external_sources import retrieve,checked
from typing_packets import digest
import pandas as pd
import sys

TAG='on006593'
STAGE=BASE/'s745raw'
DIR=STAGE/TAG
PEOPLE=[i for i in range(1,23)if i!=4]


def raw(i):
    d=f'sub-S{i:03d}'
    return DIR/f'{d}/ses-01/et/{d}_ses-01_task-MatrixCalibration-run-01_eyetracking.tsv'


def rows():
    return [r for r in objects(TAG)if '/et/'in r['file']or r['file'].startswith('sourcedata/')]


def obtain():
    v=rows()
    DIR.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3)as pool:
        requests=[(STAGE,r)for r in v[::-1]]
        for i,t in enumerate(pool.map(retrieve,requests)):print(i+1,len(requests),t['bytes'],flush=True)


def seal(write=False):
    v=rows();paths=[DIR/r['file']for r in v]
    assert set(paths)==set(raw(i)for i in PEOPLE)|set((DIR/'sourcedata/bcipy_metadata').glob('*'))
    for row,path in zip(v,paths):checked(path,row)
    result=[dict(source=TAG,eye_files=len(PEOPLE),**digest(paths))]
    if write:tab(745,'source',result);print(result)
    else:assert result==pd.read_csv(ROOT/'results/S745/source.csv').to_dict('records')


if __name__=='__main__':
    if sys.argv[1]=='get':obtain()
    seal(True)

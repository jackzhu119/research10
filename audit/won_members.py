"""Incremental public range downloads. All partials live in RAM. Retry transient failures."""
import json,time,sys
import requests
from concurrent.futures import ThreadPoolExecutor
from won_release import roster,bounds,check,decode,OUT,second,run
from pathlib import Path


def once(source,a,b):
    with requests.get(source['download_url'],headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},
                      stream=True,timeout=(16,85))as r:
        if r.status_code!=206:raise IOError('HTTP '+str(r.status_code))
        if r.headers.get('content-range')!=f"bytes {a}-{b-1}/{source['size']}":raise ValueError('range')
        x=r.content
        if len(x)!=b-a:raise IOError('partial response')
        return x


def fetch_set(job):
    f,k,block=job
    dest=OUT/f'case{k:03d}';dest.mkdir(exist_ok=True,parents=True)
    def path(r):return dest/Path(r['path']).name
    needed=[r for r in block if not path(r).is_file()]
    try:
        if needed:
            a=min(bounds(r)[0] for r in needed);b=max(bounds(r)[1] for r in needed)
            if b-a>40*1024**2:raise ValueError('nonlocal span')
            blob=once(f,a,b)
            for r in needed:
                value=decode(r,blob[r['offset']-a:])
                path(r).write_bytes(value)
        for r in block:check(r,path(r).read_bytes())
        return True
    except (requests.RequestException,IOError)as exc:
        print('Incomplete',k,repr(exc)[:9],flush=True)
        return False


def incremental():
    f,n=roster()
    # Acquire EEGLAB marker structures first, then the whole task signal in one read per person.
    done=0
    for step in ['metadata','signal']:
        ids=[4]+[a for a in sorted(n)if a!=4]
        pending=[(f,i,[r for r in n[i]if step=='signal'or r['path'].endswith(('_eeg.set','_eeg.json','_electrodes.tsv'))])for i in ids]
        errors=0
        with ThreadPoolExecutor(3)as pool:
            while pending:
                block=pending[:3]
                status=list(pool.map(fetch_set,block))
                pending=[a for a,ok in zip(block,status)if not ok]+pending[len(block):]
                if any(status):
                    errors=0;done+=sum(status)
                    print(step,55-len(pending),'of 55',flush=True)
                else:
                    errors+=1
                    if errors>36:raise RuntimeError('persistent failure, completed objects retained')
                    time.sleep(min(120,10*2**min(4,errors-1)))
    run(False)


if __name__=='__main__':incremental()

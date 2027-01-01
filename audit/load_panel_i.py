"""Byte-identical public releases of the I recordings, including a US East S3 mirror.

One file transfer at a time. A recording must match the original PhysioNet
1.0.0 SHA-256, regardless of transport. No EEG or outcomes parsed here.
"""
import sys,time,json
import requests
from physionet_panels import jobs,path,sha,META,BIG

AWS='https://physionet-open.s3.us-east-1.amazonaws.com/bigp3bci/1.0.0/'
NEMAR='https://data.nemar.org/nm000200/v1.1.0/'
PROVENANCE='https://raw.githubusercontent.com/nemarDatasets/nm000200/v1.1.0/sourcedata/sourcedata_provenance.json'


def origin(r):
    return 'sourcedata/'+r['path'].split('StudyI/')[1]


def materialize(url):
    q=requests.get(url,timeout=(12,45))
    q.raise_for_status()
    return q.content


def mirror(sources):
    m=META/'mirror110.json'
    if not m.exists():
        r=materialize(NEMAR+'manifest.json')
        y=json.loads(r)
        if not isinstance(y,list):raise ValueError('Unexpected mirror index')
        m.write_bytes(r)
    d={u['path']:u for u in json.loads(m.read_bytes())}
    ok=all(origin(s)in d and d[origin(s)]['checksum']==s['sha256'] and
           d[origin(s)]['bytes_url']==NEMAR+origin(s)for s in sources)
    return ok


def new(a,kind):
    if path(a).exists():return 'prior'
    try:
        url=(NEMAR+origin(a))if kind=='nemar'else (AWS if kind=='aws'else BIG)+a['path']
        b=materialize(url)
        assert sha(b)==a['sha256']
        p=path(a);p.parent.mkdir(exist_ok=True,parents=True)
        u=p.with_suffix('.verified');u.write_bytes(b);u.replace(p)
        return 'verified'
    except requests.RequestException:
        return 'later'


def complete(tries):
    sources=sum((jobs('I',i)for i in range(1,9)),[])
    use=['aws','physionet']
    enabled=None
    for k in range(tries):
        todo=[a for a in sources if not path(a).exists()]
        if not todo:break
        if k%4==0 and enabled is None:
            try:
                enabled=mirror(sources)
                if enabled:use.append('nemar')
            except requests.RequestException:pass
        method=use[k%len(use)]
        print(time.strftime('%H:%M:%S'),len(todo),method,flush=True)
        done=0;miss=0
        for a in todo[::-1]:
            status=new(a,method)
            if status=='later':
                miss+=1
                if miss>=3:break
                time.sleep(2)
            else:
                miss=0
                if status=='verified':
                    done+=1
                    if done%20==0:print('verified',done,flush=True)
                    time.sleep(.7)
        if miss:time.sleep(27 if done==0 else 16)
    missing=[a for a in sources if not path(a).exists()]
    assert all(sha(path(a).read_bytes())==a['sha256'] for a in sources if a not in missing)
    print(len(missing),'missing',flush=True)
    if missing:sys.exit(1)


if __name__=='__main__':complete(int(sys.argv[1]))

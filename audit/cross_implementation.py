"""S708 independent implementation audit. No external access; CSV in RAM."""
from pathlib import Path
import hashlib,shutil,json
import numpy as np,pandas as pd
from playwright.sync_api import sync_playwright
import minimum_exposure as e
from first_order import ROOT,BASE,tab
from typing_packets import digest
import protocol_review as lib

SRC=ROOT/'audit/impactkit/Audit.js'
OUT=BASE/'s708validation'
SCORES=BASE/'s689fits'
ref=e.past;g=e.fr


def files():
    e.check()
    assert ref.seal(SCORES)==pd.read_csv(ROOT/'results/S689/fits.csv').iloc[0].to_dict()
    g.verify(g.FITTED,694,'fits')


def bundle(t,r):
    if t[0]in g.SETS:
        x=g.record(g.FITTED,*t[:2])['scores'][0]
        q=g.record(g.SPLITS,*t[:2])['fold'][0]
        a=g.record(BASE/'s694checks',*t[:2])['fold_auc'][0].mean(-1)
        return list(zip(g.ARMS,q,x,a))
    f=ref.load(*t);y=r['y']
    with np.load(ref.path(SCORES,*t))as u:
        z=u['events'][0];packed=u['packed'];offset=u['offset']
    cmd=f['block'][0];reunited=np.full((2,len(y)),np.nan)
    for j in range(5):
        t0=np.flatnonzero((f['banks']==(cmd==j)[None,:]).all(1))
        assert t0.size==1
        l=t0.item()
        start,end=offset[l:l+2]
        reunited[:,r['prior'][0]==j]=packed[:,start:end]
    assert np.isfinite(reunited).all()
    with np.load(ref.path(BASE/'s690choices',*t))as t0:a=t0['per_draw'][0,:,:,0]
    return [('event',f['event'][0],z,a[0]),('block',r['prior'][0],reunited,a[1])]


def match(u,v,report):
    if isinstance(u,dict):
        assert v.keys()==u.keys(),(u.keys(),v.keys())
        for k in u:match(u[k],v[k],report)
    elif isinstance(u,list):
        assert len(u)==len(v)
        for a,b in zip(u,v):match(a,b,report)
    elif isinstance(u,(float,np.floating)):
        delta=abs(u-v)
        assert delta<=1e-12,(u,v)
        report[1]+=1;report[2]=max(report[2],delta)
    else:
        assert u==v,(u,v)
        report[0]+=1


def checkfile(page,key):
    r=e.record(key)
    t=key[0];n,k,width=(int(r[z])for z in ['n','k','width'])
    cycle=np.arange(len(r['y']))//n
    orig=np.asarray(r['run'])
    levels,runs=np.unique(orig,return_inverse=True)
    np.testing.assert_array_equal(levels[runs],orig)
    assert len(levels)==len(set(orig.tolist())) and len(runs)==len(cycle)
    records=[]
    for arm,f,x,reference in bundle(key,r):
        for model,z,ref_auc in zip(ref.KINDS,x,reference):
            data=dict(truth=r['y'].astype(int),score=z.astype(float),fold=f.astype(int),
                  cycle=cycle,command=r['block'].astype(int),slot=r['code'].astype(int),
                  run=runs.astype(int),start=r['tick'].astype(int))
            text=lib.encode(data)
            for col,v in lib.parse(text).items():np.testing.assert_array_equal(v,data[col])
            a=lib.inspect(data,n,k,width)
            assert abs(a['eeg']-ref_auc)<1e-14
            b=lib.replace(data,n,5,exact=False)
            c=lib.inspect(b,n,k,width)
            q=page.evaluate('(v)=>SplitAudit.evaluate(...v)',[text,n,k,width])
            stat=[0,0,0.]
            for expected,section in [(a,'before'),(c,'after')]:match(expected,q[section],stat)
            assert q['revised']==lib.encode(b)
            assert c['quota']==.5 and c['lookup']==.5 and not c['covered'] and not c['forced']
            records.append(dict(dataset=t,arm=arm,model=model,sessions=1,rows=a['total'],
                integers_or_null=stat[0],reals=stat[1],largest_error=stat[2],
                original_covered=a['covered'],original_forced=a['forced'],original_touch=a['touch'],
                after_covered=c['covered'],after_forced=c['forced'],after_touch=c['touch'],
                insufficient=int(a['estimate']is None),score_omitted=int('eeg'not in c),
                original_eeg=a['eeg'],original_quota=a['quota'],original_lookup=a['lookup'],
                archived_auc_gap=abs(a['eeg']-ref_auc),csv_sha256=hashlib.sha256(text.encode()).hexdigest(),
                original=a,revised=c))
    (OUT/('%s-%d-%d.json'%key)).write_text(json.dumps(records,allow_nan=False))
    return [{k:v for k,v in r.items()if k not in ('original','revised','csv_sha256')}for r in records]


def designs(page):
    unique=set()
    for t in e.STABLE:
        r=e.record(t)
        for u in (1,2,3,int(r.get('R',5))):
            unique.add((len(np.unique(r['block'])),u,int(r['n']),int(r['k']),5))
    for R in [1,2,3,7]:
        for n,k in [(2,1),(5,2),(7,1),(12,2),(36,1),(12,11),(64,1)]:
            for B,F in ((3,3),(5,2),(13,5),(23,7)):unique.add((B,R,n,k,F))
    results=[]
    for choice in sorted(unique):
        a=lib.forecast(*choice);q=page.evaluate('(v)=>SplitAudit.forecast(...v)',list(choice))
        counts=[0,0,0.]
        match(a,q,counts)
        results.append(dict(blocks=choice[0],rounds=choice[1],n=choice[2],k=choice[3],folds=choice[4],
            integers=counts[0],reals=counts[1],largest_error=counts[2]))
    tab(708,'designs',results)
    print('analytic',len(results),max(x['largest_error']for x in results),flush=True)


def main():
    files()
    OUT.mkdir(parents=True,exist_ok=True)
    with sync_playwright()as pw:
        browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium'),
            args=['--disable-background-networking','--disable-crash-reporter'])
        c=browser.new_context(offline=True,accept_downloads=False)
        page=c.new_page()
        errors=[];requests=[]
        page.on('pageerror',lambda x:errors.append(str(x)))
        page.on('request',lambda x:requests.append(x.url.split(':',1)[0]))
        page.add_script_tag(content=SRC.read_text())
        designs(page)
        collected=[]
        for j,key in enumerate(e.ALL):
            collected.extend(checkfile(page,key))
            if (j+1)%30==0:print('sessions',j+1,'checks',len(collected),flush=True)
        assert not requests and not errors
        agent=browser.version
        c.close();browser.close()
    d=pd.DataFrame(collected)
    assert len(d)==2*(48*2+103*3)==810 and len(e.ALL)==151
    assert (d.score_omitted==1).all()
    group=['dataset','arm','model']
    take={k:'sum'for k in d.columns if k not in group}
    for k in ('largest_error','archived_auc_gap'):take[k]='max'
    for k in ('original_eeg','original_quota','original_lookup'):take[k]='mean'
    summary=d.groupby(group).agg(take).reset_index()
    tab(708,'comparison',summary)
    tab(708,'seal',[dict(chromium=agent,javascript_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
        **digest(list(OUT.glob('*.json'))))])
    print(d[['rows','integers_or_null','reals','insufficient','after_touch']].sum().to_dict(),
          d.largest_error.max(),d.archived_auc_gap.max(),flush=True)


if __name__=='__main__':main()

"""Write a private volume map and a content-only aggregate receipt.
Drive IDs and original relative paths stay in the private map.
"""
import csv,hashlib,io,json,sys,zipfile
from pathlib import Path
from drive_pack import entry,sha

def tab(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return f.getvalue().encode('utf-8')

def archive(out,items):
    with zipfile.ZipFile(out,'w') as z:
        for name,blob in sorted(items.items()):entry(z,name,blob,8)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        for name,blob in items.items():assert z.read(name)==blob

def run(folder,lookup,dest,public,tag):
    source={r['key']:r for r in csv.DictReader(lookup.open())}
    rows=[];items=[];batches=[];used=[];folders=[]
    for f in sorted(folder.glob('*.json')):
        if not f.with_suffix('.cfg').is_file():continue
        plan=json.loads(f.read_text());cfg=json.loads(f.with_suffix('.cfg').read_text())
        code=plan['code']
        assert code==cfg['code']==f.stem and cfg['folder']['private']
        folders.append(dict(group=cfg['group'],code=code,url=cfg['folder']['url']))
        log=f.with_suffix('.ndjson')
        files={v['name']:v for v in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
        assert len(files)==len(plan['groups'])==cfg['n']
        combined=0;indexed={};vols=[]
        for j,group in enumerate(plan['groups']):
            name=f'{code}-{j+1:04d}.zip'
            d=files[name]
            assert d['remote'] and d['bytes_read'] and d['items']==len(group)
            vols.append(dict(code=code,name=name,bytes=d['bytes'],sha256=d['sha256'],readback=True,drive_id=d['id']))
            combined+=d['bytes']
            for v in group:
                key=v['source']
                q=indexed.setdefault(key,[v['sha256'],v['bytes'],0,0])
                assert q[:3]==[v['sha256'],v['bytes'],v['offset']]
                q[2]+=v['length'];q[3]+=1
                items.append(dict(code=code,volume=name,**v))
        assert all(n==m for h,n,m,k in indexed.values())
        split=sum(v[3]>1 for v in indexed.values())
        if split:
            proof=json.loads(f.with_suffix('.reassembled').read_text())
            assert proof['split']==split and proof['code']==code
        rows.extend(vols)
        for v in plan['reused']:
            u=source[v['drive_key']]
            assert u['sha256']==v['sha256'] and int(u['provider_bytes'])==v['bytes']
            used.append(dict(code=code,**v,url=u['url']))
        reused=sum(v['bytes'] for v in plan['reused'])
        assert len(indexed)+len(plan['reused'])==plan['files']
        assert sum(q[1] for q in indexed.values())+reused==plan['bytes']
        fingerprint=sha(''.join(v['sha256']+'\n' for v in vols).encode())
        batches.append(dict(group=cfg['group'],code=code,files=plan['files'],bytes=plan['bytes'],
              reused=len(plan['reused']),reused_bytes=reused,packed=len(indexed),volumes=len(vols),
              stored_bytes=combined,full_download_hashes=sum(v['readback'] for v in vols),
              reassembled_split=split,ordered_sha256_list=fingerprint))
    assert len(rows)==len({x['drive_id'] for x in rows})
    dest.mkdir(exist_ok=True,parents=True)
    public.parent.mkdir(exist_ok=True,parents=True)
    public.write_bytes(tab(batches))
    data={'collections.csv':tab(batches),'folders.csv':tab(folders),'volumes.csv':tab(rows),
          'sources.csv':tab(items),'existing.csv':tab(used),'restore.py':Path(__file__).with_name('drive_pack.py').read_bytes()}
    native=lookup.with_name('native_tables.csv')
    if native.is_file():
        data['native_tables.csv']=native.read_bytes()
    archive(dest/('Training-Index-'+tag+'.zip'),data)
    archive(dest/'Kumar-Index.zip',{'existing.csv':tab([r for r in used if r['code']=='Kumar'])})
    print(json.dumps({key:sum(v[key] for v in batches) for key in list(batches[0])[2:-1]}))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),sys.argv[5])

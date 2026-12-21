"""Deterministic lossless study bundles for a private Drive.

Plan and pack are independent of Drive credentials. Each ZIP can be verified
locally. When a single input exceeds the chosen transport bound, its manifest
contains the offsets and checksums needed for byte-exact restoration. Do not
merge fragments by filename alone. Restore to a new directory.
"""
from pathlib import Path,PurePosixPath
import argparse,csv,hashlib,io,json,os,re,shutil,sys,tempfile,zipfile
from collections import defaultdict

MiB=1<<20
def sha(blob):return hashlib.sha256(blob).hexdigest()
def digest(f):
    with open(f,'rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def path_ok(name):
    p=PurePosixPath(name)
    return bool(name and not p.is_absolute() and '..' not in p.parts and '.' not in p.parts and
                '\\' not in name and ':' not in name and str(p)==name and name!='.')
def plan(base,paths,code,bound=28,skip=None,include=None):
    if not re.fullmatch('[a-zA-Z0-9_-]+',code):raise ValueError('Simple ASCII name required')
    indexed={} if skip is None else skip
    selected={};total=0
    for key in paths:
        if not path_ok(key):raise ValueError(key)
        item=base/key
        if not item.exists():raise FileNotFoundError(item)
        for f in [item] if item.is_file() else sorted(item.rglob('*')):
            if not f.is_file():continue
            key=f.relative_to(base).as_posix()
            if include and not re.search(include,key):continue
            if not path_ok(key) or f.is_symlink() or not f.resolve().is_relative_to(base.resolve()):
                raise ValueError('Invalid source')
            selected[key]=f
    if not selected:raise ValueError('No files')
    groups=[];used=0;block=[];reused=[];limit=int(bound*MiB)
    if limit<1024:raise ValueError('Bound too small')
    for key,f in sorted(selected.items()):
        size=f.stat().st_size
        h=digest(f);total+=size
        if h in indexed:
            reused.append(dict(source=key,bytes=size,sha256=h,drive_key=indexed[h]))
            continue
        for start in range(0,max(1,size),limit):
            n=min(limit,size-start)
            if block and (used+n>limit or len(block)>=500):
                groups.append(block);block=[];used=0
            block.append(dict(source=key,bytes=size,sha256=h,offset=start,length=n))
            used+=n
    if block:groups.append(block)
    return dict(version=1,code=code,files=len(selected),bytes=total,groups=groups,reused=reused)
def entry(z,name,blob,method=zipfile.ZIP_STORED):
    f=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0));f.create_system=3
    f.external_attr=0o100600<<16
    z.writestr(f,blob,compress_type=method,compresslevel=5 if method==8 else None)
def make(base,plan,j,dest):
    code=plan['code'];count=len(plan['groups'])
    name=f'{code}-{j+1:04d}.zip'
    dest.mkdir(parents=True,exist_ok=True)
    f=dest/name;tmp=f.with_suffix('.tmp')
    meta=dict(version=1,code=code,index=j+1,count=count,items=[])
    with zipfile.ZipFile(tmp,'w') as z:
        for item in plan['groups'][j]:
            key=item['source'];src=base/key
            if not path_ok(key) or not src.resolve().is_relative_to(base.resolve()):raise ValueError(key)
            with open(src,'rb') as a:
                a.seek(item['offset']);blob=a.read(item['length'])
            if len(blob)!=item['length']:raise IOError(key)
            split=len(blob)<item['bytes']
            h=sha(blob)
            if not split and h!=item['sha256']:raise ValueError('Changed: '+key)
            member=('parts/'+key+'.'+str(item['offset'])) if split else ('data/'+key)
            method=8 if src.suffix.lower() in ('.json','.csv','.txt','.py','.log','.edf','.event','.tsv') else 0
            entry(z,member,blob,method)
            meta['items'].append(dict(**item,member=member,fragment_sha256=h))
        entry(z,'manifest.json',(json.dumps(meta,sort_keys=True,indent=1)+'\n').encode(),8)
    verify(tmp)
    tmp.replace(f)
    return dict(name=name,bytes=f.stat().st_size,sha256=digest(f),items=len(meta['items']))
def verify(f):
    with zipfile.ZipFile(f) as z:
        meta=json.loads(z.read('manifest.json'))
        if meta['version']!=1 or len(z.infolist())!=len(meta['items'])+1:raise ValueError('Unexpected members')
        seen=set()
        for r in meta['items']:
            key=r['source'];m=r['member']
            if m in seen or not path_ok(key) or not path_ok(m) or m=='manifest.json':raise ValueError('Bad member')
            seen.add(m)
            if not 0<=r['offset']<=r['offset']+r['length']<=r['bytes']:raise ValueError('Invalid extent')
            blob=z.read(m)
            if len(blob)!=r['length'] or sha(blob)!=r['fragment_sha256']:raise ValueError('Invalid extent bytes')
            if r['length']==r['bytes'] and sha(blob)!=r['sha256']:raise ValueError('Bad source file')
    return meta
def restore(files,dest):
    """Validate every part before writing any source. Never overwrite different files."""
    parts=defaultdict(list);seen=defaultdict(set);expected={}
    for f in files:
        meta=verify(f);c=meta['code'];n=meta['count'];j=meta['index']
        if j in seen[c] or expected.setdefault(c,n)!=n:raise ValueError('Repeated or inconsistent bundle')
        seen[c].add(j)
        for r in meta['items']:parts[r['source']].append((f,r))
    for c,v in expected.items():
        if seen[c]!=set(range(1,v+1)):raise ValueError(f'Missing volumes of {c}')
    dest.mkdir(exist_ok=True,parents=True)
    for key,items in parts.items():
        output=dest/key
        if not output.resolve().is_relative_to(dest.resolve()):raise ValueError('Path error')
        ordered=sorted(items,key=lambda v:v[1]['offset']);target=ordered[0][1]
        if output.exists():
            if digest(output)==target['sha256']:continue
            raise FileExistsError(output)
        output.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as g:
            tmp=Path(g.name)
            try:
                for f,r in ordered:
                    if r['sha256']!=target['sha256'] or r['bytes']!=target['bytes'] or g.tell()!=r['offset']:
                        raise ValueError('Inconsistent extent')
                    with zipfile.ZipFile(f) as z:g.write(z.read(r['member']))
                g.flush()
                if g.tell()!=target['bytes'] or digest(tmp)!=target['sha256']:raise ValueError('Bad reassembly')
                os.link(tmp,output)
            finally:tmp.unlink(missing_ok=True)
    return len(parts)
def main():
    q=argparse.ArgumentParser(description=__doc__);cmd=q.add_subparsers(dest='cmd',required=True)
    p=cmd.add_parser('plan');p.add_argument('base',type=Path);p.add_argument('code');p.add_argument('output',type=Path)
    p.add_argument('paths',nargs='+');p.add_argument('--bound',type=float,default=28)
    p.add_argument('--include');p.add_argument('--skip',type=Path)
    p=cmd.add_parser('make');p.add_argument('base',type=Path);p.add_argument('plan',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('indices',type=int,nargs='+')
    p=cmd.add_parser('verify');p.add_argument('volumes',nargs='+',type=Path)
    p=cmd.add_parser('restore');p.add_argument('dest',type=Path);p.add_argument('volumes',nargs='+',type=Path)
    a=q.parse_args()
    if a.cmd=='plan':
        skip={}
        if a.skip:
            with a.skip.open() as f:skip={r['sha256']:r['key'] for r in csv.DictReader(f)}
        data=plan(a.base,a.paths,a.code,a.bound,skip,a.include)
        a.output.write_text(json.dumps(data,sort_keys=True))
        print(json.dumps(dict(code=a.code,files=data['files'],bytes=data['bytes'],n=len(data['groups']),reuse=len(data['reused']))))
    elif a.cmd=='make':
        v=json.loads(a.plan.read_text())
        print(json.dumps([make(a.base,v,j,a.dest) for j in a.indices]))
    elif a.cmd=='verify':
        for v in a.volumes:print(v.name,digest(v),len(verify(v)['items']))
    else:print('restored',restore(a.volumes,a.dest))
if __name__=='__main__':main()

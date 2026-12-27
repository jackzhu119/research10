"""Local operator: populate a subset of public inputs from their verified bundles.

Arguments: offline volume plan JSON, data directory, download staging directory.
Never overwrite existing files. Independently verify each archive against the
original plan, each part against its archive and the assembled file digest.
"""
import sys,json,os,zipfile,tempfile
from pathlib import Path
from drive_pack import verify,digest,path_ok


def missing(plan,root):
    need=set()
    for i,rows in enumerate(plan['groups']):
        for row in rows:
            name=row['source']
            if not path_ok(name)or not (root/name).resolve().is_relative_to(root.resolve()):raise ValueError('path')
            if not (root/name).exists():need.add(i+1)
    return need


def restore_subset(plan,root,staging):
    parts={}
    pending=missing(plan,root)
    groups=plan['groups']
    for k in sorted(pending):
        f=staging/f"{plan['code']}-{k:04d}.zip"
        m=verify(f)
        if m['index']!=k or m['count']!=len(groups)or m['code']!=plan['code']:raise ValueError('wrong archive')
        exp=groups[k-1]
        if len(exp)!=len(m['items']):raise ValueError('item count')
        for item,a in zip(m['items'],exp):
            if not all(item.get(q)==v for q,v in a.items()):raise ValueError('changed archive')
            parts.setdefault(a['source'],[]).append((item,f))
    for name,extents in parts.items():
        path=root/name
        if path.exists():continue
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent)as fp:
            for r,f in sorted(extents,key=lambda u:u[0]['offset']):
                if fp.tell()!=r['offset']:raise ValueError('missing extent')
                with zipfile.ZipFile(f)as a:fp.write(a.read(r['member']))
            fp.flush()
            if fp.tell()!=r['bytes']or digest(fp.name)!=r['sha256']:raise ValueError('assembled file')
            os.link(fp.name,path)
    by_name={x['source']:x['sha256']for rows in groups for x in rows}
    for k,s in by_name.items():
        if digest(root/k)!=s:raise ValueError('failed hash verification')
    for k in pending:(staging/f"{plan['code']}-{k:04d}.zip").unlink()
    return dict(missing_volumes=len(pending),verified=len(by_name))


if __name__=='__main__':
    plan=json.loads(Path(sys.argv[1]).read_bytes())
    root=Path(sys.argv[2])
    if len(sys.argv)>3:print(restore_subset(plan,root,Path(sys.argv[3])))
    else:print(json.dumps(sorted(missing(plan,root))))

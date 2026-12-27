"""Author archives for Noble, Ward & Ringwood (2024); CC BY 4.0."""
import json,re,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from first_order import BASE,tab
from external_sources import retrieve
from nemar_screen import fetch

DIR=BASE/'s486source'
SOURCE='https://zenodo.org/api/records/13870023'


def plan():
    data=json.loads(fetch(SOURCE,DIR/'author.json'))
    if data['doi']!='10.5281/zenodo.13870023':raise ValueError('DOI')
    assert len(data['files'])==10
    out=[]
    for q in data['files']:
        k=q['key']
        m=re.fullmatch(r'Subject-(\d+)\.zip',k)
        if not m or q['links']['self']!=SOURCE+'/files/'+k+'/content':raise ValueError('source path')
        out.append(dict(dataset='original',file=k,bytes=q['size'],url=q['links']['self'],identity=q['checksum']))
    return out


def main():
    with ThreadPoolExecutor(3)as p:out=list(p.map(retrieve,[(DIR,r)for r in plan()]))
    total=[];paths=set()
    for r in out:
        with zipfile.ZipFile(DIR/'original'/r['file'])as z:
            assert z.testzip()is None
            filt=[q for q in z.namelist()if not q.startswith('__MACOSX')and not q.endswith('/')]
            paths.update([Path(s).suffix for s in filt])
            row=dict(archive=r['file'],source=r['url'],size=r['bytes'],identity=r['identity'],
                     sha256=r['sha256'],entries=len(filt))
            for k in ('ov','mat','cfg','txt'):
                row[k]=sum(f.lower().endswith('.'+k)for f in filt)
            total.append(row)
    tab(486,'pin',total)
    print('sources',len(total),sum(v['size']for v in total),paths)


if __name__=='__main__':main()

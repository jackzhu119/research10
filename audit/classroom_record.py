"""Check numeric configuration, without disclosing identifying workstation paths."""
from task_polarity import blob
from quiet_panel import M,json
from tess_gdf import Parts,log_fields
from first_order import tab,BASE
import zipfile,base64


def compare():
    src=json.loads((M/'hw_log_bytes.json').read_text())
    tree=json.loads((M/'hw_tree.json').read_text())
    assert tree['sha']=='ed9429ffd14b26c391ae363a9cd767af6bc1e40b'
    manifest={q['path']:q for q in tree['tree']if q['type']=='blob'}
    rows=[]
    with zipfile.ZipFile(Parts(1))as z:
        for v in src:
            a=base64.b64decode(v['content'])
            assert blob(a)==v['sha']==manifest[v['path']]['sha']
            file,=[n for n in z.namelist()if n.endswith(v['path'][-21:])]
            b=z.read(file)
            before=log_fields(a);after=log_fields(b)
            rows.append((a==b,before==after,len(before),a.splitlines()[1:]==b.splitlines()[1:]))
    assert len(rows)==4
    out=dict(log_pairs=len(rows),complete_matches=sum(v[0]for v in rows),identical_numeric=sum(v[1]for v in rows),
             numeric_fields=sum(v[2]for v in rows),same_after_line1=sum(v[3]for v in rows))
    tab(615,'course_log',[out])
    print(out)


if __name__=='__main__':compare()

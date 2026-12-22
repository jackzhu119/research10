"""S186. Recover only the published experimental definitions by validated byte ranges."""
import sys,hashlib,zipfile,json
from pathlib import Path
from dreyer_archive import pins,Archive,ROOT

MEMBERS=('2-acquisition.xml','7-online.xml','scripts/mi-bci-graz-stimulator.lua')
def acquire(folder):
    folder.mkdir(parents=True,exist_ok=True)
    receipt=ROOT/'catalog/dreyer_protocol.json'
    rows=[]
    with zipfile.ZipFile(Archive(pins['zenodo'])) as z:
        for member in MEMBERS:
            name='BCI Database/OV_Scenarios/'+member
            info=z.getinfo(name)
            data=z.read(info)
            assert len(data)==info.file_size and zipfile.crc32(data)==info.CRC
            row=dict(name=name,bytes=len(data),crc=f'{info.CRC:08x}',sha256=hashlib.sha256(data).hexdigest())
            print(row,flush=True)
            f=folder/Path(name).name
            if f.exists():assert f.read_bytes()==data
            else:f.write_bytes(data)
            rows.append(row)
    if receipt.exists():assert json.loads(receipt.read_text())==rows
    else:receipt.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':acquire(Path(sys.argv[1]))

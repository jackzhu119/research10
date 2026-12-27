"""S518. Pin public reference implementation and function locations, no participant files."""
from hashlib import sha256
import ast
from nemar_screen import fetch
from first_order import BASE,tab

REV='bc44ae74d574994cf440457332451df4a6b67e55'
FILES={'core/stimuli.py':['generate_calibration_inquiries','generate_inquiries','inquiry_target',
    'generate_targets','compute_counts','distributed_target_positions','best_selection'],
    'task/control/query.py':['NBestStimuliAgent','RandomStimuliAgent']}


def inventory():
    result=[]
    for name,objects in FILES.items():
        base=f'https://raw.githubusercontent.com/CAMBI-tech/BciPy/{REV}/bcipy/'
        code=fetch(base+name,BASE/'s518reference'/name)
        tree=ast.parse(code)
        defs={q.name:q for q in tree.body if isinstance(q,(ast.FunctionDef,ast.ClassDef))}
        for n in objects:
            q=defs[n]
            result.append(dict(tag='v2.0.0',commit=REV,project='CAMBI-tech/BciPy',module=name,
                symbol=n,start=q.lineno,end=q.end_lineno,sha256=sha256(code).hexdigest()))
    tab(518,'source',result)


if __name__=='__main__':inventory()

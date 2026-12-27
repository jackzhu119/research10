"""S526. Check candidate releases against the within-unit target constraint."""
from concurrent.futures import ThreadPoolExecutor
from first_order import tab,BASE
import clinical_sources as clinical
import json

PANELS=['nm000201','nm000205','nm000210','nm001642']
META=BASE/'s526meta'


def get():
    clinical.META=META
    with ThreadPoolExecutor(3)as pool:
        meta=list(pool.map(clinical.info,PANELS))
    tab(526,'metadata',meta)
    for a in meta:print(a['id'],a['events'],a['bytes'],a['bids_license'])


if __name__=='__main__':get()

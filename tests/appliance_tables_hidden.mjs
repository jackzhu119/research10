import {assert} from '../src/appliance_tables.mjs'
import {compatible,bounds,complete,frequencyFit} from '../src/appliance_tables_hidden.mjs'
assert(compatible('021','102'))
assert(!compatible('021','201'))
assert(bounds(['01','10','01'],2).upper===1)
assert(bounds(['00','01','02'],3).lower===3)
assert(bounds(['00','01','10','11'],2).partitions===1)
const q=bounds(['00','01','12','20'],3)
assert(q.lower===2 && q.upper===2)
const t=complete(['01','12'],3)
assert(t[2]==='20')
assert(frequencyFit([],{s:[2,1],K:4},0,1,'oracle').ok===.25)

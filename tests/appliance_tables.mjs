import {summarize,readTable,assert} from '../src/appliance_tables.mjs'
const input=[['nm000213/sub-1/ses-0/eeg/sub-1_ses-0_task-p300_run-0_events.tsv',
 'onset\tduration\ttrial_type\tvalue\tsample\n'+Array.from({length:40},(_,i)=>[i/5,'n/a',i%4?'NonTarget':'Target',i%4?1:2,i*100].join('\t')).join('\n')+'\n']]
const check=summarize(input)
assert(check.paths[0].eligible===1&&check.paths[0].repeat_slot===9)
const bad=summarize([[input[0][0],input[0][1].replace('Target\t2','NonTarget\t1')]])
assert(bad.sizes[0].bad_packets===1&&bad.paths[0].eligible===0)
const y=readTable([input[0][0],input[0][1].replace('0.2\t','0.5\t')])
assert(!y.eligible&&y.off===1)
const partial=summarize([[input[0][0],input[0][1].trim().split('\n').slice(0,38).join('\n')]])
assert(!partial.paths[0].eligible&&partial.sizes[0].partial_rows===1)

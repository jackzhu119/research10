import {assert} from '../src/appliance_tables.mjs'
import {tP,signP} from '../src/participant_stats.mjs'
import {exact,rules,collision} from '../src/appliance_order.mjs'
assert(Math.abs(tP(2.1447866879169273,14)-.05)<1e-10)
assert(Math.abs(tP(1,1)-.5)<1e-10)
assert(signP(14,0)===1/8192)
assert(exact().length===15)
const [m,n]=rules(4)
assert(m[3][0]===0 && m[3][1]===.5 && n[3][1]===1/3)
assert(Math.abs(m[0][1]-1/6)<1e-14)
assert(Math.abs(collision(Array.from({length:4},()=>[.25,.25,.25,.25]),[.25,.25,.25,.25])-4**-10)<1e-16)

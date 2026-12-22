import {assert} from '../src/appliance_tables.mjs'
import {boundary,residue} from '../src/appliance_previous.mjs'
const d=[1,2,3,4],base={K:4,valid:true,y:1}
assert(residue(4,d)==='123'&&residue(3,[4,3,1,2])==='312')
for(let j=0;j<4;j++){
 const seq=[1,2,3]
 seq.splice(j,0,4)
 const check=boundary([{...base,digits:[...d,...seq]}])
 assert(check.places[j]===1)
 assert(j===0?check.bits===null:check.bits===Math.log2(j===1?1.5:.75))
}

import {assert} from '../src/appliance_tables.mjs'
import {fromClock,matchClock,clockRecord,trainingData} from '../src/appliance_mat_native.mjs'
function frameTests(){
 const source=['AC01','AirConditioner/Dat_sub1/sub1_Training.mat',999,3000,25,45,0,0,500,'sig',7,'trig',2,'0'.repeat(64),'0'.repeat(40)]
 const digits=Array.from({length:40},(_,i)=>i%4+1)
 const clock=[15,11,3,12,...digits,13].map((d,i)=>['AC01',23+i*50,d])
 const a=fromClock({source,clock}),f=a.frames[0]
 assert(f.path==='2222222222'&&a.spare.length===1&&f.valid&&f.strict)
 const row={sample:f.ticks,y:digits.map(z=>+(z===3)),n:40,explicit:true}
 const c=matchClock(a,row)
 assert(c.exact===40&&c.labels===40&&c.ifFirst===20)
 assert(matchClock(a,{...row,sample:f.ticks.map(v=>v+1)}).minus===40)
 assert(matchClock(a,{...row,n:39}).comparable===0)
 let bad=clock.map(r=>r.slice())
 bad[2][2]=15
 assert(fromClock({source,clock:bad}).complete.length===0)
 bad[2][2]=3;bad[6][2]=2
 assert(fromClock({source,clock:bad}).complete.length===0)
 bad[6][2]=3;bad[44][2]=12
 assert(fromClock({source,clock:bad}).frames.length===0)
 const rec=['Appliance-AC','s',100,'sha256:'+'0'.repeat(64),'','Dat_sub1/sub1_Training.mat','0'.repeat(40)]
 const sig={name:'sig',shape:[25,50],kind:7,values:Float32Array.from({length:1250},(_,i)=>i)}
 const trig={name:'trig',values:Uint8Array.from({length:50},(_,i)=>i===0?11:0),kind:2}
 const temp=clockRecord({out:{sig,trig},meta:[]},rec,true)
 assert(temp.means[1][25]===37*25+24&&temp.sparse[0][0]===0)
 const op=trainingData(temp,0)
 assert(op.bins[0][3]===301&&op.source[7]===0)
}
frameTests()

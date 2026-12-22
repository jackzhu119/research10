// Portable single-member decoding for content-checked research inputs.
// V8 without platform libraries. Immutable source hashes are required
// independently. Only ZIP stored/deflated members and standard DEFLATE.
function req(c,m='bad data'){if(!c)throw Error(m)}
function from64(s){
 const map=new Uint8Array(128).fill(255),alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
 for(let j=0;j<64;j++)map[alphabet.charCodeAt(j)]=j
 const a=new Uint8Array((s.length>>2)*3+3)
 let b=0,k=0,p=0
 for(let j=0;j<s.length;j++){
  const h=s.charCodeAt(j)
  if(h<=32)continue
  if(h===61)break
  const v=map[h]
  req(v<64,'base64')
  b=b<<6|v;k+=6
  if(k>=8){k-=8;a[p++]=(b>>k)&255}
 }
 return a.subarray(0,p)
}
function str(a){
 let s=''
 for(let i=0;i<a.length;i+=8192)s+=String.fromCharCode(...a.subarray(i,i+8192))
 return s
}
const tab=Uint32Array.from({length:256},(_,i)=>{
 for(let j=0;j<8;j++)i=i&1?0xedb88320^(i>>>1):i>>>1
 return i
})
function crc(a){let y=-1;for(let i=0;i<a.length;i++)y=tab[(y^a[i])&255]^(y>>>8);return (~y)>>>0}
const LEN=[3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258]
const DIST=[1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577]
function table(lens){
 let n=0
 for(let h of lens)n=Math.max(n,h)
 req(n<=15,'bits')
 const arr=new Int32Array(1<<n), count=new Int32Array(n+1),next=count.slice()
 for(let h of lens)if(h)count[h]++
 for(let i=1;i<=n;i++)next[i]=2*(next[i-1]+count[i-1])
 for(let i=0;i<lens.length;i++){
  let k=lens[i]
  if(!k)continue
  let a=next[k]++
  req(a<1<<k,'oversubscribed')
  let rev=0
  for(let j=0;j<k;j++)rev=(rev<<1)|((a>>>j)&1)
  for(let j=rev;j<arr.length;j+=1<<k)arr[j]=i<<4|k
 }
 return {arr,n,mask:(1<<n)-1}
}
const fixA=table(Array.from({length:288},(_,i)=>i<144?8:i<256?9:i<280?7:8)),fixB=table(new Array(32).fill(5))
function inflate(buf,max,strict=true){
 req(max>=0&&max<=160000000,'unsafe size')
 let pos=0,out=new Uint8Array(max),off=0
 function bits(n){
  const j=pos>>>3
  const v=(buf[j]|buf[j+1]<<8|buf[j+2]<<16) >>>(pos&7)
  pos+=n;req(pos<=buf.length*8,'bits overflow')
  return v&((1<<n)-1)
 }
 function decode(t){
  const j=pos>>>3
  const v=(buf[j]|buf[j+1]<<8|buf[j+2]<<16) >>>(pos&7)
  const h=t.arr[v&t.mask]
  req(h!==0,'Huffman symbol');pos+=h&15;return h>>>4
 }
 let last=false
 do{
  last=bits(1);let k=bits(2);req(k!==3,'compression')
  if(k===0){
   pos=(pos+7)&~7
   const size=bits(16)
   req((size^bits(16))===65535)
   let j=pos>>>3
   req(j+size<=buf.length&&off+size<=max)
   out.set(buf.subarray(j,j+size),off);off+=size;pos+=size*8;continue
  }
  let L=fixA,D=fixB
  if(k===2){
   const nl=bits(5)+257,nd=bits(5)+1,nc=bits(4)+4
   let lens=new Uint8Array(19),seq=[16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15]
   for(let j=0;j<nc;j++)lens[seq[j]]=bits(3)
   const h=table(lens),z=[]
   while(z.length<nl+nd){
    const s=decode(h)
    if(s<16)z.push(s)
    else{
     const val=s===16?z[z.length-1]:0
     req(val!=null)
     let num=s===18?bits(7)+11:s===17?bits(3)+3:bits(2)+3
     while(num--)z.push(val)
    }
   }
   req(z.length===nl+nd);L=table(z.slice(0,nl));D=table(z.slice(nl))
  }
  while(true){
   const s=decode(L)
   if(s===256)break
   if(s<256){req(off<max,'over');out[off++]=s;continue}
   const i=s-257
   req(i<LEN.length)
   let n=LEN[i]+bits(i===28?0:Math.max(0,(i>>2)-1)),j=decode(D)
   req(j<DIST.length)
   const distance=DIST[j]+bits(Math.max(0,(j>>1)-1))
   req(distance<=off&&off+n<=max,'backref')
   while(n--){out[off]=out[off-distance];off++}
  }
 }while(!last)
 req(pos<=8*buf.length&&(!strict||off===max),'end');return out.subarray(0,off)
}
function zip(buf,accept=()=>true){
 const v=new DataView(buf.buffer,buf.byteOffset,buf.byteLength),u=j=>v.getUint32(j,true),h=j=>v.getUint16(j,true)
 let end=buf.length-22
 while(end>0&&u(end)!==0x06054b50)end--
 req(end>0,'central directory')
 let j=u(end+16),q=[],names=new Set()
 for(let i=0;i<h(end+10);i++){
  req(u(j)===0x02014b50)
  const method=h(j+10),hash=u(j+16),len=u(j+20),size=u(j+24),n=h(j+28),off=u(j+42)
  const name=str(buf.subarray(j+46,j+46+n))
  j+=46+n+h(j+30)+h(j+32)
  req(!names.has(name));names.add(name)
  if(!accept(name))continue
  req(u(off)===0x04034b50)
  const p=off+30+h(off+26)+h(off+28)
  req(method===8||method===0)
  const raw=buf.subarray(p,p+len),data=method===8?inflate(raw,size):raw
  req(data.length===size&&crc(data)===hash,'CRC '+name)
  q.push({name,data})
 }
 return q
}
// SHA-256 for checking published small binary inputs. At most 160 MB.
// Strings denote byte strings, never implicitly encoded Unicode.
function digest(data){
 const x=typeof data==='string'?Uint8Array.from(data,c=>{req(c.codePointAt(0)<256);return c.charCodeAt(0)}):data
 req(x instanceof Uint8Array&&x.length<=160000000)
 const k=Uint32Array.from([0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2])
 const v=new Uint8Array(Math.ceil((x.length+9)/64)*64)
 v.set(x);v[x.length]=128
 const z=new DataView(v.buffer)
 z.setUint32(v.length-4,x.length*8)
 const H=Uint32Array.from([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19])
 const w=new Uint32Array(64),ro=(x,j)=>(x>>>j)|(x<<(32-j))
 for(let j=0;j<v.length;j+=64){
  for(let i=0;i<16;i++)w[i]=z.getUint32(j+i*4)
  for(let i=16;i<64;i++){
   const u=w[i-15],y=w[i-2]
   w[i]=(ro(u,7)^ro(u,18)^u>>>3)+w[i-16]+(ro(y,17)^ro(y,19)^y>>>10)+w[i-7]
  }
  let [a,b,c,d,e,f,g,h]=H
  for(let i=0;i<64;i++){
   const u=h+(ro(e,6)^ro(e,11)^ro(e,25))+((e&f)^(~e&g))+k[i]+w[i]
   const t=(ro(a,2)^ro(a,13)^ro(a,22))+((a&b)^(a&c)^(b&c))
   h=g;g=f;f=e;e=(d+u)>>>0;d=c;c=b;b=a;a=(u+t)>>>0
  }
  H[0]+=a;H[1]+=b;H[2]+=c;H[3]+=d;H[4]+=e;H[5]+=f;H[6]+=g;H[7]+=h
 }
 return Array.from(H,q=>q.toString(16).padStart(8,'0')).join('')
}

export {req,from64,str,inflate,crc,zip,digest}

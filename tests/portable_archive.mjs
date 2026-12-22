import {req,digest,crc,str,from64,inflate} from '../src/portable_archive.mjs'
function check(){
 req(digest('abc')==='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
 req(digest('')==='e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')
 req(digest('a'.repeat(1000000))==='cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0')
 req(crc(from64("MTIzNDU2Nzg5"))===0xcbf43926)
 req(str(inflate(Uint8Array.of(203,72,205,201,201,7,0),5))==='hello')
 req(str(inflate(Uint8Array.of(1,3,0,252,255,97,98,99),3))==='abc')
 let rejects=0
 for(const b of [[7],[1,3,0,252,255,97],[1,3,0,252,255,97,98,99]])try{
  inflate(Uint8Array.from(b),2)
 }catch{rejects++}
 req(rejects===3)
}
check()

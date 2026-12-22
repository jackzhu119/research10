// A stable two-pass radix partition for (old class, next 12-bit display).
// Index is orientation code. Its highest bit names the newest relative sign.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
struct Entry {uint32_t key,idx;};
extern "C" int refine(int n,const int32_t* past,const int32_t* coord,int32_t* out){
    if(n<1||n>(1<<20))return -1;
    std::vector<Entry> a(n),b(n);
    for(int i=0;i<n;i++){
        if(coord[i]<0||coord[i]>=4096||past[i]<0||past[i]>=n)return -1;
        a[i]={uint32_t(past[i])*4096U+uint32_t(coord[i]),uint32_t(i)};
    }
    const int bits=(12+__builtin_ctz(unsigned(n))+1)/2;
    const int size=1<<bits;
    std::vector<int> count(size);
    for(int shift:{0,bits}){
        std::fill(count.begin(),count.end(),0);
        for(auto e:a)count[(e.key>>shift)&(size-1)]++;
        int t=0;
        for(auto& x:count){int k=x;x=t;t+=k;}
        for(auto e:a)b[count[(e.key>>shift)&(size-1)]++]=e;
        a.swap(b);
    }
    int id=0;
    for(int i=0;i<n;i++){
        if(i&&a[i].key!=a[i-1].key)id++;
        out[a[i].idx]=id;
    }
    return id+1;
}
struct Class {
    int n=0,ones=0;
    uint32_t one=0,zero=0;
};
extern "C" int stats(int n,const int32_t* id,double* out){
    if(n<2||n>(1<<20))return -1;
    std::vector<Class> q(n);
    for(int i=0;i<n;i++){
        if(id[i]<0||id[i]>=n)return -1;
        auto& s=q[id[i]];s.n++;s.ones+=(i>=n/2);
        s.one|=i;s.zero|=~uint32_t(i);
    }
    int m=__builtin_ctz(unsigned(n))+1;
    double entropy=0,forced=0,unique=0,all=0,mode=0,distinct=0;
    for(auto a:q)if(a.n){
        entropy+=a.n*std::log2(a.n);
        forced+=a.n*(m-__builtin_popcount(a.one&a.zero));
        unique+=a.n==1;
        all+=a.ones==0||a.ones==a.n?a.n:0;
        mode+=std::max(a.ones,a.n-a.ones);distinct++;
    }
    out[0]=m-1-entropy/n;out[1]=forced/n;out[2]=unique/n;
    out[3]=.5+.5*all/n;out[4]=mode/n;out[5]=distinct;
    return 0;
}

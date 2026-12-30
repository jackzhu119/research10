// Exact adjacency for finite int16 traces. Index short anchors, verify the
// *entire* intersection, reject constant intersections and ambiguous minima.
// Input order is irrelevant. No design tables or target flags are accepted.
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <algorithm>
#include <vector>

namespace {
uint64_t key(const int16_t* p) {
    uint64_t k=0;
    for(int i: {0,33,123,279})
        k=(k<<16) | static_cast<uint16_t>(p[i]);
    return k;
}
void insert(int32_t* u,int j,int lag){
    if(!u[1]||u[1]>lag){u[0]=j;u[1]=lag;}
    else if(u[1]==lag){u[0]=-2;}
}
}

extern "C" int exact_chain(const int16_t* x,int n,int width,int limit,int32_t* out){
    if(n<=0 || width<=limit+279 || limit<1)return -1;
    std::unordered_map<uint64_t, std::vector<int>> start;
    for(int i=0;i<n;i++){
        start[key(x+i*width)].push_back(i);
        out[i*4]=-1;out[i*4+1]=0;out[i*4+2]=-1;out[i*4+3]=0;
    }
    for(int i=0;i<n;i++){
        const auto r=x+i*width;
        for(int lag=1;lag<=limit;lag++){
            const auto a=r+lag;auto it=start.find(key(a));
            if(it==start.end())continue;
            if(std::all_of(a+1,r+width,[a](int16_t u){return u==a[0];}))continue;
            for(int j:it->second){
                if(i==j)continue;
                if(std::memcmp(a,x+j*width,sizeof(int16_t)*(width-lag)))continue;
                insert(out+i*4,j,lag);insert(out+j*4+2,i,lag);
            }
        }
    }
    return 0;
}

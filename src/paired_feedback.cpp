// Complete prefix enumeration. Code 0 fixes the first pair's first sign,
// bit j-1 selects the relative orientation of pair j (zero based, j>0).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
struct S {
    double v=0,s=0;
    S operator+(S a)const{return {v+a.v,s+a.s};}
    S operator-(S a)const{return {v-a.v,s-a.s};}
};
struct Queue {
    int used=0;
    S last,total;
    void add(const std::vector<S>& sums,int cap){
        const int d=std::min(cap-used,(int)sums.size()-1);
        if(!used)last=sums[1];
        total=total+sums[d];used+=d;
    }
    S read(int cap)const{
        S a=used==cap?total:total-last;
        return {a.v/used,a.s/used};
    }
};
inline int bit(int code,int j){return j?(code>>(j-1))&1:0;}
}
extern "C" int feedback(int n,int cap,const int64_t* lens,const double* data,
                         double* mu,double* sd,double* tilt){
    int pairs=n/2;
    if(n<2||n>45||cap<2)return -1;
    std::vector<std::vector<S>> suffixes(n);
    std::vector<double> means(n);
    for(int j=0;j<n;j++){
        const int d=lens[j];
        auto& tail=suffixes[j];
        tail.resize(d+1);
        data+=d;
        for(int r=1;r<=d;r++){
            double x=data[-r];tail[r]=tail[r-1]+S{x,x*x};
        }
        means[j]=tail[d].v/d;
    }
    for(int code=0;code<(1<<((n-1)/2));code++){
        Queue banks[2];
        if(n%2)banks[bit(code,pairs)].add(suffixes[n-1],cap);
        double t=0;
        for(int j=pairs-1;j>=0;j--){
            int k=bit(code,j);
            banks[k].add(suffixes[2*j],cap);
            banks[1-k].add(suffixes[2*j+1],cap);
            // The current partial pair never contributes to the tilt.
            t+=(means[2*j]-means[2*j+1])*(1-2*k);
        }
        S a=banks[0].read(cap)+banks[1].read(cap);
        double m=a.v/2, v=a.s/2-m*m;
        mu[code]=m;sd[code]=std::sqrt(v);tilt[code]=t;
        if(!(v>0))return 1;
    }
    return 0;
}

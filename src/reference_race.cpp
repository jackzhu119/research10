// First touch of either wall. No clipping needed until then.
#include <cmath>
#include <cstdint>
extern "C" void race(int cases,int n,int cap,double gain,const double* x,const double* mu,
                     const double* sd,int32_t* ticks,int32_t* edges){
    for(int i=0;i<cases;i++){
        double y=0;
        ticks[i]=n+1;
        edges[i]=n==cap?0:-1;
        for(int j=0;j<n;j++){
            y+=gain*(x[j]-mu[i])/sd[i];
            if(std::abs(y)>=1515.15){
                ticks[i]=j+1;
                edges[i]=y>0?1:2;
                break;
            }
        }
    }
}

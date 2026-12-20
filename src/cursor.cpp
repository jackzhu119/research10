// Independent state for every trial and every coordinate. Unit is one 12-bit position.
#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" void positions(const double* v,const int64_t* n,int trials,double* bounded,
                          double* observed,int64_t* ahead){
    int64_t base=0;
    for(int j=0;j<trials;j++){
        double x=2047.5;
        int64_t start=base;
        for(int64_t i=base;i<base+n[j];i++){
            x=std::clamp(x+v[i],.05*4095.,.95*4095.);
            bounded[i]=std::floor(x);
            observed[i]=NAN;
            ahead[i]=-1;
            if(i==base || bounded[i]!=bounded[i-1]){
                for(int64_t t=start+1;t<i;t++){
                    observed[t]=bounded[start]+(bounded[i]-bounded[start])*double(t-start)/double(i-start);
                    ahead[t]=i-t;
                }
                observed[i]=bounded[i];
                ahead[i]=0;
                start=i;
            }
        }
        base+=n[j];
    }
}

// S779 exact integration over all unordered-origin, ordered predecessor
// triples. Frozen candidate scores only. Ground truth is used for credit
// after the prediction rule is fixed. No fast-math or tolerance tuning.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
inline double credit(const double *restrict_x,const double *b,const double *c,
                     const double *w, int y,int k){
    double target = ((restrict_x[y]+b[y])+c[y])+w[y];
    double best=target;
    for (int l=0;l<k;++l) {
        const double v=((restrict_x[l]+b[l])+c[l])+w[l];
        if (target<v-1.e-12) return 0.;
        if (v>best) best=v;
    }
    int ties=0;
    for (int l=0;l<k;++l) {
        const double v=((restrict_x[l]+b[l])+c[l])+w[l];
        ties+=v>=best-1.e-12;
    }
    return 1./ties;
}
}
// s: (5,n,k) in C order. y has n-3 positions indexed into the donor vocabulary,
// -1 if held key not covered. out: (3,n-3), history, joint, refit joint.
extern "C" int64_t compute(int n,int k,const double *s,const int *y,double *out){
    if(n<4 || n>512 || k<1 || k>4096 || !s || !y || !out)return -1;
    int stride=n*k;
    std::vector<double>zero(k,0.);
    const double *b=s+stride,*c=b+stride,*w=c+stride,*t=w+stride;
    int64_t total=0;
    for (int q=3;q<n;++q) {
        int label=y[q-3];
        if(label< -1||label>=k)return -2;
        double a0=0.,a1=0.,a2=0.;
        int64_t m=0;
        for(int i=0;i<n;++i)if(i!=q)
         for(int j=0;j<n;++j)if(j!=q&&j!=i)
          for(int l=0;l<n;++l)if(l!=q&&l!=i&&l!=j){
            if(label>=0){
              a0+=credit(s+i*k,b+j*k,c+l*k,zero.data(),label,k);
              a1+=credit(s+i*k,b+j*k,c+l*k,w+q*k,label,k);
              a2+=credit(t+i*k,t+j*k,t+l*k,w+q*k,label,k);
            }
            ++m;
          }
        if(m!=int64_t(n-1)*(n-2)*(n-3))return -3;
        out[q-3]=a0/m;
        out[n-3+q-3]=a1/m;
        out[2*(n-3)+q-3]=a2/m;
        total+=m;
    }
    return total;
}

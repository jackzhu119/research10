// Burg order 16 on 160 samples at 1000 Hz. Fixed 15-point bin integral.
// Spectra are proportional to band power. The one-sided scale is immaterial
// for correlation, and is recorded explicitly here for portability.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
constexpr int N=160,P=16,B=15;
struct Basis {
    double re[B][P+1], im[B][P+1];
    Basis(){
        for(int i=0;i<B;i++)for(int j=0;j<=P;j++){
            double a=-2*std::acos(-1.)*(10.5+(i+.5)*3/B)*j/1000.;
            re[i][j]=std::cos(a); im[i][j]=std::sin(a);
        }
    }
};
const Basis basis;
double estimate(const float *x,int mode){
    double f[N],b[N],a[P+1]={1.0},copy[P+1];
    double mu=0, beta=0, power=0;
    if(mode){
        for(int j=0;j<N;j++){mu+=x[j]; beta+=x[j]*(j-79.5);}
        mu/=N;
        beta=(mode==2)?beta/(N*(N*N-1.)/12.):0;
    }
    for(int j=0;j<N;j++){
        double y=x[j]-mu-beta*(j-79.5);
        f[j]=b[j]=y;power+=y*y;
    }
    power/=N;
    if(!(power>0))return std::numeric_limits<double>::quiet_NaN();
    for(int m=1;m<=P;m++){
        double cross=0,total=0;
        for(int j=m;j<N;j++){
            const double u=f[j],v=b[j-1];
            cross+=u*v;total+=u*u+v*v;
        }
        if(!(total>0))return std::numeric_limits<double>::quiet_NaN();
        double k=-2*cross/total;
        if(!(std::abs(k)<1.))return std::numeric_limits<double>::quiet_NaN();
        for(int j=N-1;j>=m;j--){
            const double u=f[j],v=b[j-1];
            f[j]=u+k*v;b[j]=v+k*u;
        }
        std::copy(a,a+m,copy);
        for(int j=1;j<m;j++)a[j]=copy[j]+k*copy[m-j];
        a[m]=k;
        power*=1-k*k;
    }
    double res=0;
    for(int h=0;h<B;h++){
        double x=0,y=0;
        for(int j=0;j<=P;j++){
            x+=basis.re[h][j]*a[j];y+=basis.im[h][j]*a[j];
        }
        res+=power/(x*x+y*y);
    }
    return res*(3./B)*(2./1000.);
}
}
extern "C" void evaluate_burg(const float *data,const int64_t *pos,
                              int count,int mode,double *out){
    #pragma omp parallel for schedule(static)
    for(int k=0;k<count;k++)out[k]=estimate(data+pos[k],mode);
}

// Burg order 16 on 160 samples at 1000 Hz. Fixed 15-point bin integral.
// Spectra are proportional to band power. The one-sided scale is immaterial
// for correlation, and is recorded explicitly here for portability.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
#ifndef R10_WINDOW
#define R10_WINDOW 160
#endif
constexpr int N=R10_WINDOW,P=16,B=15;
static_assert(N>P && N<=4096);
struct Basis {
    double re[B][P+1], im[B][P+1];
    explicit Basis(double hz){
        for(int i=0;i<B;i++)for(int j=0;j<=P;j++){
            double a=-2*std::acos(-1.)*(hz-1.5+(i+.5)*3/B)*j/1000.;
            re[i][j]=std::cos(a); im[i][j]=std::sin(a);
        }
    }
};
const Basis basis(12.), low(6.), high(24.);
inline double integrate(const Basis& band, const double *a,double power){
    double res=0;
    for(int h=0;h<B;h++){
        double x=0,y=0;
        for(int j=0;j<=P;j++){
            x+=band.re[h][j]*a[j];y+=band.im[h][j]*a[j];
        }
        res+=power/(x*x+y*y);
    }
    return res*(3./B)*(2./1000.);
}
template<typename Sample>
double estimate(const Sample *x,int mode,double *others=nullptr){
    double f[N],b[N],a[P+1]={1.0},copy[P+1];
    double mu=0, beta=0, power=0;
    if(mode==1 || mode==2){
        for(int j=0;j<N;j++){mu+=x[j]; beta+=x[j]*(j-(N-1.)/2.);}
        mu/=N;
        beta=(mode==2)?beta/(N*(N*N-1.)/12.):0;
    }
    for(int j=0;j<N;j++){
        double y=x[j]-mu-beta*(j-(N-1.)/2.);
        f[j]=b[j]=y;power+=y*y;
    }
    power/=N;
    if(!(power>0))return std::numeric_limits<double>::quiet_NaN();
    for(int m=1;m<=P;m++){
        // Mode 3 is the same raw estimator as 0, evaluated without forming
        // 1-k*k from nearly equal numbers on records with a large DC offset.
        if(mode==3){
            double plus=0,minus=0;
            for(int j=m;j<N;j++){
                const double u=f[j]+b[j-1],v=f[j]-b[j-1];
                plus+=u*u;minus+=v*v;
            }
            if(!(plus>0 && minus>0))return std::numeric_limits<double>::quiet_NaN();
            const double c=minus/(plus+minus),d=plus/(plus+minus);
            const double k=c-d;
            for(int j=N-1;j>=m;j--){
                const double u=c*(f[j]+b[j-1]),v=d*(f[j]-b[j-1]);
                f[j]=u+v;b[j]=u-v;
            }
            std::copy(a,a+m,copy);
            for(int j=1;j<m;j++)a[j]=copy[j]+k*copy[m-j];
            a[m]=k;
            power*=4*c*d;
            continue;
        }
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
    if(others){
        others[0]=integrate(low,a,power);
        others[2]=integrate(high,a,power);
    }
    return integrate(basis,a,power);
}
}
extern "C" void evaluate_burg(const float *data,const int64_t *pos,
                              int count,int mode,double *out){
    #pragma omp parallel for schedule(static)
    for(int k=0;k<count;k++)out[k]=estimate(data+pos[k],mode);
}

extern "C" void evaluate_triad(const float *data,const int64_t *pos,
                              int count,int mode,double *out){
    #pragma omp parallel for schedule(static)
    for(int k=0;k<count;k++){
        out[3*k]=out[3*k+2]=std::numeric_limits<double>::quiet_NaN();
        out[3*k+1]=estimate(data+pos[k],mode,out+3*k);
    }
}

extern "C" void evaluate_f64(const double *data,const int64_t *pos,
                              int count,int mode,double *out){
    #pragma omp parallel for schedule(static)
    for(int k=0;k<count;k++)out[k]=estimate(data+pos[k],mode);
}

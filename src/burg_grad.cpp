// Reverse derivative of the univariate Burg amplitude in burg.cpp.
// Inputs are doubles so that numerical directional checks can use small steps.
#include <cmath>
#include <algorithm>
#include <array>
#include <limits>

namespace {
constexpr int N=160, P=16, B=15;
using Window=std::array<double,N>;
using Filter=std::array<double,P+1>;
struct Basis {
    double re[B][P+1],im[B][P+1];
    Basis(){
        for(int h=0;h<B;++h)for(int i=0;i<=P;++i){
            const double theta=-2*std::acos(-1.)*(10.5+(h+.5)*3/B)*i/1000;
            re[h][i]=std::cos(theta);im[h][i]=std::sin(theta);
        }
    }
};
const Basis basis;

double pass(const double *x,double *grad){
    Window f[P+1],b[P+1];
    Filter a[P+1]={},den={},k={};
    double mean=0,energy=0;
    for(int j=0;j<N;j++)mean+=x[j]/N;
    for(int j=0;j<N;j++){
        f[0][j]=b[0][j]=x[j]-mean;
        energy+=f[0][j]*f[0][j];
    }
    if(!(energy>0))return std::numeric_limits<double>::quiet_NaN();
    double variance=energy/N;
    a[0][0]=1.;
    for(int m=1;m<=P;m++){
        double num=0,total=0;
        for(int j=m;j<N;j++){
            const double u=f[m-1][j],v=b[m-1][j-1];
            num+=u*v;total+=u*u+v*v;
        }
        const double km=-2*num/total;
        if(!(std::abs(km)<1))return std::numeric_limits<double>::quiet_NaN();
        k[m]=km;den[m]=total;
        for(int j=m;j<N;j++){
            const double u=f[m-1][j],v=b[m-1][j-1];
            f[m][j]=u+km*v;b[m][j]=v+km*u;
        }
        for(int j=0;j<=m;j++)a[m][j]=a[m-1][j]+km*a[m-1][m-j];
        variance*=1-km*km;
    }
    double Z=0;
    Filter ga={};
    for(int h=0;h<B;h++){
        double u=0,v=0;
        for(int j=0;j<=P;j++){
            u+=basis.re[h][j]*a[P][j];v+=basis.im[h][j]*a[P][j];
        }
        const double inv=1/(u*u+v*v);
        Z+=inv;
        if(grad)for(int j=0;j<=P;j++)
            ga[j]-=(u*basis.re[h][j]+v*basis.im[h][j])*inv*inv;
    }
    const double amp=std::sqrt((6./1000/B)*variance*Z);
    if(!grad)return amp;
    for(double& g:ga)g*=amp/Z;
    Window gf={},gb={};
    for(int m=P;m>=1;m--){
        const double km=k[m];
        double dk=-amp*km/(1-km*km);
        Filter prev={};
        for(int i=0;i<=m;i++){
            dk+=ga[i]*a[m-1][m-i];
            if(i<m)prev[i]=ga[i]+km*ga[m-i];
        }
        ga=prev;
        for(int j=m;j<N;j++)dk+=gf[j]*b[m-1][j-1]+gb[j]*f[m-1][j];
        Window uf={},ub={};
        const double w=-2*dk/den[m];
        for(int j=m;j<N;j++){
            uf[j]=gf[j]+km*gb[j]+w*b[m][j];
            ub[j-1]=gb[j]+km*gf[j]+w*f[m][j];
        }
        gf=uf;gb=ub;
    }
    double avg=0;
    for(int j=0;j<N;j++){
        gf[j]+=gb[j]+amp*f[0][j]/energy;
        avg+=gf[j]/N;
    }
    for(int j=0;j<N;j++)grad[j]+=gf[j]-avg;
    return amp;
}
}

extern "C" void averaged(int rows,int windows,int derivative,const double *data,double *out,double *grad){
    const int width=N+40*(windows-1);
    for(int i=0;i<rows;i++){
        double sum=0.;
        auto g=grad+i*width;
        if(derivative)std::fill(g,g+width,0.);
        for(int j=0;j<windows;j++)sum+=pass(data+i*width+40*j,derivative?g+40*j:nullptr);
        out[i]=sum/windows;
        if(derivative)for(int j=0;j<width;++j)g[j]/=windows;
    }
}

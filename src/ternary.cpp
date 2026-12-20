// S48. Exact objective for every one- or two-coordinate update.
// C is laid out as (channel,channel,observation) for continuous slice reads.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <limits>

extern "C" void evaluate_edits(
 int n,int d,int nPairs,int count,int threads,
 const double *g,const double *C,const double *cw,const double *numerator,
 const double *variance,const double *other,const int64_t *pair_i,
 const int64_t *pair_j,const double *weight,const int64_t *updates,double *out){
 #pragma omp parallel num_threads(threads)
 {
    std::vector<double> radius(n);
    #pragma omp for schedule(static)
    for(int k=0;k<count;k++){
        const int i=updates[4*k], j=updates[4*k+1];
        const double a=updates[4*k+2], b=updates[4*k+3];
        const double *u=g+i*n,*v=g+j*n,*fu=cw+i*n,*fv=cw+j*n;
        const double *xx=C+(i*d+i)*n,*xy=C+(i*d+j)*n,*yy=C+(j*d+j)*n;
        bool ok=true;
        for(int t=0;t<n;t++){
            const double power=variance[t]+a*(2*fu[t]+a*xx[t])+b*(2*fv[t]+b*yy[t])+2*a*b*xy[t];
            if(!(power>0)){ok=false;break;}
            const double r=std::abs(numerator[t]+a*u[t]+b*v[t])/std::sqrt(power);
            radius[t]=std::max(other[t],r);
        }
        if(!ok){out[k]=std::numeric_limits<double>::infinity();continue;}
        double s=0.;
        for(int l=0;l<nPairs;l++){
            const double x=radius[pair_i[l]],y=radius[pair_j[l]],z=x+y;
            const double gap=z>0 ? (x-y)/z : 0.;
            s+=weight[l]*gap*gap;
        }
        out[k]=s;
    }
 }
}

// Compare every x-vector to every y-vector through their per-trial radii.
extern "C" void cross_edits(int n,int nx,int ny,int nPairs,int threads,
 const double *a,const double *b,const int64_t *ii,const int64_t *jj,
 const double *mass,double *cost){
 #pragma omp parallel num_threads(threads)
 {
    std::vector<double> radius(n);
    #pragma omp for schedule(static)
    for(int x=0;x<nx;x++){
        const double *u=a+x*n;
        for(int y=0;y<ny;y++){
            const double *v=b+y*n;
            for(int h=0;h<n;h++)radius[h]=std::max(u[h],v[h]);
            double s=0.;
            for(int p=0;p<nPairs;p++){
                const double left=radius[ii[p]],right=radius[jj[p]],sum=left+right;
                const double r=sum>0 ? (left-right)/sum : 0.;
                s+=mass[p]*r*r;
            }
            cost[x*ny+y]=s;
        }
    }
 }
}

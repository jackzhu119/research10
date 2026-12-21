// S109. First inconsistent stopping clock. No reached labels or cursor samples.
// Prefix sums restart at each trial to limit cancellation at late memory ages.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Point { double a[2],q[2]; };
struct Moment { double m=0,s=0; int k=0; };
int observed(int d,int cap,int length,const double* x,const double* offset,const double* scale) {
    double p[2]={};
    for(int i=0;i<length;i++){
        for(int j=0;j<d;j++)
            p[j]=std::clamp(p[j]+(.5*.04/1.5)*((x[i*d+j]-offset[j])/scale[j]),-.45,.45);
        for(int j=0;j<d;j++){
            double dr=std::max(0.,.42-std::abs(p[j]));
            double dc=std::max(0.,std::abs(p[1-j])-.25);
            if(dr*dr+dc*dc<=.05*.05)return i+1;
        }
        if(i+1==cap)return cap;
    }
    return -1;
}
}
extern "C" void inconsistent(int T,int d,int own,int cap,int age,int first,int stop,
        int fixed,int count,const int64_t* n,const double* x,const double* initial,
        const int64_t* commands,int64_t* mismatch){
    std::vector<int> offset(T+1,0);
    for(int i=0;i<T;i++)offset[i+1]=offset[i]+n[i];
    std::vector<Point> prefix(offset[T]+T);
    for(int i=0;i<T;i++){
        Point* p=prefix.data()+offset[i]+i;
        p[0]=Point{};
        for(int j=0;j<n[i];j++)for(int l=0;l<d;l++){
            double a=x[(offset[i]+j)*d+l];
            p[j+1].a[l]=p[j].a[l]+a;
            p[j+1].q[l]=p[j].q[l]+a*a;
        }
    }
    for(int id=0;id<count;id++){
        const int64_t* y=commands+id*T;
        mismatch[id]=stop;
        for(int i=first;i<stop;i++){
            double mean[2],scale[2];bool valid=true;
            for(int l=0;l<d;l++){
                Moment b[2];int target=own?l:0;
                if(!fixed)for(int r=i-1;r>=0;r--){
                    int code=y[r]-1;
                    if(code/2!=target)continue;
                    Moment &v=b[code%2];
                    if(v.k>=age)continue;
                    int width=std::min<int>(age-v.k,n[r]),begin=n[r]-width;
                    Point* p=prefix.data()+offset[r]+r;
                    v.m+=p[n[r]].a[l]-p[begin].a[l];
                    v.s+=p[n[r]].q[l]-p[begin].q[l];
                    v.k+=width;
                    if(b[0].k==age && b[1].k==age)break;
                }
                double m=0.,s=0.;int active=0;
                for(int h=0;h<2;h++)if(b[h].k>0){
                    Moment v=b[h];
                    if(v.k<age){
                        for(int r=i-1;r>=0;r--)if(y[r]==1+target*2+h){
                            double last=x[(offset[r+1]-1)*d+l];
                            v.m-=last;v.s-=last*last;break;
                        }
                    }
                    m+=v.m/v.k;s+=v.s/v.k;active++;
                }
                if(!active){mean[l]=initial[2*l];scale[l]=initial[2*l+1];}
                else{
                    mean[l]=m/active;
                    double v=s/active-mean[l]*mean[l];
                    if(!(v>0.)){valid=false;break;}
                    scale[l]=std::sqrt(v);
                }
            }
            if(!valid || observed(d,cap,n[i],x+offset[i]*d,mean,scale)!=n[i]){
                mismatch[id]=i;break;
            }
        }
    }
}

// Exposure lengths vary in physical frames. Missing input ages advance the
// clock without adding a value. The kernel takes no positions or outcomes.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace {
struct Moment {
    double s=0.,q=0.;
    int count=0;
    void append(double x){s+=x;q+=x*x;count++;}
    Moment subtract(Moment a) const{return {s-a.s,q-a.q,count-a.count};}
};
struct History {
    std::vector<Moment> x={Moment{}};
    void push(bool available,double value){
        Moment a=x.back();
        if(available)a.append(value);
        x.push_back(a);
    }
    Moment since(int m) const{
        return x.back().subtract(x[std::max(0,int(x.size())-1-m)]);
    }
};
struct Center {
    double mu=0.,var=-1.;
    bool valid() const {return std::isfinite(mu) && std::isfinite(var) && var>0.;}
};
Center pair_mean(Moment a,Moment b) {
    if(!a.count || !b.count)return {};
    const double mu=.5*(a.s/a.count+b.s/b.count);
    return {mu,.5*(a.q/a.count+b.q/b.count)-mu*mu};
}
using Bank=std::array<History,4>;
Center paired(const Bank& bank,int base,int age) {
    return pair_mean(bank[base].since(age),bank[base+1].since(age));
}
}
// Output shape: (2,4 or 1,high-low+1) in carry/fresh, HH/HV/VH/VV order.
extern "C" int profile_exit(const double* data,int frames,const int* n,const int* goal,
               int rows,int warm,int dim,int missing,int cap,int low,int high,double* cost) {
    if((dim!=1 && dim!=2)||warm<1||warm>=rows||low<1||high<low||missing<0)return 1;
    const int length=high-low+1,paths=dim==1?1:4,width=2*paths*length;
    std::vector<double> radii;
    std::array<Bank,2> full,fresh;
    std::array<History,2> past;
    int index=0;
    for(int i=0;i<rows;i++){
        const int k=goal[i]-1;
        const int a=std::max(0,n[i]-missing);
        if(k<0 || k>=2*dim || n[i]<=0 || n[i]>cap || index+a>frames)return 2;
        if(i>=warm && n[i]<cap && a>0) {
            double total[2]={};
            Center pooled[2];
            for(int j=0;j<dim;j++){
                for(int s=0;s<a;s++)total[j]+=data[(index+s)*dim+j];
                const auto h=past[j].since(1500);
                pooled[j]=pair_mean(h,h);
                if(!pooled[j].valid())return 3;
            }
            const auto start=radii.size();
            radii.resize(start+width);
            double* out=radii.data()+start;
            for(int m=low;m<=high;m++){
                double vel[2][2][2]={};
                for(int j=0;j<dim;j++)for(int q=0;q<dim;q++){
                    auto v=paired(full[j],2*q,m),w=paired(fresh[j],2*q,m);
                    if(!v.valid())v=pooled[j];
                    if(!w.valid())w=v;
                    vel[0][j][q]=std::abs(total[j]-a*v.mu)/std::sqrt(v.var);
                    vel[1][j][q]=std::abs(total[j]-a*w.mu)/std::sqrt(w.var);
                }
                for(int kind=0;kind<2;kind++){
                    for(int route=0;route<paths;route++){
                        const double u=vel[kind][0][route/2],v=vel[kind][1][route%2];
                        out[(kind*paths+route)*length+m-low]=std::max(u,v);
                    }
                }
            }
        }
        for(int l=0;l<n[i];l++){
            const bool observed=l>=missing;
            for(int j=0;j<dim;j++) {
                double value=observed?data[index*dim+j]:0.;
                full[j][k].push(observed,value);
                if(i>=warm)fresh[j][k].push(observed,value);
                if(observed)past[j].push(true,value);
            }
            if(observed)index++;
        }
    }
    if(index!=frames || int(radii.size())<2*width)return 4;
    std::fill(cost,cost+width,0.);
    const int trials=int(radii.size()/width);
    for(int i=0;i<trials;i++)for(int j=0;j<i;j++) {
        auto a=radii.data()+i*width,b=radii.data()+j*width;
        for(int l=0;l<width;l++){
            double den=a[l]+b[l];
            cost[l]+=den>0?std::abs(a[l]-b[l])/den:0.;
        }
    }
    for(int l=0;l<width;l++)cost[l]*=2./(trials*(trials-1));
    return 0;
}

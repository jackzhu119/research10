// S132. Exhaustive backwards update. Labels are absent from the interface.
// Each integer bit is the relative orientation of a completed packet versus
// the penultimate write. The oldest packet has bit zero.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
namespace {
using word=uint64_t;
struct Power {
    double first=0, second=0;
    Power operator+(Power b)const{return {first+b.first,second+b.second};}
    Power operator-(Power b)const{return {first-b.first,second-b.second};}
    Power divide(double d)const{return {first/d,second/d};}
};
struct Tail {
    int n=0;
    Power total;
    Power last;
    Power moments(int L)const{
        if(!n)return {};
        return (n==L?total:total-last).divide(n);
    }
};
struct Packet {
    int length;
    std::vector<Power> tail;
    Packet(const double* x,int n,int L):length(n),tail(std::min(n,L)+1) {
        for(size_t j=1;j<tail.size();j++){
            double u=x[n-j];
            tail[j]=tail[j-1]+Power{u,u*u};
        }
    }
    Tail prepend(Tail h,int L)const{
        int added=std::min(length,L-h.n);
        if(!added)return h;
        if(!h.n)h.last=tail[1];
        h.total=h.total+tail[added];h.n+=added;
        return h;
    }
};
struct Screen {
    const double *x,*obs,*bound;
    int n;
    bool interpolate;
    double step;
    bool same(int j,double want)const{
        return std::isfinite(obs[j]) && std::abs(obs[j]-want)<=(interpolate?1.e-6:0.);
    }
    bool accepts(Power m)const {
        if(m.first<bound[0] || m.first>bound[1])return false;
        double var=m.second-m.first*m.first;
        if(!(var>0))return false;
        double sd=std::sqrt(var);
        if(sd<bound[2] || sd>bound[3])return false;
        double pos=2047.5,old=0.;
        int prior=0;
        for(int j=0;j<n;j++){
            pos=std::clamp(pos+step*((x[j]-m.first)/sd),204.75,3890.25);
            double y=std::floor(pos);
            if(!interpolate){
                if(!same(j,y))return false;
            }else if(j==0 || old!=y){
                if(!same(j,y))return false;
                for(int k=prior+1;k<j;k++){
                    double line=old+(y-old)*double(k-prior)/double(j-prior);
                    if(!same(k,line))return false;
                }
                prior=j;old=y;
            }
        }
        if(interpolate){
            for(int j=prior+1;j<n;j++)if(!std::isnan(obs[j]))return false;
        }
        return true;
    }
};
struct Search {
    std::vector<Packet> input;
    int L;
    Screen before,after;
    word *stat;
    uint8_t *admit;
    void add(int c,word mask,word size){
        word *out=stat+3*c;
        out[0]+=size;out[1]|=mask|(size-1);out[2]|=~mask;
    }
    void solve(int left,word mask,Tail a,Tail b,Tail shifted){
        if(left && (a.n<L || b.n<L)){
            int j=left-1;
            const auto& u=input[j];
            solve(j,mask,u.prepend(a,L),b,u.prepend(shifted,L));
            solve(j,mask|(word(1)<<j),a,u.prepend(b,L),shifted);
            return;
        }
        // If both are full, their contents (and shifted) cannot change.
        // Low 'left' bits are unconstrained. Never count only one representative.
        const word size=word(1)<<left;
        stat[9]++;stat[10]+=size;
        const auto other=b.moments(L);
        bool u=before.accepts((a.moments(L)+other).divide(1+(a.n&&b.n)));
        bool v=after.accepts((shifted.moments(L)+other).divide(1+(b.n!=0)));
        if(!(u||v))return;
        if(u)add(0,mask,size);
        if(v)add(1,mask,size);
        if(u&&v)add(2,mask,size);
        std::memset(admit+mask,int(u)+2*int(v),size);
    }
};
}
extern "C" int solve_history(int n,int L,double speed,int interpolate,const int64_t *lengths,
                            const double* raw,const double *observed,const int64_t *count,
                            const double *bounds,uint64_t *out,uint8_t *admit){
    if(n<1 || n>25 || L<2 || !(speed>0))return 1;
    Search search{};
    search.L=L;search.stat=out;search.admit=admit;
    const double *p=raw;
    for(int j=0;j<n;j++){
        search.input.emplace_back(p,lengths[j],L);
        p+=lengths[j];
    }
    search.before={p,observed,bounds,(int)count[0],interpolate!=0,speed};
    search.after={p+lengths[n],observed+count[0],bounds+4,(int)count[1],interpolate!=0,speed};
    Packet anchor(p,lengths[n],L);
    search.solve(n,0,{}, {},anchor.prepend({},L));
    return out[10]==(word(1)<<n)?0:2;
}

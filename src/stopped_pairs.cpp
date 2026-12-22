// S172. The two orientation branches share the entire first trajectory.
// Paths are indexed by the first sign of every post-reference pair.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {
struct Sum {
    double s=0,q=0;
    Sum operator+(Sum w)const{return {s+w.s,q+w.q};}
    Sum operator-(Sum w)const{return {s-w.s,q-w.q};}
};
struct Segment {int i,n;};
struct Motion {int duration,integer,contact,invalid;};
struct Tree {
    int M,N,L,W;
    bool stop;
    const double* data;
    int32_t* dest;
    std::vector<std::vector<Sum>> prefix;
    std::vector<Segment> slot[2];
    bool failed=false;
    Tree(int m,int n,int cap,bool s,const double* d,int32_t* y):
        M(m),N(n),L(cap),W((1<<m)-1),stop(s),data(d),dest(y),prefix(2*m,std::vector<Sum>(n+1)){
        for(int i=0;i<2*M;i++)for(int j=0;j<N;j++){
            double x=data[i*N+j];prefix[i][j+1]=prefix[i][j]+Sum{x,x*x};
        }
    }
    Motion move(int i){
        double mu=0,sq=0,sd=std::sqrt(1.2);
        int sides=0,invalid=0;
        for(int k=0;k<2;k++){
            const auto& h=slot[k];
            if(h.empty())continue;
            int size=0;
            Sum a;
            for(auto it=h.rbegin();it!=h.rend()&&size<L;++it){
                int take=std::min(L-size,it->n);
                const auto& f=prefix[it->i];
                a=a+(f[it->n]-f[it->n-take]);size+=take;
            }
            if(size<L){
                Segment u=h.back();
                double w=data[u.i*N+u.n-1];
                a=a-Sum{w,w*w};
            }
            mu+=a.s/size;sq+=a.q/size;sides++;
        }
        if(sides){
            mu/=sides;sq/=sides;
            double var=sq-mu*mu;
            if(!std::isfinite(var)||var<0)failed=true;
            if(var>0)sd=std::sqrt(var);
            else{mu=0;invalid=1;}
        }
        double v=0;
        int d=0;
        for(int k=0;k<N;k++){
            v=std::clamp(v+54.6*(data[i*N+k]-mu)/sd,-1842.75,1842.75);
            if(!k)d=int(std::floor(2047.5+v));
            if(std::abs(v)>=1515.15)return {stop?k+1:N,d,v>0?1:2,invalid};
            if(!stop)break;
        }
        return {N,d,0,invalid};
    }
    void save(int off,int j,int code,Motion u){
        int pos=off*W+(1<<j)-1+code;
        dest[pos]=u.duration;dest[pos+W]=u.integer;dest[pos+2*W]=u.contact;dest[pos+3*W]=u.invalid;
    }
    void expand(int j,int code){
        Motion a=move(2*j);
        for(int k=0;k<(j?2:1);k++){
            int c=code+(k?(1<<(j-1)):0);
            save(0,j,c,a);
            slot[k].push_back({2*j,a.duration});
            Motion b=move(2*j+1);
            save(4,j,c,b);
            slot[1-k].push_back({2*j+1,b.duration});
            if(j+1<M)expand(j+1,c);
            slot[1-k].pop_back();slot[k].pop_back();
        }
    }
};
}
extern "C" int simulate_orders(int m,int n,int cap,int stop,const double* data,int32_t* y){
    if(m<2||m>20||cap<2||n<1)return -1;
    Tree a(m,n,cap,stop!=0,data,y);
    a.expand(0,0);
    return a.failed?-1:0;
}

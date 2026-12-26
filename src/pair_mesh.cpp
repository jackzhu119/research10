// S365. See pair_design.py for the Bellman equation, error bound and a
// complete inventory sampler. Backward DP, only two horizon layers held.
// Each index stores (optimal upper program with inherited bonus,
// actual pair objective WITHOUT bonus, actual immediate single reward).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using std::size_t;
struct Cell {double hi=0,lo=0,f=0;};
struct Law {double single=0, pair=0, first=0, correct=0, full=0;};
struct OrderDecision {
    int child[2]={-1,-1};
    double fixed[3]={0.,0.,0.}; // uniform, single, reserved
    std::vector<double> p;
    std::vector<uint16_t> next;
};
struct Node {
    int index=0;
    unsigned __int128 paths=1, reserved=1;
    std::array<Law,4> laws{};
    std::vector<Cell> value;
    explicit Node(int n):value(n+1){}
};
static double unit(double p){return 4*p*(1-p);}
static double joint(double p,double a,double b) {
    double x=p*a,y=(1-p)*b;
    return x+y==0?0:4*x*y/(x+y);
}
struct Solver {
    int M;
    bool keep=false;
    std::vector<OrderDecision> policy;
    std::vector<double> u,c,d;
    explicit Solver(int n): M(n), u(M+1),c(M+2),d(M+1){
        for(int i=0;i<=M;i++){double v=2.*i/M;u[i]=v*v;}
    }
    Node build(const Node *A,const Node *B,bool no_low=false) {
        Node h(M);
        OrderDecision* record=nullptr;
        if(keep){
            h.index=int(policy.size());policy.emplace_back();
            record=&policy.back();
            if(A)record->child[0]=A->index;
            if(B)record->child[1]=B->index;
            if(A&&B){record->p.resize(M+1);record->next.resize(M+1);}
        }
        if (!A&&!B) throw std::runtime_error("no successor");
        if (!A||!B) {
            const Node &a=A?*A:*B;
            h.paths=a.paths;h.reserved=no_low&&A?0:a.reserved;
            h.laws=a.laws;
            for(auto &l:h.laws){l.first=0;l.correct+=1;}
            std::fill(h.value.begin(),h.value.end(),Cell{a.value[0].hi,a.value[0].lo,0.});
            return h;
        }
        h.paths=A->paths+B->paths;
        unsigned __int128 count=no_low?0:A->reserved;
        h.reserved=count+B->reserved;
        for(int t=0;t<4;t++) {
            auto &l=h.laws[t];
            auto &v=A->laws[t],&w=B->laws[t];
            // uniform over complete paths, one-step optimum, reserved,
            // uniform over viable actions
            double p=t==0?double(A->paths)/double(h.paths):t==1?std::clamp(.5+(v.single-w.single)/8.,0.,1.):
                t==2?(h.reserved?double(count)/double(h.reserved):0.):.5;
            if(keep&&t<3)record->fixed[t]=p;
            l.first=unit(p);l.single=l.first+p*v.single+(1-p)*w.single;
            double j=joint(p,v.first,w.first);
            l.pair=j+p*v.pair+(1-p)*w.pair;
            l.correct=std::max(p,1.-p)+p*v.correct+(1-p)*w.correct;
            l.full=double(j>0)+p*v.full+(1-p)*w.full;
        }
        auto &a=A->value,&b=B->value;
        // Intersections of successive lines of the lower envelope in p.
        c[0]=1;c[M+1]=0;
        for(int j=0;j<=M;j++) {
            d[j]=a[j].hi-b[M-j].hi;
            if(j){
                double s=std::max(0.,a[j].hi-a[j-1].hi);
                double t=std::max(0.,b[M-j+1].hi-b[M-j].hi);
                double v=s+t>0?t/(s+t):c[j-1];
                if(v>c[j-1]+1e-6 && s+t>1e-10)throw std::runtime_error("envelope");
                c[j]=std::min(c[j-1],v);
            }
        }
        for(int i=0;i<=M;i++) {
            double w=u[i];
            int l=0,r=M;
            while(l<r){
                int k=(l+r)/2;
                if(d[k]+4*w*(1-2*c[k+1])>=0)r=k;else l=k+1;
            }
            double p=std::clamp(w>0?.5+d[l]/(8*w):double(d[l]>0),c[l+1],c[l]);
            auto &z=h.value[i];z.f=unit(p);
            z.hi=w*z.f+p*a[l].hi+(1-p)*b[M-l].hi;
            if(keep){record->p[i]=p;record->next[i]=uint16_t(l);}
            for(int j=std::max(0,l-1);j<=std::min(M,l+1);j++){
                auto &v=a[j],&o=b[M-j];
                double act=joint(p,v.f,o.f)+p*v.lo+(1-p)*o.lo;
                if(keep&&act>z.lo)record->next[i]=uint16_t(j);
                z.lo=std::max(z.lo,act);
            }
            if(!(z.lo+w*z.f<=z.hi+1e-8))throw std::runtime_error("primal check");
        }
        return h;
    }
    void row(std::string mode,int n,int x,size_t states,const Node &h)const{
        auto z=h.value[0];
        std::cout<<mode<<','<<n<<','<<x<<','<<M<<','<<states<<','<<std::log2(double(h.paths))<<','
            <<std::log2(double(h.reserved))<<','<<z.lo<<','<<z.hi<<','<<z.hi-z.lo;
        for(auto &v:h.laws)
            std::cout<<','<<v.pair<<','<<v.single<<','<<v.correct/n<<','<<v.full/(n-1);
        std::cout<<'\n';
    }
    void inventory(int n){
        std::vector<Node> prev;prev.emplace_back(M);size_t count=1;
        for(int r=1;r<=n;r++){
            std::vector<Node> next;next.reserve(r+1);
            for(int j=0;j<=r;j++){
                next.push_back(build(j?&prev[j-1]:nullptr,j<r?&prev[j]:nullptr));count++;
                if(r>=4&&j>=2&&j<=r/2&&(r<=12||j==r/2||3*j==r||4*j==r||10*j==r))
                    row("inventory",r,j,count,next.back());
            }
            prev.swap(next);
        }
    }
    void tour(int quota) {
        // A suffix key carries 8 remaining labeled edge counts in 4-bit
        // fields and the state in the top byte. Start/end at source 2.
        // Generate only suffixes with an actual path to that terminal.
        if(keep){policy.clear();policy.emplace_back();}
        using Key=uint64_t;
        constexpr Key codes=(Key(1)<<32)-1;
        struct Arc {Key key; int bit; size_t child;};
        std::vector<Node> prev;prev.emplace_back(M);
        std::vector<Key> keys={Key(2)<<32};size_t count=1;
        if(quota>15)throw std::runtime_error("nibble overflow");
        for(int r=1;r<=8*quota;r++){
            std::vector<Arc> list;list.reserve(2*prev.size());
            for(size_t i=0;i<prev.size();i++){
                int v=keys[i]>>32,b=v/2;Key x=keys[i]&codes;
                for(int t=0;t<=1;t++){
                    int u=2*t+1-v%2,shift=4*(2*u+b);
                    if(int((x>>shift)&15)>=quota)continue;
                    list.push_back({(Key(u)<<32)+x+(Key(1)<<shift),b,i});
                }
            }
            std::sort(list.begin(),list.end(),[](const Arc &a,const Arc &b){return a.key<b.key;});
            std::vector<Node> next;keys.clear();next.reserve(list.size());
            for(size_t i=0;i<list.size();) {
                Key key=list[i].key;
                const Node *a[2]={nullptr,nullptr};
                while(i<list.size()&&list[i].key==key){
                    auto v=list[i++];
                    if(a[v.bit])throw std::runtime_error("duplicate arc");
                    a[v.bit]=&prev[v.child];
                }
                int u=key>>32;
                bool forbidden=((key>>(8*u))&255)==1;
                keys.push_back(key);
                next.push_back(build(a[0],a[1],forbidden));count++;
            }
            prev.swap(next);
        }
        if(prev.size()!=1||keys[0]>>32!=2||prev[0].paths!=8*prev[0].reserved)
            throw std::runtime_error("terminal");
        if(!keep)row("tour",8*quota,quota,count,prev[0]);
    }
};
#ifndef PAIR_MESH_LIBRARY
int main(int argc,char **argv){
    if(argc!=4)return 2;
    std::cout<<std::setprecision(15);
    int m=std::stoi(argv[3]),n=std::stoi(argv[2]);
    if(m<1||m>32768||n<1||n>127)return 2;
    Solver s(m);
    if(std::string(argv[1])=="inventory")s.inventory(n);
    else if(std::string(argv[1])=="tour")s.tour(n);
    else return 2;
}
#endif

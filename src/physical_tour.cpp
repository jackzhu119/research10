// S374. The order law sees no item bits. Four independent item decks
// are consumed on arrival, never on the given initial display. Opposite
// phases imply both future bit choices debit different decks, hence H16
// factors through their four CURRENT single-symbol harmonic rewards.
#define PAIR_MESH_LIBRARY
#include "pair_mesh.cpp"
#include <random>
#include <cassert>
#include <numeric>
#include <map>
using namespace std;
constexpr int MESH=128;
constexpr int NSTAT=7;
using Stats=array<double,NSTAT>;
static const char *metric[NSTAT]={"pair","physical","menu","full","guess","bit_guess","entropy"};
static const char *policy[4]={"uniform","single","reserved","pair"};
static double entropy(double p){return p<=0||p>=1?0.:-p*log2(p)-(1-p)*log2(1.-p);}
static double high(double p){return max(p,1-p);}
struct Summary {
    long double s=0,t=0;
    long long n=0;
    void add(double x){s+=x;t+=x*x;n++;}
    double avg()const{return s/n;}
    double se()const{return sqrtl(max(0.L,t-s*s/n)/n/(n-1));}
};
struct Bits {
    double p[2][16][16]{};
    Bits(){
        double v[16][16]{};
        for(int i=0;i<=15;i++)for(int j=0;j<=15;j++){
            if(!i&&!j)continue;
            p[0][i][j]=double(i)/(i+j);
            if(!i||!j){p[1][i][j]=p[0][i][j];continue;}
            double a=clamp(.5+(v[i-1][j]-v[i][j-1])/8.,0.,1.);
            p[1][i][j]=a;
            v[i][j]=unit(a)+a*v[i-1][j]+(1-a)*v[i][j-1];
        }
    }
};
static double prob(const OrderDecision &a,int t,int j){
    if(a.child[0]<0)return 0.;
    if(a.child[1]<0)return 1.;
    return t==3?a.p[j]:a.fixed[t];
}
static int daughter(const OrderDecision &a,int t,int j,int b){
    if(a.child[0]<0||a.child[1]<0||t!=3)return 0;
    return b?MESH-a.next[j]:a.next[j];
}
struct RandomTape {
    double order[120],bits[4][30];
    void draw(mt19937_64 &g,int r) {
        auto u=[&g](){return double(g()>>11)*0x1.0p-53;};
        for(int i=0;i<8*r;i++)order[i]=u();
        for(auto &v:bits)for(int j=0;j<2*r;j++)v[j]=u();
    }
};
static void literal(double p,const double q[2],const double f[4],int u,double h){
    double sum=0,inv=0;bool full=true;
    for(int a=0;a<2;a++)for(int b=0;b<2;b++){
        int i=2*a+1-u%2,j=2*b+u%2;
        for(int l=0;l<2;l++)for(int k=0;k<2;k++){
            double t=(a?1.-p:p)*(b?1.-q[a]:q[a])*(l?1.-f[i]:f[i])*(k?1.-f[j]:f[j]);
            sum+=t;
            if(t>0)inv+=1/t;
            else full=false;
        }
    }
    assert(abs(sum-1.)<1e-11);
    double r=full?256/inv:0.;
    assert(abs(h-r)<1e-10);
}
static Stats sample(const Solver &s,int r,int t,int e,const RandomTape &tape,
        const Bits &B,bool audit){
    int u=2,link=0,id=int(s.policy.size())-1,n=8*r;
    int edges[4][2],bits[4][2];
    for(int i=0;i<4;i++)for(int j=0;j<2;j++){edges[i][j]=r;bits[i][j]=r;}
    Stats z{};
    for(int k=0;k<n;k++){
        assert(id>0);
        const auto &v=s.policy[id];
        double p=prob(v,t,link),q[2]{};
        assert(p>=0&&p<=1);
        if(t==2){
            int a=edges[u][0],b=edges[u][1];
            assert(b>=1&&abs(p-(a+b==1?0.:double(a)/(a+b-1)))<1.e-12);
        }
        double f[4];
        for(int i=0;i<4;i++)f[i]=B.p[e][bits[i][0]][bits[i][1]];
        double pa=f[1-u%2],pb=f[3-u%2];
        if(k+1<n){
            double h[2];
            for(int b=0;b<2;b++){
                if(v.child[b]>=0)
                    q[b]=prob(s.policy[v.child[b]],t,daughter(v,t,link,b));
                h[b]=unit(f[2*b+1-u%2])*joint(q[b],unit(f[u%2]),unit(f[2+u%2]));
            }
            double a=joint(p,unit(q[0]),unit(q[1])),y=joint(p,h[0],h[1]);
            if(audit)literal(p,q,f,u,y);
            assert(y>=0.&&y<=a+1.e-10&&a<=1.+1.e-10);
            z[0]+=a;z[1]+=y;z[2]+=(a>0);z[3]+=(y>0);
        }
        z[4]+=high(p)/n;z[5]+=max(p*high(pa),(1-p)*high(pb))/n;
        z[6]+=entropy(p)+p*entropy(pa)+(1-p)*entropy(pb);
        int b=tape.order[k]<p?0:1;
        link=daughter(v,t,link,b);id=v.child[b];
        --edges[u][b];assert(edges[u][b]>=0);
        u=2*b+1-u%2;
        int at=2*r-bits[u][0]-bits[u][1];assert(at>=0&&at<2*r);
        int l=tape.bits[u][at]<f[u]?0:1;
        --bits[u][l];assert(bits[u][l]>=0);
    }
    assert(id==0&&u==2);
    for(int i=0;i<4;i++)for(int j=0;j<2;j++)assert(bits[i][j]==0&&edges[i][j]==0);
    return z;
}
static void run(int r,int repeats){
    Solver s(MESH);s.keep=true;s.tour(r);
    mt19937_64 gen(3740120+r);
    Bits bits;RandomTape tape;
    Summary stat[2][4][4][NSTAT]{};
    for(int j=0;j<repeats;j++){
        tape.draw(gen,r);
        Stats cur[2][4];
        for(int e=0;e<2;e++)for(int t=0;t<4;t++)
            cur[e][t]=sample(s,r,t,e,tape,bits,j<512);
        for(int e=0;e<2;e++)for(int t=0;t<4;t++)for(int a=0;a<NSTAT;a++){
            double x=cur[e][t][a];
            stat[e][t][0][a].add(x);
            stat[e][t][1][a].add(x-cur[e][2][a]);
            stat[e][t][2][a].add(x-cur[e][0][a]);
            stat[e][t][3][a].add(x-cur[0][t][a]);
        }
    }
    for(int e=0;e<2;e++)for(int t=0;t<4;t++)for(int a=0;a<NSTAT;a++){
        cout<<r<<","<<repeats<<","<<(e?"optimized":"shuffle")<<","<<policy[t]<<","<<metric[a];
        for(int j=0;j<4;j++)cout<<","<<stat[e][t][j][a].avg()<<","<<stat[e][t][j][a].se();
        cout<<"\n";
    }
}
int main(int argc,char**argv){
    int n=argc>1?stoi(argv[1]):131072;
    if(n<2)return 2;
    cout<<setprecision(14)<<"r,repeats,bits,order,metric,mean,se,vs_reserved,se_reserved,vs_uniform,se_uniform,vs_bits,se_bits\n";
    run(10,n);run(12,n);
}

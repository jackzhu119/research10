// S587. Search for a fixed assignment. The independently verified witness is sufficient.
#include <array>
#include <random>
#include <cmath>
#include <iostream>
#include <algorithm>
using namespace std;
using Order = array<int,36>;
using Slots = array<array<int,2>,36>;
int edge[36], share[36][36], first_t[24][36], last_t[24][36], trans[5][36];
int orbit[36][36], index_orbit[126][5][2];
int n_orbits=0;
int advance_slot(int i,int s){return i==35?35:i/5*5+(i+s)%5;}
void init(){
    for(int i=0;i<36;i++){
        for(int h=0;h<5;h++)trans[h][i]=advance_slot(i,h);
        int u=i%12,v=(u+3+i/12)%12;
        edge[i]=(1<<u)|(1<<v);
        for(int op=0;op<24;op++){
            int a=(op%12+(op/12?12-u:u))%12,b=(op%12+(op/12?12-v:v))%12;
            first_t[op][i]=min(a,b);last_t[op][i]=max(a,b);
        }
    }
    for(int i=0;i<36;i++)for(int j=0;j<36;j++)share[i][j]=!!(edge[i]&edge[j]);
    for(int i=0;i<36;i++)for(int j=i+1;j<36;j++)if(!orbit[i][j]){
        for(int s=0;s<5;s++){
            int a=trans[s][i],b=trans[s][j];orbit[a][b]=orbit[b][a]=n_orbits+1;
            index_orbit[n_orbits][s][0]=a;index_orbit[n_orbits][s][1]=b;
        }
        n_orbits++;
    }
    if(n_orbits!=126)exit(2);
}
int loss(const Order& x, int &excess){
    excess=0;
    int ans=0;
    for(auto &g:index_orbit){
        int c=0;
        for(auto &p:g)c+=share[x[p[0]]][x[p[1]]];
        ans+=(c-1)*(c-2)/2;
        if(c>2)excess+=c-2;
    }
    return ans;
}
array<int,5> turns,operations;
bool place(const Order& x,int j,int used){
    if(j==5)return true;
    for(int k=0;k<5;k++)if(!(used&(1<<k))){
        turns[j]=k;
        for(int r=0;r<24;r++){
            operations[j]=r;
            bool legal=true;
            for(int i=0;j&&i<36&&legal;i++){
                int prev=x[trans[turns[j-1]][i]],cur=x[trans[k][i]];
                if(12+first_t[r][cur]-last_t[operations[j-1]][prev]<3)legal=false;
            }
            if(legal&&place(x,j+1,used|(1<<k)))return true;
        }
        if(!j)break;
    }
    return false;
}

// Optional reflection symmetry. The slot involution R sends s to k-s,
// while the column involution J reverses each cycle of 5 and permutes cycles.
// R(x[i])=x[J(i)] means the pair constraints are duplicated by a mirror.
void reflection(int k,Order& J,Order& R){
    int fixed=(k%2)?3:1;
    for(int i=0;i<36;i++){
        int a=i/5;
        int b=a<fixed?a:fixed+((a-fixed)^1);
        J[i]=i==35?35:b*5+(5-i%5)%5;
        R[i]=(i/12)*12+(24+k-i%12-3-i/12)%12;
    }
}
int main(int argc,char**argv){
    init();mt19937 rng(argc>2?atoi(argv[2]):587);
    int best=500;
    int iters=argc>1?atoi(argv[1]):120000;
    int penalty=argc>3?atoi(argv[3]):2;
    int duration=argc>4?atoi(argv[4]):400;
    int legal=500;
    for(int rep=0;rep<duration;rep++){
        Order a;
        Order J,R;
        bool mirror=argc>5;
        if(mirror){
            reflection(atoi(argv[5]),J,R);
            for(int d=0;d<2;d++){
                int pool[36],m=0;
                for(int i=0;i<36;i++)if(d?R[i]>i:R[i]==i){
                    int j=rng()%(m+1);pool[m]=i;swap(pool[j],pool[m]);m++;
                }
                for(int i=0;i<36;i++)if(d?J[i]>i:J[i]==i){
                    if(!m)exit(3);
                    int u=pool[--m];if(rng()%2)u=R[u];
                    a[i]=u;a[J[i]]=R[u];
                }
                if(m)exit(4);
            }
        }else for(int i=0;i<36;i++){
            int j=rng()%(i+1);a[i]=i;swap(a[i],a[j]);J[i]=i;
        }
        int extra;int cost=loss(a,extra);
        cost+=penalty*extra;
        for(int t=0;t<iters;t++){
            int i=rng()%36,j=rng()%36;
            if(mirror){
                if(rng()%10==0){while(J[i]!=i)i=rng()%36;while(J[j]!=j)j=rng()%36;}
                else {while(J[i]==i)i=rng()%36;while(J[j]==j)j=rng()%36;}
            }
            if(i==j)continue;
            swap(a[i],a[j]);if(J[i]!=i&&J[i]!=j)swap(a[J[i]],a[J[j]]);
            int b=loss(a,extra);b+=penalty*extra;
            double temp=(mirror?1.9:1.)*(1.25+penalty*.85)*exp(-2.65*t/iters);
            if(b>cost && (rng()+.5)/4294967296.>=exp((cost-b)/temp)){
                swap(a[i],a[j]);if(J[i]!=i&&J[i]!=j)swap(a[J[i]],a[J[j]]);continue;
            }
            cost=b;
            if(cost<best){cerr<<"best "<<cost<<" trial "<<rep<<" iteration "<<t<<endl;best=cost;}
            if(extra==0 && cost<legal && place(a,0,0)){
                legal=cost;cerr<<"legal "<<legal<<" trial "<<rep<<" iteration "<<t<<endl;
                for(auto z:a)cout<<z<<" ";
                cout<<endl;
                for(auto z:turns)cout<<z<<" ";
                cout<<endl;
                for(auto z:operations)cout<<z<<" ";
                cout<<endl;
                if(cost==0 || argc<3)return 0;
            }
        }
    }
    return legal<500?0:1;
}

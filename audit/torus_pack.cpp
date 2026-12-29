// Enumerate sets of 4 translation orbits of 3 flashes on the toroidal board.
// Usage: executable 0 or 1 for horizontal or diagonal generator.
// Standard output is binary. Each record contains 12 native-endian
// uint64_t masks in one admissible order. Triples of fixed flashes are
// included. See space_bound.cpp for different enumeration and counting.
#include <vector>
#include <array>
#include <unordered_map>
#include <iostream>
#include <algorithm>
#include <stdint.h>
using namespace std;
using U=uint64_t;
using F=array<U,3>;
int sh,regular;
vector<U> fixedv;
int move3(int i,int j){return ((i/6+2*j*sh)%6)*6+(i%6+2*j)%6;}
int get(U& a){int v=__builtin_ctzll(a);a&=a-1;return v;}
U avoid[36];
vector<F> B;
vector<U> cnt;
int g[36];
void build_at(int k,U x,U candidates){
 if(k==0){
   F f={x,0,0};U c=x;U code=0;
   while(c){
     int i=get(c);
     for(int j=1;j<3;j++)f[j]|=1ull<<move3(i,j);
     code+=1ull<<(4*g[i]);
   }
   if(f[0]==f[1]){ fixedv.push_back(f[0]);return; }
   if(f[0]>f[1]||f[0]>f[2]||__builtin_popcountll(f[0]&f[1])>1)return;
   B.push_back(f);cnt.push_back(code);return;
 }
 while(candidates){
    int v=get(candidates);
    build_at(k-1,x|(1ull<<v),candidates&~avoid[v]);
 }
}
int no[12],pathv[12];
bool walk(int p,int prev,int last,int left){
 if(!left)return true;
 int z=left&no[prev]&no[last];
 while(z){
   int v=__builtin_ctz(z);z&=z-1;
   pathv[p]=v;
   if(walk(p+1,last,v,left^(1<<v)))return true;
 }
 return false;
}
bool layout(array<U,12>&o){
 for(int i=0;i<12;i++){
   no[i]=0;
   for(int j=0;j<12;j++)if(!(o[i]&o[j]))no[i]|=1<<j;
 }
 for(int i=0;i<12;i++){
    pathv[0]=i;
    int z=no[i];while(z){
      int j=__builtin_ctz(z);z&=z-1;
      pathv[1]=j;
      if(walk(2,i,j,4095^(1<<i)^(1<<j)))return true;
    }
 }
 return false;
}
int main(int argc,char**argv){
 if(argc!=2||(string(argv[1])!="0"&&string(argv[1])!="1"))return 2;
 sh=atoi(argv[1]);
 for(int i=0;i<36;i++)for(int j=0;j<36;j++){
   int r=abs(i/6-j/6),c=abs(i%6-j%6);
   if(min(r,6-r)<2&&min(c,6-c)<2)avoid[i]|=1ull<<j;
 }
 fill(g,g+36,-1);int group=0;
 for(int i=0;i<36;i++)if(g[i]<0){
   for(int j=0;j<3;j++)g[move3(i,j)]=group;
   group++;
 }
 build_at(6,0,(1ull<<36)-1);
 regular=B.size();
 sort(fixedv.begin(),fixedv.end());
 for(int i=0;i<int(fixedv.size());i++)for(int j=i+1;j<int(fixedv.size());j++){
   U p=fixedv[i],q=fixedv[j];if(p&q)continue;
   for(int k=j+1;k<int(fixedv.size());k++){
     U z=fixedv[k];if((p|q)&z)continue;
     U c=p|q|z,code=0;
     while(c){int t=get(c);code|=1ull<<(4*g[t]);}
     B.push_back({p,q,z});cnt.push_back(code);
   }
 }
 int n=B.size();
 vector<vector<unsigned char>> ok(n,vector<unsigned char>(n));
 unordered_map<U,vector<pair<int,int>>> both;
 int n2=0;U target=0x222222222222ull;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
   U c=cnt[i]+cnt[j];
   if((c+0x555555555555ull)&0x888888888888ull)continue;
   bool valid=true;for(U x:B[j])for(U y:B[i])if(__builtin_popcountll(x&y)>1){valid=false;break;}
   if(i>=regular && B[i][2]>=B[j][0]) valid=false;
   if(valid){
     ok[i][j]=1;
     both[c].push_back({i,j});n2++;
   }
 }
 int count=0,ordered=0;
 for(const auto& u:both){
    auto h=both.find(target-u.first);if(h==both.end())continue;
    for(auto [a,b]:u.second)for(auto [c,d]:h->second){
      if(b>=c||!ok[a][c]||!ok[a][d]||!ok[b][c]||!ok[b][d])continue;
      count++;
      array<U,12> t;int j=0;
      for(int i:{a,b,c,d})for(U v:B[i])t[j++]=v;
      if(!layout(t))continue;
      U f[12];for(int j=0;j<12;j++)f[j]=t[pathv[j]];
      cout.write((char*)f,sizeof(f));ordered++;
    }
 }
 cerr<<sh<<" "<<n<<" "<<n2<<" "<<both.size()<<" "<<count<<" "<<ordered<<endl;
}

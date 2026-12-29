// S595. Independent verifier for a restricted board-design bound.
// No classifier, recorded data or previous enumerator output is read.
// Compile with g++ -O3 -std=c++17 -march=native and run without options.
//
// A 12-flash sequence is invariant AS A SET under an order-three grid
// translation. Up to board isometry these are (0,2) or (2,2). Fixed
// flashes are included. A flash invariant under that translation occupies
// two complete cell orbits. Two of them sharing a cell would share its
// entire orbit, inconsistent with distinct two-flash codes. Thus at most
// six fixed flashes, and their number is divisible by three.
//
// Independent search: choose the fixed flashes one by one, then extend
// with increasing free orbits. The last orbit must fill a prescribed
// vector of remaining exposures. A set is admissible iff all cells occur
// twice, different flashes meet in at most one cell, and a Hamiltonian
// ordering exists in which each consecutive triple is disjoint.
#include <array>
#include <vector>
#include <algorithm>
#include <iostream>
#include <map>
#include <unordered_map>
#include <cstdint>
#include <cassert>
using namespace std;
using U=uint64_t;
int delta(int u,int v){int z=abs(u-v);return min(z,6-z);}
int weight(int i,int j){
 int dx=delta(i/6,j/6),dy=delta(i%6,j%6);
 if(dx<dy)swap(dx,dy);
 if(dx<=1)return -1;
 if(dx==2)return dy==0?4:dy==1?3:1;
 return 0;
}
struct Group {array<U,3> blocks{};U counts=0;int cost=0;};
struct Solver {
 int t,klass[36]{},nall=0;
 vector<Group> fixed,free;
 unordered_map<U,vector<int>> final_orbit;
 long long viable[7]{},ordered[7]{},below[7]{};
 int minimum[7]={999,999,999,999,999,999,999};
 int dist[12]{};
 U arrangement[12];
 int successor(int i){return ((i/6+2*t)%6)*6+(i%6+2)%6;}
 U translate(U set){
   U z=0;
   for(int j=0;j<36;j++)if(set>>j&1)z|=U(1)<<successor(j);
   return z;
 }
 void add(U v,int cost){
   nall++;
   U x=translate(v),y=translate(x);
   if(v>min(x,y))return;
   bool single=x==v;
   if(!single&&__builtin_popcountll(v&x)>1)return;
   Group h;
   h.blocks={v,single?0:x,single?0:y};
   h.cost=(single?1:3)*cost;
   for(int i=0;i<36;i++)if(v>>i&1){
     if(single&&i>min(successor(i),successor(successor(i))))continue;
     h.counts+=U(1)<<(2*klass[i]);
   }
   if(single)fixed.push_back(h);
   else {
     final_orbit[h.counts].push_back((int)free.size());
     free.push_back(h);
   }
 }
 void generate(int n,int start,U v,int cost){
   if(!n){add(v,cost);return;}
   for(int i=start;i<=36-n;i++){
      int s=0;
      for(int j=0;j<start;j++)if(v>>j&1){
        int a=weight(i,j);
        if(a<0){s=-1;break;}
        s+=a;
      }
      if(s>=0)generate(n-1,i+1,v|(U(1)<<i),cost+s);
   }
 }
 static bool compatible(const Group &a,const Group &b){
   // Both sets are invariant. Shift the first flash back to a.blocks[0].
   for(U v:b.blocks)if(v&&__builtin_popcountll(a.blocks[0]&v)>1)return false;
   return true;
 }
 bool extends(int left,int i,int j){
   if(!left)return true;
   int z=left&dist[i]&dist[j];
   while(z){
      int b=__builtin_ctz(z);
      z^=1<<b;
      if(extends(left^(1<<b),j,b))return true;
   }
   return false;
 }
 bool feasible(){
   for(int i=0;i<12;i++){
     int z=0;
     for(int j=0;j<12;j++)if(!(arrangement[i]&arrangement[j]))z|=1<<j;
     dist[i]=z;
   }
   // Enumerate all possible disjoint initial triples. Constrain only
   // distance one and two from every newly placed flash.
   for(int i=0;i<12;i++)for(int j=0;j<12;j++)if(dist[i]>>j&1){
     int allow=dist[i]&dist[j];
     for(int k=0;k<12;k++)if(allow>>k&1)
       if(extends(4095^(1<<i)^(1<<j)^(1<<k),j,k))return true;
   }
   return false;
 }
 // Store each prefix as 2 bit planes: occupied at least once or twice.
 // For the final orbit, look up the required base-4 cell counts.
 void append(int n,int steps,int nfix,U once,U twice,int cost,const vector<int>& left){
   if(steps==1){
     U mask=0;
     for(int j=0;j<36;j++){
       if(j>min(successor(j),successor(successor(j))))continue;
       int need=(twice>>j&1)?0:(once>>j&1)?1:2;
       mask|=U(need)<<(2*klass[j]);
     }
     auto iter=final_orbit.find(mask);
     if(iter==final_orbit.end())return;
     for(int v:iter->second){
       if(!binary_search(left.begin(),left.end(),v))continue;
       const auto &last=free[v];
       copy(last.blocks.begin(),last.blocks.end(),arrangement+n);
       int total=cost+last.cost;
       viable[nfix]++;
       if(total<336)below[nfix]++;
       if(feasible()){
         minimum[nfix]=min(total,minimum[nfix]);ordered[nfix]++;
       }
     }
     return;
   }
   vector<int> common;
   for(auto it=left.begin();it!=left.end();it++){
     int i=*it;
     U a=once,b=twice;bool ok=true;
     for(U z:free[i].blocks){
        if(b&z){ok=false;break;}
        b|=a&z;a|=z;
     }
     if(!ok)continue;
     common.clear();
     for(auto j=it+1;j!=left.end();j++)if(compatible(free[i],free[*j]))common.push_back(*j);
     if(common.empty())continue;
     copy(free[i].blocks.begin(),free[i].blocks.end(),arrangement+n);
     append(n+3,steps-1,nfix,a,b,cost+free[i].cost,common);
   }
 }
 void fix(int n,int count,int start,U taken,int cost,const vector<int>& eligible){
   if(n==count){append(n,(12-n)/3,n,taken,0,cost,eligible);return;}
   for(int i=start;i<int(fixed.size());i++){
     U x=fixed[i].blocks[0];if(taken&x)continue;
     vector<int> next;
     for(int j:eligible)if(compatible(fixed[i],free[j]))next.push_back(j);
     if(next.empty())continue;
     arrangement[n]=x;fix(n+1,count,i+1,taken|x,cost+fixed[i].cost,next);
   }
 }
 void run(int type){
   t=type;int g=0;
   for(int i=0;i<36;i++)if(i<min(successor(i),successor(successor(i)))){
      int j=i;
      for(int k=0;k<3;k++){klass[j]=g;j=successor(j);}
      g++;
   }
   assert(g==12);
   generate(6,0,0,0);
   vector<int> eligible;
   for(int i=0;i<int(free.size());i++)eligible.push_back(i);
   for(int k:{0,3,6}){
     fix(0,k,0,0,0,eligible);
     cout<<(t?"diagonal":"axis")<<","<<nall<<","<<fixed.size()<<","<<free.size()
         <<","<<k<<","<<viable[k]<<","<<below[k]<<","<<ordered[k]<<","
         <<(ordered[k]?minimum[k]:-1)<<endl;
     if(ordered[k]&&minimum[k]<336)throw runtime_error("counterexample");
   }
 }
};
int main(){
 cout<<"class,allowed_masks,fixed_masks,free_orbits,fixed_slots,unordered,below_before_order,ordered,minimum_weight"<<endl;
 for(int k:{0,1})Solver().run(k);
}

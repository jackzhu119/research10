// S30: exchange complete packets, then update the exact finite-history stream.
// No parallel RNG. The caller supplies all permutations and validates schedules.
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace {
constexpr int Max=75, Run=25, Steps=152;
struct Stats {
    double x,y,xx,yy;
    Stats operator+(const Stats &b) const { return {x+b.x,y+b.y,xx+b.xx,yy+b.yy}; }
    Stats operator-(const Stats &b) const { return {x-b.x,y-b.y,xx-b.xx,yy-b.yy}; }
    Stats operator/(double a) const {return {x/a,y/a,xx/a,yy/a};}
};
struct Stream {
    Stats sum{};
    int n=0,first=0,last=0,offset=0,ids[Max]{};
    void add(int id,const Stats *prefix,const int *length){
        ids[last++]=id;
        n+=length[id];
        sum=sum+prefix[id*Steps+length[id]];
        while(n>750){
            const int old=ids[first],take=std::min(n-750,length[old]-offset);
            const Stats *seq=prefix+old*Steps;
            sum=sum-(seq[offset+take]-seq[offset]);
            n-=take;offset+=take;
            if(offset==length[old]){++first;offset=0;}
        }
    }
};
struct State {
    Stream buf[4];
    Stats reference(bool own) const {
        Stats h=(buf[0].sum/buf[0].n+buf[1].sum/buf[1].n)/2.;
        if(own){
            Stats v=(buf[2].sum/buf[2].n+buf[3].sum/buf[3].n)/2.;
            h.y=v.y;h.yy=v.yy;
        }
        // Inverse SD enters only the dominance comparison.
        h.xx=1./std::sqrt(h.xx-h.x*h.x);
        h.yy=1./std::sqrt(h.yy-h.y*h.y);
        return h;
    }
};
inline int side(const Stats &val,const Stats &ref,int y) {
    const double x=(val.x-ref.x)*ref.xx,t=(val.y-ref.y)*ref.yy;
    if(y<2)return std::abs(t)>std::abs(x) ? ((t>0)?1:-1) : 0;
    return std::abs(x)>=std::abs(t) ? ((x>0)?1:-1) : 0;
}
inline void statistic(const int *w,const int *ys,const int *total,double *out){
    int n[4]{},s[4]{};
    for(int i=0;i<Run;i++){s[ys[i]]+=w[i]; n[ys[i]]+=w[i]*w[i];}
    out[0]=out[1]=0.;
    for(int i=1;i<Run;i++){
        int a=ys[i-1],b=ys[i];
        if(a/2!=b/2)continue;
        double pred=double(s[a]*s[b]-(a==b?n[a]:0))/(total[a]*(total[b]-(a==b)));
        out[1-a/2]+=w[i-1]*w[i]-pred;
    }
}
}
extern "C" int packet(int start,int own,int draws,const int *y,const int *length,const int *eligible,
                      const double *input,const int *perms,double *results,int *example) {
    if(start<4||start+Run>Max||draws<1)return 1;
    Stats prefix[Max*Steps]{},mean[Max];
    State initial;
    for(int i=0;i<start+Run;++i){
        if(length[i]<=0||length[i]>=Steps||y[i]<0||y[i]>3)return 2;
        auto p=prefix+i*Steps;
        for(int s=1;s<=length[i];s++) {
            const double *v=input+(i*Steps+s)*4;
            p[s]={v[0],v[1],v[2],v[3]};
        }
        mean[i]=p[length[i]]/length[i];
        if(i<start)initial.buf[y[i]].add(i,prefix,length);
    }
    for(int j=0;j<4;++j)if(initial.buf[j].n==0)return 3;
    State real=initial;
    Stats fixed=real.reference(own),schedule[Run];
    int count[4]{},flat[Run];
    for(int slot=0;slot<Run;++slot){
        const int i=slot+start;
        ++count[y[i]];
        flat[slot]=eligible[i]?side(mean[i],fixed,y[i]):0;
        schedule[slot]=real.reference(own);
        real.buf[y[i]].add(i,prefix,length);
    }
    for(int b=0;b<draws;++b){
        State replay=initial;
        int w[3][Run];
        for(int t=0;t<Run;++t){
            const int j=perms[Run*b+t];
            if(j<0||j>=Run||y[j+start]!=y[t+start])return 4;
            const int id=j+start;
            const Stats now=replay.reference(own);
            w[0][t]=eligible[id]?side(mean[id],now,y[id]):0;
            w[1][t]=eligible[id]?side(mean[id],schedule[t],y[id]):0;
            w[2][t]=flat[j];
            replay.buf[y[id]].add(id,prefix,length);
        }
        for(int m=0;m<3;++m){
            statistic(w[m],y+start,count,results+6*b+2*m);
            if(b<2)std::copy(w[m],w[m]+Run,example+(b*3+m)*Run);
        }
    }
    return 0;
}

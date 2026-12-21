// S111. Only previously completed streams and hypothetical assignments in affines().
// emit() contains no update with the observed trial length as a stopping condition.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace {
struct Partial {double v[2]={},q[2]={};};
}
extern "C" void affines(int sessions,int dim,int hv,int age,int hypotheses,
    const int64_t* n,const double* values,const int8_t* prior,const double* initial,double* out){
    std::vector<int> ix(sessions+1,0);
    for(int i=0;i<sessions;i++)ix[i+1]=ix[i]+n[i];
    // Reverse sums within each packet, for age-truncated tails.
    std::vector<Partial> suffix(ix.back()+sessions);
    for(int i=0;i<sessions;i++){
        Partial* a=suffix.data()+ix[i]+i;
        for(int j=n[i]-1;j>=0;j--)for(int d=0;d<dim;d++){
            double x=values[(ix[i]+j)*dim+d];
            a[j].v[d]=a[j+1].v[d]+x;
            a[j].q[d]=a[j+1].q[d]+x*x;
        }
    }
    for(int k=0;k<hypotheses;k++){
        const int8_t* commands=prior+k*sessions;
        for(int d=0;d<dim;d++){
            double sum=0.,square=0.;int groups=0;
            for(int code=1+2*hv*d;code<=2+2*hv*d;code++){
                int used=0;double last=0.,u=0.,v=0.;
                for(int i=sessions-1;i>=0 && used<age;i--){
                    if(commands[i]!=code)continue;
                    if(used==0)last=values[(ix[i+1]-1)*dim+d];
                    int width=std::min<int>(n[i],age-used);
                    const auto& a=suffix[ix[i+1]+i-width];
                    u+=a.v[d];v+=a.q[d];used+=width;
                }
                if(used){
                    if(used<age){u-=last;v-=last*last;}
                    sum+=u/used;square+=v/used;groups++;
                }
            }
            double* dest=out+2*(k*dim+d);
            if(!groups){dest[0]=initial[2*d];dest[1]=initial[2*d+1];}
            else{
                dest[0]=sum/groups;
                double v=square/groups-dest[0]*dest[0];
                dest[1]=(v>0.?std::sqrt(v):NAN);
            }
        }
    }
}
extern "C" void emit(int count,int dim,int available,int cap,const double* x,
                      const double* states,int64_t* out){
    for(int i=0;i<count;i++){
        const double* q=states+2*dim*i;
        double z[2]={0.,0.};
        int side=-1;int when=-1;
        bool valid=true;
        for(int d=0;d<dim;d++)if(!(q[2*d+1]>0))valid=false;
        for(int t=0;valid && t<available && side<0;t++){
            for(int d=0;d<dim;d++){
                double delta=54.6*(x[t*dim+d]-q[d*2])/q[d*2+1];
                z[d]=std::clamp(z[d]+delta,-1842.75,1842.75);
            }
            for(int d=0;d<dim;d++){
                double gap=std::max(1719.9-std::abs(z[d]),0.);
                double cross=std::max(std::abs(z[1-d])-1023.75,0.);
                if(gap*gap+cross*cross<=204.75*204.75){
                    side=1+2*d+(z[d]<0.);
                    when=t+1;break;
                }
            }
            if(side<0 && t+1==cap){side=0;when=t+1;}
        }
        out[2*i]=side;out[2*i+1]=when;
    }
}

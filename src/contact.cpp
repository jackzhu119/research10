#include <cstdint>
#include <cmath>
#include <algorithm>
// Advance sequentially. End-of-array is no event, never an input to the decision.
extern "C" void online_contact(int n, int dim, const int64_t* available, const double* samples,
                               double scale, int cap, int geometry, int64_t* out){
    int64_t offset=0;
    for(int i=0;i<n;i++){
        double a[2]={0.,0.};
        int label=-1, tick=0;
        while(label<0 && tick<available[i]){
            for(int j=0;j<dim;j++)
                a[j]=std::clamp(a[j]+scale*samples[(offset+tick)*dim+j],-.45,.45);
            ++tick;
            for(int j=0;j<dim;j++){
                double gap=std::max(0.,.42-std::abs(a[j]));
                double side=geometry==2?0.:std::max(0.,std::abs(a[1-j])-.25);
                bool contact=geometry==0?gap*gap+side*side<=.05*.05:std::max(gap,side)<=.05;
                if(contact){label=1+2*j+int(a[j]<0.);break;}
            }
            if(tick==cap && label<0)label=0;
        }
        out[i*2]=label;out[i*2+1]=label<0?-1:tick;
        offset+=available[i];
    }
}

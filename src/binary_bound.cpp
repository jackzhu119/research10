// S362. Directed interval certificate. Compile with C++17 and __int128.
// V(n,k) = max_q {4q(1-q)+q V(n-1,k-1)+(1-q)V(n-1,k)}.
// For interior decisions the value is 1+(A+B)/2+(A-B)^2/16.
// Use floors in units 2^-41. The Bellman operator is monotone and
// sup-nonexpansive, hence lower values err by less than n units.
// The closed form for the uniform law is bounded separately.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#include <string>
using U = uint64_t;
using W = __uint128_t;
using I = int64_t;
constexpr int F=41, B=32;
constexpr U S=U(1)<<F, P=U(1)<<B;
static inline U bell(U a,U b) {
    U hi=std::max(a,b),lo=std::min(a,b),d=hi-lo;
    if(d>=4*S) return hi;
    W c=W(d)*d + ((a+b)&1)*(8*S);
    return S+((a+b)>>1)+U(c>>(F+4));
}
int main(int argc,char** argv) {
    int N=argc>1 ? std::stoi(argv[1]) : 262144;
    if(N<2||N>524288) return 2;
    // n*S <= 2^60. d^2 < 2^86. 4*n*S*P <= 2^94. For n>=2
    // each coefficient times k(n-k) is bounded by 2*n*S*P+2^38.
    // No intermediate sum or shift approaches 2^128.
    std::vector<U> a(N/2+2,0),b(N/2+2,0);
    U hLo=S,hHi=S;
    I maxLower=0,maxUpper=0;int ni=0,ki=0;
    U visited=0;
    std::cout<<"horizon,scale,harmonic_lo,harmonic_hi,visited,lower,upper,n_lower,k_lower,last_lower,last_upper,k_last\n";
    for(int n=2;n<=N;++n) {
        hLo+=S/n;hHi+=(S+n-1)/n;
        auto denom=U(n)*(n-1);
        W coefLo=((W(n)*S-hHi)<<(B+2))/denom;
        W coefHi=(((W(n)*S-hLo)<<(B+2))+denom-1)/denom;
        I low=0,high=0;int arg=0;
        // The previous row has an odd length parameter when n is
        // even. In this case the central two values coincide.
        if(n%2==0)a[n/2]=a[n/2-1];
        for(int k=1;k<=n/2;++k) {
            U v=bell(a[k-1],a[k]);b[k]=v;
            U mult=U(k)*(n-k);
            U u0=U((mult*coefLo)>>B);
            U u1=U((mult*coefHi+P-1)>>B);
            I L=I(v)-I(u1),H=I(v+n)-I(u0);
            assert(H>=L&&H>=0);
            if(L>low){low=L;arg=k;}
            high=std::max(high,H);
        }
        visited+=n/2;
        if(low>maxLower){maxLower=low;ni=n;ki=arg;}
        maxUpper=std::max(maxUpper,high);
        a.swap(b);
        if(n==N||n<=16||(n&(n-1))==0)
          std::cout<<n<<","<<S<<","<<hLo<<","<<hHi<<","<<visited<<","<<maxLower<<","<<maxUpper
            <<","<<ni<<","<<ki<<","<<low<<","<<high<<","<<arg<<"\n";
    }
}

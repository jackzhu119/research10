// S274. One forward/backward pair per pass, even when all n posteriors change.
// Rows are visited in their incoming order. Column c has bit 1<<c.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using std::size_t;

extern "C" int sweep(int n, int count, const double* w, const double* e,
                     double* p, double* partition) {
    if (n<1 || n>20 || count<1) return 1;
    const unsigned all = (1u<<n)-1;
    std::vector<double> f(all+1),b(all+1);
    std::vector<std::vector<unsigned>> layer(n);
    for (unsigned s=0; s<all; ++s) layer[__builtin_popcount(s)].push_back(s);
    for (int i=0; i<count; ++i) {
        const size_t h=size_t(i)*n*n;
        b[all]=1.;
        // b[s] fills exactly the columns outside s using untouched weights.
        for (int j=n-1; j>=0; --j) {
            const auto r=w+h+size_t(j)*n;
            for (auto s:layer[j]) {
                double z=0.;
                for (auto u=all^s;u;u&=u-1) {
                    const auto a=u&(-u);
                    z+=r[__builtin_ctz(a)]*b[s|a];
                }
                b[s]=z;
            }
        }
        if (!(b[0]>0.) || !std::isfinite(b[0])) return 2;
        std::fill(f.begin(),f.end(),0.);
        f[0]=1.;
        for (int j=0;j<n;++j) {
            const size_t o=h+size_t(j)*n;
            const auto r=w+o;
            const auto y=e+o;
            auto q=p+o;
            std::fill(q,q+n,0.);
            // Query contraction uses the observed prefix and untouched suffix.
            for (auto s:layer[j]) {
                const double v=f[s];
                if (!v) continue;
                for (auto u=all^s;u;u&=u-1) {
                    const auto a=u&(-u);
                    const auto c=__builtin_ctz(a);
                    q[c]+=v*b[s|a];
                }
            }
            double norm=0.;
            for(int c=0;c<n;++c) {q[c]*=r[c]; norm+=q[c];}
            if (!(norm>0.) || !std::isfinite(norm)) return 3;
            for(int c=0;c<n;++c) q[c]/=norm;
            // Only from here on does e[j] enter. No output on step j can change.
            double posterior[20];
            for(int c=0;c<n;++c) posterior[c]=r[c]*y[c];
            for(auto s:layer[j]) {
                const double v=f[s];
                if (!v) continue;
                for(auto u=all^s;u;u&=u-1) {
                    const auto a=u&(-u);
                    f[s|a]+=v*posterior[__builtin_ctz(a)];
                }
            }
        }
        if (!(f[all]>0.) || !std::isfinite(f[all])) return 4;
        partition[2*i]=b[0];
        partition[2*i+1]=f[all];
    }
    return 0;
}

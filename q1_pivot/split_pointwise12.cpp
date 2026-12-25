// Reference split construction for paired block benchmark, same exact score grid.
// Derived from the pointwise portion of the original aloi_hull_fast.cpp; no hull/price work.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using I=int64_t;using W=__int128_t;
constexpr I Q=1LL<<30;
static inline I divup(W a,I b){if(!b)return 0;W c=a/b;if(a%b>0)++c;return I(c);}
static inline I divdn(W a,I b){if(!b)return 0;W c=a/b;if(a%b<0)--c;return I(c);}
extern "C" int split_pointwise(const float* D,int rows,int n,int q,I* U,I* L){
 std::vector<float> v(n);std::vector<I> lo(n),hi(n);
 for(int h=0;h<rows;++h){std::copy(D+h*(I)n,D+(h+1)*(I)n,v.begin());std::sort(v.begin(),v.end());I a=0,b=0;
 for(int j=0;j<n;++j){double x=std::ldexp(double(v[j]),24);if(!std::isfinite(x)||x<0||x>=double(1LL<<50))return 1;a+=I(std::floor(x));b+=I(std::ceil(x));lo[j]=a;hi[j]=b;}
 if(W(n)*std::max(a,b)>=(W(1)<<60))return 2;
 I u=q==1?0:-Q,l=u;
 for(int s=std::max(2,q);s<=n-q;++s){I t=s-1,r=n-s,A=lo[t]*r,B=(b-hi[t])*t;u=std::max(u,divup(W(B-A)*Q,std::max(A,B)));A=hi[t]*r;B=(a-lo[t])*t;l=std::max(l,divdn(W(B-A)*Q,std::max(A,B)));}
 U[h]=u;L[h]=l;
 }
 return 0;
}

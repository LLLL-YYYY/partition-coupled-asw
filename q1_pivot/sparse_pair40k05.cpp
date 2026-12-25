#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using i64=int64_t; using i128=__int128_t;
constexpr i64 Q=1LL<<30;
// Each endpoint is exact at dyadic grid once rounded; upper score uses integer ceiling.
static i64 ce(i128 a,i64 b){if(!b)return 0; i128 c=a/b;if(a%b>0)++c;return (i64)c;}
static i64 sc(i64 a,i64 b){return ce((i128)(b-a)*Q,std::max(a,b));}
static int row(const float* D,int n,int i,int j,int q,std::vector<i64>& in,std::vector<i64>& out,i64& base){
 if(i==j||D[i]!=0) return -1;
 std::vector<i64> lo,hi;lo.reserve(n-2);hi.reserve(n-2);i64 l=0,h=0;
 for(int t=0;t<n;t++){
  double x=std::ldexp((double)D[t],24);if(!std::isfinite(x)||x<0||x>=double(1LL<<48))return -2;
  i64 a=(i64)std::floor(x),b=(i64)std::ceil(x);
  if(t==i)continue;
  if(t==j){l=a;h=b;}else{lo.push_back(a);hi.push_back(b);}
 }
 std::sort(lo.begin(),lo.end());std::sort(hi.begin(),hi.end(),std::greater<i64>());
 std::vector<i64> p(n-1),r(n-1);
 for(int t=0;t<n-2;t++){p[t+1]=p[t]+lo[t];r[t+1]=r[t]+hi[t];}
 if((i128)n*std::max(p[n-2]+l,r[n-2]+h)>=(i128(1)<<60))return -3;
 base=-Q; i64 bad=-(1LL<<60);in.assign(n,bad);out.assign(n,bad);
 for(int s=q;s<=n-q;s++){
   int t=s-1,v=n-s;
   i64 a0=std::min(p[t],p[t-1]+l),b0=std::max(r[v],r[v-1]+h);
   // q >=2, so both t and v lie in [1,n-2]; all indices are legal.
   base=std::max(base,sc(a0*v,b0*t));
   in[s]=sc((p[t-1]+l)*v,r[v]*t);out[s]=sc(p[t]*v,(r[v-1]+h)*t);
 }
 return 0;
}
extern "C" int pair_bound(const float* D,const float* E,int n,int i,int j,int q,i64* res){
 if(q<2||n<2*q)return -4; // fixed scope q >=2; no singleton branch
 std::vector<i64> a,b,c,d; i64 u,v;
 if(row(D,n,i,j,q,a,b,u)||row(E,n,j,i,q,c,d,v))return -5;
 i64 same=-(1LL<<60),diff=-(1LL<<60);
 for(int s=q;s<=n-q;s++){same=std::max(same,a[s]+c[s]);if(s>q)d[s]=std::max(d[s],d[s-1]);}
 for(int s=q;s<=n-q;s++)diff=std::max(diff,b[s]+d[n-s]);
 res[0]=u;res[1]=v;res[2]=same;res[3]=diff;res[4]=std::max(i64(0),u+v-std::max(same,diff));return 0;
}

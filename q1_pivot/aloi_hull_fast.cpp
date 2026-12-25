// Standard full row sort, followed by exact signed 128-bit quotient and line hull.
// Distances supplied as float32 (author ALOI matrix); binary scaling is exact.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using i64=int64_t; using i128=__int128_t;
constexpr i64 Q=1LL<<30;
static i64 divup(i128 a,i64 b){if(!b)return 0; i128 c=a/b; if(a%b>0)++c; return (i64)c;}
static i64 divdn(i128 a,i64 b){if(!b)return 0; i128 c=a/b; if(a%b<0)--c; return (i64)c;}
extern "C" int process(const float* D,int rows,int n,int legal,
  int32_t* hs,int32_t* hu,int32_t* lens,i64* totals){
 std::vector<float> v(n);std::vector<i64> lo(n),hi(n);
 for(int h=0;h<rows;h++){
  std::copy(D+h*(i64)n,D+(h+1)*(i64)n,v.begin());std::sort(v.begin(),v.end());
  i64 a=0,b=0;
  for(int j=0;j<n;j++){
   double x=std::ldexp((double)v[j],24);
   if(!std::isfinite(x)||x<0||x>=double(1LL<<50))return -1;
   a+=(i64)std::floor(x);b+=(i64)std::ceil(x);lo[j]=a;hi[j]=b;
  }
  if((i128)n*std::max(a,b)>=(i128(1)<<60))return -2;
  i64 u1=0,l1=0,u2=-Q,l2=-Q,llegal=-Q;int z=0; auto S=hs+h*(i64)(legal-1);auto U=hu+h*(i64)(legal-1);
  for(int s=2;s<n;s++){
    i64 t=s-1,r=n-s,A=lo[t]*r,B=(b-hi[t])*t;
    i64 up=divup((i128)(B-A)*Q,std::max(A,B));
    A=hi[t]*r;B=(a-lo[t])*t;
    i64 dn=divdn((i128)(B-A)*Q,std::max(A,B));
    u1=std::max(u1,up);l1=std::max(l1,dn);
    if(s<=n-2){u2=std::max(u2,up);l2=std::max(l2,dn);}
    if(s>legal)continue;
    llegal=std::max(llegal,dn);
    while(z>=2){
      i128 x=(i128)(U[z-1]-up)*S[z-1]*s;
      i128 y=(i128)(U[z-2]-(i64)U[z-1])*S[z-2]*S[z-1];
      if(x*(S[z-1]-S[z-2])<=y*(s-S[z-1]))z--;else break;
    }
    S[z]=s;U[z]=up;z++;
  }
  lens[h]=z;totals[5*h]=u1;totals[5*h+1]=l1;totals[5*h+2]=u2;totals[5*h+3]=l2;totals[5*h+4]=llegal;
 }
 return 0;
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using i64=int64_t;using i128=__int128_t;
constexpr i64 Q=1LL<<30;
static i64 up(i128 a,i64 b){if(!b)return 0;i128 z=a/b;if(a%b>0)++z;return (i64)z;}
struct Bin{int c; i64 slo,shi,lmin,hmax;double mn,mx;};
template<class T> int make(const T* D,int rows,int n,int off,int q,int legal,int bins,int32_t* A,int32_t* B,int32_t* U,int32_t* lens){
 std::vector<Bin> h(bins);
 for(int i=0;i<rows;i++){
  const T* d=D+(i64)i*n;double mx=0;
  for(int j=0;j<n;j++){if(j==off+i)continue; if(!std::isfinite(d[j])||d[j]<0)return -1;mx=std::max(mx,(double)d[j]);}
  for(auto &v:h)v={0,0,0,INT64_MAX,0,INFINITY,0};
  i64 th=0;
  for(int j=0;j<n;j++){
   if(j==off+i)continue;double x=d[j];int b=mx?std::min(bins-1,int((x/mx)*bins)):0;
   auto &v=h[b];double z=std::ldexp(x,24);if(z>=double(1LL<<50))return -2;
   i64 l=(i64)std::floor(z),u=(i64)std::ceil(z);
   v.c++;v.slo+=l;v.shi+=u;v.lmin=std::min(v.lmin,l);v.hmax=std::max(v.hmax,u);v.mn=std::min(v.mn,x);v.mx=std::max(v.mx,x);th+=u;
  }
  if((i128)n*th>=(i128(1)<<60))return -3;
  int z=0,p=0;double prev=0; i64 sl=0,sh=th;
  auto a=A+i*(bins+1);auto b=B+i*(bins+1);auto u=U+i*(bins+1);
  if(q==1){a[z]=b[z]=1;u[z++]=0;}
  for(auto &v:h){if(!v.c)continue;if(v.mn<prev)return -4;prev=v.mx;sh-=v.shi;
    int t0=std::max(std::max(1,q-1),p+1),t1=std::min(legal-1,p+v.c);
    if(t0<=t1){
      i64 w=sl+(t0-p)*v.lmin,e=sh+(p+v.c-t1)*v.hmax;
      i64 aa=w*(n-1-t1),bb=e*t0;
      a[z]=t0+1;b[z]=t1+1;u[z++]=up((i128)(bb-aa)*Q,std::max(aa,bb));
    }
    p+=v.c;sl+=v.slo;
  }
  if(p!=n-1||z==0||a[0]!=q||b[z-1]!=legal)return -5;
  for(int j=1;j<z;j++)if(a[j]!=b[j-1]+1)return -6;
  lens[i]=z;
 }
 return 0;
}
extern "C" int bands64(const double* D,int rows,int n,int off,int q,int legal,int bins,int32_t* A,int32_t* B,int32_t* U,int32_t* lens){return make(D,rows,n,off,q,legal,bins,A,B,U,lens);}
extern "C" int bands32(const float* D,int rows,int n,int off,int q,int legal,int bins,int32_t* A,int32_t* B,int32_t* U,int32_t* lens){return make(D,rows,n,off,q,legal,bins,A,B,U,lens);}

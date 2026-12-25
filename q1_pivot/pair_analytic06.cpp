#include <algorithm>
#include <cstdint>
#include <cmath>
using I=int64_t; using L=__int128_t; using U=__uint128_t;
constexpr I Q=1LL<<30;
static I ceilratio(L a,L b){if(!b)return 0;L x=a/b;if(a%b>0)x++;return (I)x;}
static I score(L a,L b){return ceilratio((b-a)*Q,std::max(a,b));}
static I row(const I *p,const I *k,const I *f,int z,I l,I r,I n,I dd,I ui){
 L a=(L)p[z]*r;L ab=(L)(p[z]+std::max(I(0),dd-k[z]))*l; a=std::max(a,ab);
 L na=a*(n-1-r), nb=(L)f[z]*l*r;
 return std::min(ui,score(na,nb));
}
static U isq(U x){U l=0,r=(U)Q+1;while(r-l>1){U m=(l+r)/2;if(m*m<=x)l=m;else r=m;}return l;}
// Lower grid enclosure of min_{y>=k} m/(delta+y)+y/(delta+m).
static I boundary(I m,I k,I d){
 U z=(U)d+k,w=(U)d+m;
 if(!z||!w)return 0;
 if(z*z>=(U)m*w)return (I)((U)Q*m/z+(U)Q*k/w);
 U root=isq((U)Q*Q*m/w);
 U sub=((U)Q*d+w-1)/w;
 return std::max(I(0),2*(I)root-(I)sub);
}
extern "C" int coupled(int n,int b,int ne,const I* ls,const I* rs,const I* P,const I* K,const I* F,const I* u,const I* a,const I* edges,const I* dlow,const I* dhi,I slack,I* out){
 for(int e=0;e<ne;e++){
  int i=edges[2*e],j=edges[2*e+1];I dd=dlow[e],delta=dhi[e]+slack;
  I mi=a[i],mj=a[j];if(mi<0||mj<0||mi>=(1LL<<33)||mj>=(1LL<<33)||delta<0||delta>=(1LL<<40))return -1;
  I same=-2*Q;
  for(int z=0;z<b;z++){I x=row(P+i*b,K+i*b,F+i*b,z,ls[z],rs[z],n,dd,u[i]);I y=row(P+j*b,K+j*b,F+j*b,z,ls[z],rs[z],n,dd,u[j]);same=std::max(same,x+y);}
  U den=(U)(delta+mi)*(U)(delta+mj);U num=(U)Q*Q*(U)mi*(U)mj;
  I different=den?std::max(Q,2*Q-(I)(2*isq(num/den))):2*Q;
  I def=std::min(boundary(mi,mj,delta),boundary(mj,mi,delta));
  different=std::min(different,std::max(Q,2*Q-def));
  different=std::min(different,u[i]+u[j]);
  I loss=std::max(I(0),u[i]+u[j]-std::max(same,different));
  out[3*e]=same;out[3*e+1]=different;out[3*e+2]=loss;
 }
 return 0;
}

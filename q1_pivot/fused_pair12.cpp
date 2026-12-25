// Exact-rational maximum before outward grid rounding; one sorted endpoint profile per row.
// The branch certificate and candidate graph are unchanged from Phase06/08.
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <vector>
using I = int64_t;
using W = __int128_t;
static constexpr I Q = I(1)<<30;
static constexpr double S = 16777216.0;
struct Ratio { I a,b; bool fixed; }; // a/b, b>0; fixed denotes exactly-zero convention
static inline bool better(Ratio x, Ratio y, bool upper) {
    W p=W(x.a)*y.b, q=W(y.a)*x.b;
    if(p!=q) return p>q;
    // Only zero is ever fixed. For equal zeros, rounded upper favors nonfixed,
    // rounded lower favors fixed (zero-total division / singleton convention).
    if(x.fixed!=y.fixed) return upper?!x.fixed:x.fixed;
    return false;
}
static inline I roundscore(Ratio r,bool upper,bool exact){
    if(r.fixed)return 0;
    if(exact){W a=W(r.a)*Q,b=r.b,c=a/b,rem=a%b; if(upper&&rem>0)++c; if(!upper&&rem<0)--c; return I(c);}
    long double v=(long double)r.a/(long double)r.b;
    v=std::nextafter(v,upper?std::numeric_limits<long double>::infinity():-std::numeric_limits<long double>::infinity());
    return I(upper?ceill(std::ldexp(v,30)):floorl(std::ldexp(v,30)));
}
static inline Ratio make_ratio(I a,I b){
    I den=std::max(a,b);
    return den?Ratio{b-a,den,false}:Ratio{0,1,true};
}
extern "C" int profile_fused(int rows,int n,int start,int q,int B,int exact,const double* D,const I* ls,const I* rs,
                      I* encoded,I* P,I* V,I* F,I* amin,I* u,I* lower) {
    if(LDBL_MANT_DIG<64 || rows<1 || n<4 || start<0 || start+rows>n || q<1 || 2*q>n || B<1) return 1;
    std::vector<I> row(n-1),pl(n),ph(n);
    for(int i=0;i<rows;++i){
        int k=0;
        for(int j=0;j<n;++j){
            double d=D[(I)i*n+j];
            if(!std::isfinite(d)||d<0||d*S>double(((I(1)<<60)-1)/(I(n)*n)))return 2;
            double scaled=d*S;I lo=(I)std::floor(scaled);I hi=(I)std::ceil(scaled);
            I g=(lo<<1)+(hi!=lo);
            if(encoded)encoded[(I)i*n+j]=g;
            if(j==start+i){if(d!=0)return 3;}else row[k++]=g;
        }
        std::sort(row.begin(),row.end());
        pl[0]=ph[0]=0;
        for(int j=1;j<n;++j){I g=row[j-1];pl[j]=pl[j-1]+(g>>1);ph[j]=ph[j-1]+(g>>1)+(g&1);}
        Ratio ru=q==1?Ratio{0,1,true}:Ratio{-1,1,false};
        Ratio rl=ru;
        for(int t=std::max(1,q-1);t<=n-q-1;++t){
            Ratio up=make_ratio(pl[t]*(n-1-t),(ph[n-1]-ph[t])*t);
            Ratio dn=make_ratio(ph[t]*(n-1-t),(pl[n-1]-pl[t])*t);
            if(better(up,ru,true))ru=up;
            if(better(dn,rl,false))rl=dn;
        }
        u[i]=roundscore(ru,true,exact);lower[i]=roundscore(rl,false,exact);
        for(int z=0;z<B;++z){
            int l=int(ls[z]),r=int(rs[z]);if(l<1||r<l||r>n-q-1)return 4;
            P[(I)i*B+z]=pl[l];
            V[(I)i*B+z]=row[l-1]>>1;
            F[(I)i*B+z]=ph[n-1]-ph[r];
        }
        amin[i]=pl[ls[0]]/ls[0];
    }
    return 0;
}
extern "C" int edge_delta_fused(int n,int E,const I* G,const I* edges,I* dl,I* dh){
    for(int e=0;e<E;++e){
        I i=edges[2*e],j=edges[2*e+1];if(i<0||j<=i||j>=n)return 1;
        const I* a=G+i*n;const I* b=G+j*n;I high=0;
        dl[e]=a[j]>>1;
        for(int k=0;k<n;++k){
            I x=a[k],y=b[k],lx=x>>1,ly=y>>1;
            I v=std::max(lx+(x&1)-ly,ly+(y&1)-lx);
            high=std::max(high,v);
        }
        dh[e]=high;
    }
    return 0;
}
extern "C" int greedy_fused(int n,int E,const I* edges,const I* out,I* w){
    std::vector<int> order;
    order.reserve(E);
    for(int e=0;e<E;++e){w[e]=0;if(out[3*e+2]>0)order.push_back(e);}
    std::sort(order.begin(),order.end(),[&](int a,int b){
      if(out[3*a+2]!=out[3*b+2])return out[3*a+2]>out[3*b+2];
      if(edges[2*a]!=edges[2*b])return edges[2*a]<edges[2*b];
      return edges[2*a+1]<edges[2*b+1];
    });
    std::vector<uint8_t> used(n,0);
    for(int e:order){
        I i=edges[2*e],j=edges[2*e+1];if(i<0||j<=i||j>=n)return 1;
        if(!used[i]&&!used[j]){used[i]=used[j]=1;w[e]=2;}
    }
    return 0;
}

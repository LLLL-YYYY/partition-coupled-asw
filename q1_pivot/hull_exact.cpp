// Exact integer intercept, rational monotone slope upper envelope.
#include <cstdint>
extern "C" int32_t hulls(const int32_t* u,int rows,int cols,int start,int32_t* hs,int32_t* hu,int32_t* lens){
  int maxlen=0;
  for(int i=0;i<rows;i++){
    int z=0; auto S=hs+i*cols; auto U=hu+i*cols;
    for(int j=0;j<cols;j++){
      int32_t s=start+j,a=u[i*cols+j];
      while(z>=2){
        // intersection(last,new) <= intersection(prev,last), exact signed __int128.
        __int128 x=(__int128)(U[z-1]-(int64_t)a)*S[z-1]*s;
        __int128 y=(__int128)(U[z-2]-(int64_t)U[z-1])*S[z-2]*S[z-1];
        if(x*(S[z-1]-S[z-2])<=y*(s-S[z-1]))z--;
        else break;
      }
      S[z]=s;U[z]=a;z++;
    }
    lens[i]=z;if(z>maxlen)maxlen=z;
  }
  return maxlen;
}

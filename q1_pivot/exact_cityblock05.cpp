#include <algorithm>
#include <cmath>
#include <cstdint>
// Input is finite float32-derived binary64 on a common verified dyadic grid.
// The Python wrapper proves all possible intermediate sums are integers
// of magnitude <= 2^53 on that grid; reduction associations are then exact.
extern "C" void distance(const double* X,int n,int d,int offset,int rows,float* D){
 for(int i=0;i<rows;i++){
   const double* a=X+(int64_t)(offset+i)*d;
   for(int j=0;j<n;j++){
     const double* b=X+(int64_t)j*d;
     double v=0;
     #pragma omp simd reduction(+:v)
     for(int h=0;h<d;h++) v+=std::abs(a[h]-b[h]);
     D[(int64_t)i*n+j]=(float)v;
   }
 }
}

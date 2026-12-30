#pragma once
#include "e8_fused.h"
namespace e8 {

struct ShortNets {
  OpNetBoxSum op;
  E8_HD void operator()(i64 e) const {
    auto ptr = op.sum.N.net_ptr;
    if (ptr[e+1]-ptr[e] < LONG_PINS) op(e);
  }
};
// Compute independent pin contributions in parallel. Each of the eight
// accumulators sees its original pin order, including across tile boundaries.
struct LongNets {
  OpNetBoxSum op;
  const int* ids;
  E8_HD void pin(int k, NetBox b, float tile[8][32], int l) const {
    const OpNetSum& f = op.sum;
    const int i = f.N.pin_inst[k];
    float x = i < 0 ? f.N.pin_dx[k] : f.x[i] + f.N.pin_dx[k];
    float y = i < 0 ? f.N.pin_dy[k] : f.y[i] + f.N.pin_dy[k];
    float a = exp_det((b.lx-x)*f.gx), c = exp_det((x-b.ux)*f.gx);
    float d = exp_det((b.ly-y)*f.gy), h = exp_det((y-b.uy)*f.gy);
    tile[0][l]=a; tile[1][l]=(x-b.lx)*a; tile[2][l]=c; tile[3][l]=(x-b.ux)*c;
    tile[4][l]=d; tile[5][l]=(y-b.ly)*d; tile[6][l]=h; tile[7][l]=(y-b.uy)*h;
  }
  E8_HD void store(int e,const float* v) const {
    op.sum.sum[e]=NetSum{v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]};
  }
#ifdef E8_SHIM
  E8_HD void operator()(i64 idx) const {
    int e=ids[idx]; op.box(e);
    float tile[8][32], v[8]={};
    auto ptr=op.sum.N.net_ptr;
    for(int k=ptr[e];k<ptr[e+1];){
      int n=std::min(32,ptr[e+1]-k);
      for(int l=0;l<n;l++) pin(k+l,op.sum.box[e],tile,l);
      for(int j=0;j<8;j++) for(int l=0;l<n;l++) v[j]+=tile[j][l];
      k+=n;
    }
    store(e,v);
  }
#endif
};
#ifndef E8_SHIM
// One warp per block. All lanes reach every barrier, even on partial tiles.
template<class F> __global__ void k_long(F f) {
  __shared__ float tile[8][32], result[8];
  int l=threadIdx.x, e=f.ids[blockIdx.x];
  if(l==0) f.op.box(e);
  __syncwarp();
  NetBox b=f.op.sum.box[e];
  auto ptr=f.op.sum.N.net_ptr;
  float acc=0;
  for(int k=ptr[e];k<ptr[e+1];){
    int n=min(32,ptr[e+1]-k);
    if(l<n) f.pin(k+l,b,tile,l);
    __syncwarp();
    if(l<8) for(int i=0;i<n;i++) acc+=tile[l][i];
    __syncwarp();
    k+=n;
  }
  if(l<8) result[l]=acc;
  __syncwarp();
  if(l==0) f.store(e,result);
}
#endif
}

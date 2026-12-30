__device__ void reduceWarp(double v,double* out){
 for(int w=16;w;w>>=1)v+=__shfl_down_sync(0xffffffff,v,w);
 if((threadIdx.x&31)==0)atomicAdd(out,v);
}
__global__ void product(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double sum=0;
 if(g.red[6])return;
 if(i<g.n){for(int64_t j=g.ptr[i];j<g.ptr[i+1];j++)sum+=g.val[j]*g.p[g.idx[j]];
 g.ap[i]=sum;sum*=g.p[i];}
 reduceWarp(sum,g.red+1);
}
__global__ void stepA(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double *s=g.red;
 if(s[6])return;
 double r=0,z=0;
 if(i<g.n){double a=s[0]/s[1];g.x[i]+=a*g.p[i];r=g.r[i]-a*g.ap[i];z=r*g.dinv[i];g.r[i]=r;g.z[i]=z;}
 reduceWarp(r*z,s+2);reduceWarp(r*r,s+3);
}

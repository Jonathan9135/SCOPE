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
__global__ void stepB(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double *s=g.red;
 if(i>=g.n||s[6])return;
 g.p[i]=g.z[i]+(s[2]/s[0])*g.p[i];
}
__global__ void finishStep(double*s){
 if(s[6])return;
 s[0]=s[2];s[1]=0;s[2]=0;s[5]+=1;
 if(s[3]<=s[4])s[6]=1; s[3]=0;
}
static cudaGraphExec_t plan=nullptr;
static void graph_solve(Gpu& g,int maxit,double rz,double nb,double tol,int& it){
 double h[7]={rz,0,0,0,tol*tol*nb*nb,0,0};
 h[6]=(gdot(g,g.r,g.r)<=h[4]);
 CK(cudaMemcpy(g.red,h,sizeof h,cudaMemcpyHostToDevice));
 const int gs=(g.n+255)/256;
 if(!plan){
  cudaStream_t q;cudaGraph_t graph;CK(cudaStreamCreateWithFlags(&q,cudaStreamNonBlocking));
  CK(cudaStreamBeginCapture(q,cudaStreamCaptureModeGlobal));
  for(int j=0;j<8;j++){
   product<<<gs,256,0,q>>>(g);stepA<<<gs,256,0,q>>>(g);stepB<<<gs,256,0,q>>>(g);finishStep<<<1,1,0,q>>>(g.red);
  }
  CK(cudaStreamEndCapture(q,&graph));CK(cudaGraphInstantiate(&plan,graph,0));
  CK(cudaGraphDestroy(graph));CK(cudaStreamDestroy(q));
 }
 if(maxit%8!=0)std::exit(9);
 while(!h[6]&&h[5]<maxit){CK(cudaGraphLaunch(plan,0));CK(cudaMemcpy(h,g.red,sizeof h,cudaMemcpyDeviceToHost));}
 it=int(h[5]);
}

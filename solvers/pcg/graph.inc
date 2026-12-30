__global__ void stepA(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x; double *s=g.red;
 if(i>=g.n||s[6])return;
 double alpha=s[0]/s[1]; g.x[i]+=alpha*g.p[i];g.r[i]-=alpha*g.ap[i];g.z[i]=g.r[i]*g.dinv[i];
}
__global__ void stepB(Gpu g){
 int i=blockIdx.x*blockDim.x+threadIdx.x;double *s=g.red;
 if(i>=g.n||s[6])return;
 g.p[i]=g.z[i]+(s[2]/s[0])*g.p[i];
}
__global__ void finishStep(double*s){
 if(s[6])return;
 s[0]=s[2];s[5]+=1;
 if(s[3]<=s[4])s[6]=1;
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
   CK(cudaMemsetAsync(g.red+1,0,3*sizeof(double),q));
   k_spmv<<<gs,256,0,q>>>(g.n,g.ptr,g.idx,g.val,g.p,g.ap);
   k_dot<<<gs,256,0,q>>>(g.n,g.p,g.ap,g.red+1);
   stepA<<<gs,256,0,q>>>(g);
   k_dot<<<gs,256,0,q>>>(g.n,g.r,g.z,g.red+2);
   k_dot<<<gs,256,0,q>>>(g.n,g.r,g.r,g.red+3);
   stepB<<<gs,256,0,q>>>(g);finishStep<<<1,1,0,q>>>(g.red);
  }
  CK(cudaStreamEndCapture(q,&graph));CK(cudaGraphInstantiate(&plan,graph,0));
  CK(cudaGraphDestroy(graph));CK(cudaStreamDestroy(q));
 }
 if(maxit%8!=0)std::exit(9);
 while(!h[6]&&h[5]<maxit){CK(cudaGraphLaunch(plan,0));CK(cudaMemcpy(h,g.red,sizeof h,cudaMemcpyDeviceToHost));}
 it=int(h[5]);
}

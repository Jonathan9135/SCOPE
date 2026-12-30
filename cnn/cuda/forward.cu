#include "network.cuh"
namespace course {
__global__ void feature_kernel(const float* x,const float* w,float* f,int* winner,Shape s,int n,float mean,float inv) {
    size_t at=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at>=size_t(n)*s.features)return;
    int image=int(at/s.features),j=int(at%s.features);
    f[at]=feature_value(x+size_t(image)*s.image_size(),w,s,j,mean,inv,winner+at);
}
__global__ void dense_kernel(const float* f,const float* w,float* logits,Shape s,int n) {
    size_t at=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at<size_t(n)*s.k)logits[at]=logit_value(f+(at/s.k)*s.features,w,s,int(at%s.k));
}
// Adapted from the existing tile128: four stride-2 windows reuse one 7x7 tile.
// This fast path consumes float32 directly. It never quantizes to uint8.
__global__ void tile128_kernel(const float* x,const float* w,float* feature,int* winner,float* logits,float mean,float inv) {
    __shared__ float pixels[784],f[108];
    int n=int(blockIdx.x),tid=int(threadIdx.x);
    for(int i=tid;i<784;i+=128)pixels[i]=normalized(x[size_t(n)*784+i],mean,inv);
    __syncthreads();
    if(tid<108) {
        int oc=tid/36,py=(tid%36)/6,px=tid%6;
        float tile[49];
        for(int y=0;y<7;++y)for(int xx=0;xx<7;++xx)tile[y*7+xx]=pixels[(py*4+y)*28+px*4+xx];
        float a=w[75+oc],b=a,c=a,d=a;
        for(int ky=0;ky<5;++ky)for(int kx=0;kx<5;++kx) {
            float weight=w[oc*25+ky*5+kx];
            a+=tile[ky*7+kx]*weight;b+=tile[ky*7+kx+2]*weight;
            c+=tile[(ky+2)*7+kx]*weight;d+=tile[(ky+2)*7+kx+2]*weight;
        }
        float best=0;int selected=0;float values[4]={a,b,c,d};
        for(int i=0;i<4;++i){
            if(!finite_float(values[i])){best=NAN;break;}
            if(values[i]>best){best=values[i];selected=(py*4+(i/2)*2)*28+px*4+(i%2)*2;}
        }
        f[tid]=best;feature[size_t(n)*108+tid]=best;winner[size_t(n)*108+tid]=selected;
    }
    __syncthreads();
    // Preserve serial FP32 accumulation order across both paths to avoid argmax drift.
    if(tid<10){float sum=w[1158+tid];for(int i=0;i<108;++i)sum+=f[i]*w[78+tid*108+i];logits[size_t(n)*10+tid]=sum;}
}
// The guide path ships uint8; the device performs the same x/255 the CPU used to do.
__global__ void u8_to_float_kernel(const unsigned char* in,float* out,size_t count) {
    size_t at=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at<count)out[at]=float(in[at])/255.0f;
}
// Pick the winning class on the device: same first-max rule as std::max_element over the row.
__global__ void argmax_kernel(const float* logits,int count,int k,int* choice) {
    int row=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    if(row>=count)return;
    const float* r=logits+size_t(row)*size_t(k);
    int best=0;bool ok=true;
    for(int i=0;i<k;++i) {
        if(!finite_float(r[i])){ok=false;break;}
        if(r[i]>r[best])best=i;
    }
    choice[row]=ok?best:-1;
}
void GpuNetwork::argmax(BatchGpu& b,int n,cudaStream_t stream) {
    if(n<1||n>b.capacity)throw std::runtime_error("Invalid argmax batch");
    argmax_kernel<<<grid_for(size_t(n)),256,0,stream>>>(b.logits.data(),n,shape.k,b.choice.data());
    COURSE_CUDA(cudaGetLastError());
}
void GpuNetwork::forward_bytes(BatchGpu& b,const unsigned char* raw,int n,float mean,float inv,cudaStream_t stream,bool fast) {
    if(n<1||n>b.capacity||!shape.same_model(b.shape))throw std::runtime_error("Invalid forward batch");
    size_t count=size_t(n)*shape.image_size();
    u8_to_float_kernel<<<grid_for(count),256,0,stream>>>(raw,b.images.data(),count);
    COURSE_CUDA(cudaGetLastError());
    forward(b,n,mean,inv,stream,fast);
}
void GpuNetwork::forward(BatchGpu& b,int n,float mean,float inv,cudaStream_t stream,bool fast) {
    if(n<1||n>b.capacity||!shape.same_model(b.shape))throw std::runtime_error("Invalid forward batch");
    if(fast&&shape.c==1&&shape.h==28&&shape.w==28&&shape.k==10)
        tile128_kernel<<<n,128,0,stream>>>(b.images.data(),weights.data(),b.features.data(),b.winners.data(),b.logits.data(),mean,inv);
    else {
        feature_kernel<<<grid_for(size_t(n)*shape.features),256,0,stream>>>(b.images.data(),weights.data(),b.features.data(),b.winners.data(),shape,n,mean,inv);
        COURSE_CUDA(cudaGetLastError());
        dense_kernel<<<grid_for(size_t(n)*shape.k),256,0,stream>>>(b.features.data(),weights.data(),b.logits.data(),shape,n);
    }
    COURSE_CUDA(cudaGetLastError());
}
} // namespace course

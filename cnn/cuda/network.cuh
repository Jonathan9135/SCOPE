#pragma once
#include <cuda_runtime.h>
#include "model_io.hpp"
#include "network_math.hpp"
#include <cstdlib>
#include <iostream>
namespace course {
inline void cuda_check(cudaError_t status,const char* operation) {
    if(status!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}
#define COURSE_CUDA(expr) ::course::cuda_check((expr),#expr)
class CudaStream {
    cudaStream_t value_=nullptr;
public:
    CudaStream(){COURSE_CUDA(cudaStreamCreateWithFlags(&value_,cudaStreamNonBlocking));}
    ~CudaStream(){if(value_)cudaStreamDestroy(value_);}
    CudaStream(const CudaStream&)=delete;
    CudaStream& operator=(const CudaStream&)=delete;
    operator cudaStream_t() const{return value_;}
    void sync()const{COURSE_CUDA(cudaStreamSynchronize(value_));}
};
template<class T> class DeviceBuffer {
    T* value_=nullptr;size_t size_;
public:
    explicit DeviceBuffer(size_t n):size_(n){COURSE_CUDA(cudaMalloc(reinterpret_cast<void**>(&value_),checked_mul(n,sizeof(T))));}
    ~DeviceBuffer(){if(value_)cudaFree(value_);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    T* data(){return value_;}const T* data()const{return value_;}
    size_t size()const{return size_;}
    void upload(const T* source,size_t n,cudaStream_t stream){if(n>size_)throw std::runtime_error("Upload exceeds buffer");COURSE_CUDA(cudaMemcpyAsync(value_,source,n*sizeof(T),cudaMemcpyHostToDevice,stream));}
    void download(T* target,size_t n,cudaStream_t stream)const{if(n>size_)throw std::runtime_error("Download exceeds buffer");COURSE_CUDA(cudaMemcpyAsync(target,value_,n*sizeof(T),cudaMemcpyDeviceToHost,stream));}
};
template<class T> class PinnedBuffer {
    T* value_=nullptr;size_t size_;
public:
    explicit PinnedBuffer(size_t n):size_(n){COURSE_CUDA(cudaMallocHost(reinterpret_cast<void**>(&value_),checked_mul(n,sizeof(T))));}
    ~PinnedBuffer(){if(value_)cudaFreeHost(value_);}
    PinnedBuffer(const PinnedBuffer&)=delete;
    PinnedBuffer& operator=(const PinnedBuffer&)=delete;
    T* data(){return value_;}size_t size()const{return size_;}
};
struct BatchGpu {
    Shape shape;int capacity;
    DeviceBuffer<float> images,features,logits,dz,df;
    DeviceBuffer<int32_t> labels;
    DeviceBuffer<int> winners;
    DeviceBuffer<int32_t> choice;
    BatchGpu(const Shape& s,int cap):shape(s),capacity(cap),images(checked_mul(size_t(cap),s.image_size())),
        features(checked_mul(size_t(cap),s.features)),logits(checked_mul(size_t(cap),s.k)),
        dz(checked_mul(size_t(cap),s.k)),df(checked_mul(size_t(cap),s.features)),
        labels(cap),winners(checked_mul(size_t(cap),s.features)),choice(cap){}
};
class GpuNetwork {
public:
    Shape shape;
    DeviceBuffer<float> weights,gradient,velocity;
    explicit GpuNetwork(const Model& m):shape(m.shape),weights(m.weights.size()),gradient(m.weights.size()),velocity(m.weights.size()) {
        COURSE_CUDA(cudaMemcpy(weights.data(),m.weights.data(),m.weights.size()*4,cudaMemcpyHostToDevice));
        COURSE_CUDA(cudaMemset(velocity.data(),0,m.weights.size()*4));
        // Subsequent work uses nonblocking streams, which do not wait for default-stream memset.
        COURSE_CUDA(cudaDeviceSynchronize());
    }
    void forward(BatchGpu& batch,int count,float mean,float inv_std,cudaStream_t stream,bool fast=true);
    void forward_bytes(BatchGpu& batch,const unsigned char* raw,int count,float mean,float inv_std,cudaStream_t stream,bool fast=true);
    void argmax(BatchGpu& batch,int count,cudaStream_t stream);
    void backward(BatchGpu& batch,int count,float mean,float inv_std,cudaStream_t stream);
    void step(float lr,cudaStream_t stream);
    std::vector<float> download(cudaStream_t stream)const {
        std::vector<float> values(weights.size());weights.download(values.data(),values.size(),stream);COURSE_CUDA(cudaStreamSynchronize(stream));return values;
    }
};
inline unsigned grid_for(size_t count){return unsigned((count+255)/256);}
inline int env_integer(const char* key,int fallback,int maximum) {
    const char* value=std::getenv(key);if(!value)return fallback;
    int parsed=parse_positive(value,key);if(parsed>maximum)throw std::runtime_error(std::string("Environment value too large: ")+key);return parsed;
}
inline bool generic_requested(){const char* v=std::getenv("COURSE_FORCE_GENERIC");return v&&std::string(v)=="1";}
inline int memory_batch(const Shape& s,int requested,int slots=1) {
    size_t free_bytes=0,total=0;COURSE_CUDA(cudaMemGetInfo(&free_bytes,&total));
    // Reserve >= half free memory; include all BatchGpu float/int tensors and pinned staging.
    size_t per=(s.image_size()+size_t(s.features)*4+size_t(s.k)*2+2)*4;
    size_t allowed=free_bytes/2/size_t(slots)/per;
    if(allowed<1)throw std::runtime_error("Insufficient GPU memory for one image");
    return int(std::min({size_t(requested),size_t(s.n),allowed}));
}
int train_main(int argc,char** argv);
int infer_main(int argc,char** argv);
} // namespace course

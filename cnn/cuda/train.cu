#include "network.cuh"
#include <numeric>
#include <random>
#include <iomanip>
namespace course {
__global__ void softmax_gradient(const float* logits,const int32_t* labels,float* dz,int n,int k) {
    int sample=int(blockIdx.x*blockDim.x+threadIdx.x);if(sample>=n)return;
    size_t base=size_t(sample)*k;float maximum=logits[base];
    for(int i=1;i<k;++i)maximum=fmaxf(maximum,logits[base+i]);
    float sum=0;for(int i=0;i<k;++i)sum+=expf(logits[base+i]-maximum);
    for(int i=0;i<k;++i)dz[base+i]=expf(logits[base+i]-maximum)/sum-(i==labels[sample]?1.f:0.f);
}
__global__ void feature_backward(const float* dz,const float* w,const float* features,float* df,Shape s,int n) {
    size_t at=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(at<size_t(n)*s.features)df[at]=feature_gradient(dz+(at/s.features)*s.k,w,features[at],s,int(at%s.features));
}
__device__ float block_sum(float value) {
    __shared__ float sums[256];int tid=int(threadIdx.x);sums[tid]=value;__syncthreads();
    for(int stride=128;stride>0;stride/=2){if(tid<stride)sums[tid]+=sums[tid+stride];__syncthreads();}
    return sums[0];
}
__global__ void dense_weight_gradient(const float* feature,const float* dz,float* gradient,Shape s,int n) {
    size_t q=blockIdx.x;int k;float sum=0;
    if(q<size_t(s.k)*s.features) {
        k=int(q/s.features);int j=int(q%s.features);
        for(int sample=int(threadIdx.x);sample<n;sample+=256)sum+=dz[size_t(sample)*s.k+k]*feature[size_t(sample)*s.features+j];
    }else {
        k=int(q-size_t(s.k)*s.features);
        for(int sample=int(threadIdx.x);sample<n;sample+=256)sum+=dz[size_t(sample)*s.k+k];
    }
    float total=block_sum(sum);if(threadIdx.x==0)gradient[s.fc_base()+q]=total/n;
}
__global__ void conv_weight_gradient(const float* x,const float* df,const int* winner,float* gradient,Shape s,int n,float mean,float inv) {
    int q=int(blockIdx.x);int oc=size_t(q)<s.conv_count()?q/(s.c*25):q-int(s.conv_count());
    int area=s.ph*s.pw;float sum=0;
    for(size_t at=threadIdx.x;at<size_t(n)*area;at+=256) {
        size_t sample=at/area;int j=oc*area+int(at%area);size_t f=sample*s.features+j;
        sum+=conv_gradient_term(x+sample*s.image_size(),s,q,j,winner[f],df[f],mean,inv);
    }
    float total=block_sum(sum);if(threadIdx.x==0)gradient[q]=total/n;
}
__global__ void sgd_update(float* weights,float* velocity,const float* gradient,size_t count,float lr) {
    size_t q=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(q>=count)return;
    velocity[q]=.9f*velocity[q]+gradient[q];weights[q]-=lr*velocity[q];
}
void GpuNetwork::backward(BatchGpu& b,int n,float mean,float inv,cudaStream_t stream) {
    if(n<1||n>b.capacity)throw std::runtime_error("Invalid backward batch");
    softmax_gradient<<<grid_for(n),256,0,stream>>>(b.logits.data(),b.labels.data(),b.dz.data(),n,shape.k);COURSE_CUDA(cudaGetLastError());
    feature_backward<<<grid_for(size_t(n)*shape.features),256,0,stream>>>(b.dz.data(),weights.data(),b.features.data(),b.df.data(),shape,n);COURSE_CUDA(cudaGetLastError());
    dense_weight_gradient<<<unsigned(size_t(shape.k)*shape.features+shape.k),256,0,stream>>>(b.features.data(),b.dz.data(),gradient.data(),shape,n);COURSE_CUDA(cudaGetLastError());
    conv_weight_gradient<<<unsigned(shape.fc_base()),256,0,stream>>>(b.images.data(),b.df.data(),b.winners.data(),gradient.data(),shape,n,mean,inv);COURSE_CUDA(cudaGetLastError());
}
void GpuNetwork::step(float lr,cudaStream_t stream) {
    sgd_update<<<grid_for(shape.weight_count()),256,0,stream>>>(weights.data(),velocity.data(),gradient.data(),shape.weight_count(),lr);COURSE_CUDA(cudaGetLastError());
}
static void fill_batch(const std::vector<float>& images,const std::vector<int32_t>& labels,const std::vector<int>& order,
                       size_t begin,int count,const Shape& s,PinnedBuffer<float>& x,PinnedBuffer<int32_t>& y) {
    for(int i=0;i<count;++i){int index=order[begin+i];std::copy_n(images.data()+size_t(index)*s.image_size(),s.image_size(),x.data()+size_t(i)*s.image_size());y.data()[i]=labels[index];}
}
static int validation_correct(GpuNetwork& net,BatchGpu& b,CudaStream& stream,const Model& m,
        const std::vector<float>& images,const std::vector<int32_t>& labels,const std::vector<int>& order,
        PinnedBuffer<float>& x,PinnedBuffer<int32_t>& y) {
    int correct=0;std::vector<float> z(size_t(b.capacity)*m.shape.k);
    for(size_t begin=0;begin<order.size();begin+=b.capacity){
        int n=int(std::min(size_t(b.capacity),order.size()-begin));fill_batch(images,labels,order,begin,n,m.shape,x,y);
        b.images.upload(x.data(),size_t(n)*m.shape.image_size(),stream);net.forward(b,n,m.mean,m.inv_std,stream,!generic_requested());
        b.logits.download(z.data(),size_t(n)*m.shape.k,stream);stream.sync();
        for(int i=0;i<n;++i){auto row=z.data()+size_t(i)*m.shape.k;for(int k=0;k<m.shape.k;++k)if(!std::isfinite(row[k]))throw std::runtime_error("Training diverged: nonfinite logits");correct+=std::max_element(row,row+m.shape.k)-row==y.data()[i];}
    }
    return correct;
}
int train_main(int argc,char** argv) {
    if(argc!=9)throw std::runtime_error("Usage: train images.f32 labels.i32 N C H W K work_dir");
    Shape s=parse_shape(argv,3);
    auto images=read_floats(argv[1],checked_mul(size_t(s.n),s.image_size()));auto labels=read_labels(argv[2],s.n,s.k);
    int epochs=env_integer("COURSE_EPOCHS",20,10000),requested=env_integer("COURSE_BATCH",128,65536);
    std::mt19937 rng(42);std::vector<int> order(s.n);std::iota(order.begin(),order.end(),0);std::shuffle(order.begin(),order.end(),rng);
    int val_count=s.n>=20?std::min(5000,std::max(1,s.n/10)):0;
    std::vector<int> validation(order.end()-val_count,order.end());order.resize(s.n-val_count);
    double mean=0,m2=0;size_t seen=0;
    for(int index:order)for(size_t j=0;j<s.image_size();++j){double value=images[size_t(index)*s.image_size()+j];double delta=value-mean;mean+=delta/double(++seen);m2+=delta*(value-mean);}
    Model m(s);m.mean=float(mean);m.inv_std=float(1/std::max(1e-6,std::sqrt(std::max(0.,m2/double(seen)))));
    for(float value:images)if(!std::isfinite(normalized(value,m.mean,m.inv_std)))throw std::runtime_error("Image normalization overflows FP32");
    std::normal_distribution<float> normal(0,1);
    for(size_t q=0;q<s.conv_count();++q)m.weights[q]=normal(rng)*std::sqrt(2.f/(25*s.c));
    for(size_t q=s.fc_base();q<s.fc_bias();++q)m.weights[q]=normal(rng)*std::sqrt(1.f/s.features);
    GpuNetwork net(m);int capacity=memory_batch(s,requested);BatchGpu b(s,capacity);CudaStream stream;
    PinnedBuffer<float> x(size_t(capacity)*s.image_size());PinnedBuffer<int32_t> y(capacity);
    int best=-1,best_epoch=0;
    std::cerr<<"Training actual CUDA CNN; seed=42 epochs="<<epochs<<" batch="<<capacity<<" train="<<order.size()<<" validation="<<val_count<<" mean="<<m.mean<<" inv_std="<<m.inv_std<<'\n';
    for(int epoch=1;epoch<=epochs;++epoch) {
        std::shuffle(order.begin(),order.end(),rng);float lr=epoch>=16?.002f:(epoch>=11?.01f:.05f);
        for(size_t begin=0;begin<order.size();begin+=capacity){
            int n=int(std::min(size_t(capacity),order.size()-begin));fill_batch(images,labels,order,begin,n,s,x,y);
            b.images.upload(x.data(),size_t(n)*s.image_size(),stream);b.labels.upload(y.data(),n,stream);
            net.forward(b,n,m.mean,m.inv_std,stream,!generic_requested());net.backward(b,n,m.mean,m.inv_std,stream);net.step(lr,stream);
            stream.sync(); // Pinned staging must not be overwritten while H2D is pending.
        }
        int correct=val_count?validation_correct(net,b,stream,m,images,labels,validation,x,y):epoch;
        if(correct>best){best=correct;best_epoch=epoch;m.weights=net.download(stream);validate_model(m);}
        std::cerr<<"epoch="<<epoch<<" lr="<<lr;if(val_count)std::cerr<<" validation_accuracy="<<std::setprecision(8)<<double(correct)/val_count;std::cerr<<'\n';
    }
    save_model(argv[8],m);stream.sync();
    std::cerr<<"Saved model.bin; selected_epoch="<<best_epoch<<" parameters="<<m.weights.size()<<'\n';return 0;
}
} // namespace course

#pragma once
#include "network.cuh"
#include <cerrno>
#include <fcntl.h>
#include <memory>
#include <unistd.h>
namespace course {
inline uint32_t engine_be32(const unsigned char* p) {return uint32_t(p[0])<<24|uint32_t(p[1])<<16|uint32_t(p[2])<<8|p[3];}
struct InferSlot {
    BatchGpu batch;PinnedBuffer<float> input;PinnedBuffer<int32_t> choice;CudaStream stream;
    PinnedBuffer<unsigned char> stage;DeviceBuffer<unsigned char> raw;
    size_t begin=0;int count=0;
    InferSlot(const Shape& s,int cap):batch(s,cap),input(size_t(cap)*s.image_size()),choice(cap),
        stage(size_t(cap)*s.image_size()),raw(size_t(cap)*s.image_size()){}
};
// Per-batch reads let one batch upload while the next is still being read from disk.
class IdxFile {
    int fd_=-1;
public:
    explicit IdxFile(const std::filesystem::path& path) {
        fd_=::open(path.c_str(),O_RDONLY);
        if(fd_<0)throw std::runtime_error("Image open failed");
    }
    ~IdxFile(){if(fd_>=0)::close(fd_);}
    IdxFile(const IdxFile&)=delete;IdxFile& operator=(const IdxFile&)=delete;
    void read_at(void* target,size_t bytes,size_t offset)const {
        unsigned char* out=static_cast<unsigned char*>(target);size_t done=0;
        while(done<bytes) {
            ssize_t got=::pread(fd_,out+done,bytes-done,off_t(offset+done));
            if(got<0){if(errno==EINTR)continue;throw std::runtime_error("Image read failed");}
            if(got==0)throw std::runtime_error("Wrong input byte count");
            done+=size_t(got);
        }
    }
};
// Own all persistent resources. A guide request only rereads/reprocesses input and runs inference.
class InferenceEngine {
    Shape shape_;const Model& model_;GpuNetwork net_;
    int stream_count_,capacity_;bool fast_;
    std::vector<std::unique_ptr<InferSlot>> slots_;
    std::filesystem::path idx_path_;
    bool byte_input_=false;
    void finish(InferSlot& slot) {
        if(!slot.count)return;slot.stream.sync();
        for(int i=0;i<slot.count;++i){
            int32_t value=slot.choice.data()[i];
            if(value<0)throw std::runtime_error("Nonfinite inference logits");
            predictions[slot.begin+i]=value;
        }
        slot.count=0;
    }
public:
    std::vector<float> images;
    std::vector<int32_t> predictions;
    InferenceEngine(const Shape& s,const Model& m):shape_(s),model_(m),net_(m),
        stream_count_(env_integer("COURSE_STREAMS",2,2)),capacity_(memory_batch(s,env_integer("COURSE_BATCH",2500,65536),stream_count_)),
        fast_(!generic_requested()),images(checked_mul(size_t(s.n),s.image_size())),predictions(s.n) {
        for(int i=0;i<stream_count_;++i)slots_.emplace_back(new InferSlot(s,capacity_));
        wait();
    }
    int streams()const{return stream_count_;}int capacity()const{return capacity_;}
    void wait(){for(auto& slot:slots_)slot->stream.sync();}
    void read_f32(const std::filesystem::path& path) {
        byte_input_=false;
        size_t bytes=checked_mul(images.size(),sizeof(float));
        if(bytes>size_t(std::numeric_limits<std::streamsize>::max()))throw std::runtime_error("Input too large");
        std::ifstream file(path,std::ios::binary);
        if(!file||!file.read(reinterpret_cast<char*>(images.data()),std::streamsize(bytes)))throw std::runtime_error("Image read failed");
        if(file.peek()!=std::char_traits<char>::eof()||file.bad())throw std::runtime_error("Wrong input byte count");
        for(float value:images)if(!std::isfinite(value)||!std::isfinite(normalized(value,model_.mean,model_.inv_std)))
            throw std::runtime_error("Nonfinite image/normalization");
    }
    // Guide path: the original uint8 IDX goes to the device as is; /255, centring and scaling run on the GPU.
    void read_idx(const std::filesystem::path& path) {
        unsigned char head[16];
        std::ifstream file(path,std::ios::binary);
        if(!file||!file.read(reinterpret_cast<char*>(head),16))throw std::runtime_error("Image read failed");
        if(engine_be32(head)!=2051||engine_be32(head+4)!=uint32_t(shape_.n)||engine_be32(head+8)!=uint32_t(shape_.h)||
           engine_be32(head+12)!=uint32_t(shape_.w))
            throw std::runtime_error("IDX header does not match the requested shape");
        file.clear();file.close();if(file.fail())throw std::runtime_error("Input close failed");
        idx_path_=path;byte_input_=true;
    }
    void run_loaded() {
        try {
            std::unique_ptr<IdxFile> source;
            if(byte_input_)source.reset(new IdxFile(idx_path_));
            size_t batch_index=0;
            for(size_t begin=0;begin<size_t(shape_.n);begin+=capacity_,++batch_index){
                auto& slot=*slots_[batch_index%slots_.size()];finish(slot);
                slot.begin=begin;slot.count=int(std::min(size_t(capacity_),size_t(shape_.n)-begin));
                size_t pixels=size_t(slot.count)*shape_.image_size();
                if(byte_input_) {
                    source->read_at(slot.stage.data(),pixels*sizeof(unsigned char),16+begin*shape_.image_size());
                    slot.raw.upload(slot.stage.data(),pixels,slot.stream);
                    net_.forward_bytes(slot.batch,slot.raw.data(),slot.count,model_.mean,model_.inv_std,slot.stream,fast_);
                } else {
                    std::copy_n(images.data()+begin*shape_.image_size(),pixels,slot.input.data());
                    slot.batch.images.upload(slot.input.data(),pixels,slot.stream);
                    net_.forward(slot.batch,slot.count,model_.mean,model_.inv_std,slot.stream,fast_);
                }
                net_.argmax(slot.batch,slot.count,slot.stream);
                slot.batch.choice.download(slot.choice.data(),slot.count,slot.stream);
            }
            for(auto& slot:slots_)finish(*slot);
        }catch(...){for(auto& slot:slots_)cudaStreamSynchronize(slot->stream);throw;}
    }
};
} // namespace course

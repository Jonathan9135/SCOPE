#pragma once
#include "tensor_io.hpp"
#include <chrono>
namespace course {
struct Model {
    Shape shape;
    float mean=0,inv_std=1;
    std::vector<float> weights;
    explicit Model(const Shape& s):shape(s),weights(s.weight_count()) {}
};
inline void put_u32(std::ostream& f,uint32_t v) {for(int i=0;i<4;++i) f.put(char((v>>(i*8))&255));}
inline uint32_t get_u32(std::istream& f) {
    uint32_t v=0;for(int i=0;i<4;++i){int b=f.get();if(b==EOF)throw std::runtime_error("Truncated model");v|=uint32_t(b)<<(i*8);}return v;
}
inline void put_u64(std::ostream& f,uint64_t v) {put_u32(f,uint32_t(v));put_u32(f,uint32_t(v>>32));}
inline uint64_t get_u64(std::istream& f) {uint64_t lo=get_u32(f);return lo|(uint64_t(get_u32(f))<<32);}
inline void put_float(std::ostream& f,float v) {uint32_t u;std::memcpy(&u,&v,4);put_u32(f,u);}
inline float get_float(std::istream& f) {uint32_t u=get_u32(f);float v;std::memcpy(&v,&u,4);return v;}
inline uint64_t model_hash(const Model& m) {
    uint64_t hash=14695981039346656037ULL;
    auto add=[&](float v){uint32_t u;std::memcpy(&u,&v,4);for(int i=0;i<4;++i){hash^=(u>>(8*i))&255;hash*=1099511628211ULL;}};
    add(m.mean);add(m.inv_std);for(float v:m.weights)add(v);return hash;
}
inline void validate_model(const Model& m) {
    if(m.weights.size()!=m.shape.weight_count()||!std::isfinite(m.mean)||!std::isfinite(m.inv_std)||m.inv_std<=0)
        throw std::runtime_error("Invalid model metadata");
    for(float v:m.weights) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite model weight");
}
inline void save_model(const std::filesystem::path& dir,const Model& m) {
    validate_model(m);std::filesystem::create_directories(dir);
    auto tmp=dir/("model.tmp-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        std::ofstream f(tmp,std::ios::binary|std::ios::trunc);
        if(!f)throw std::runtime_error("Cannot create model");
        f.write("SCNNA001",8);
        for(uint32_t v:{1u,uint32_t(m.shape.c),uint32_t(m.shape.h),uint32_t(m.shape.w),uint32_t(m.shape.k),3u,5u,2u,2u,2u,1u})put_u32(f,v);
        put_float(f,m.mean);put_float(f,m.inv_std);put_u64(f,m.weights.size());put_u64(f,model_hash(m));
        for(float v:m.weights)put_float(f,v);
        f.close();if(!f)throw std::runtime_error("Model write failed");
        std::filesystem::rename(tmp,dir/"model.bin");
    } catch(...) {std::error_code ec;std::filesystem::remove(tmp,ec);throw;}
}
inline Model load_model(const std::filesystem::path& dir,const Shape& expected) {
    std::ifstream f(dir/"model.bin",std::ios::binary);
    char magic[8];if(!f.read(magic,8)||std::memcmp(magic,"SCNNA001",8))throw std::runtime_error("Invalid/missing model magic");
    if(get_u32(f)!=1)throw std::runtime_error("Unsupported model version");
    // Read sequentially: function argument evaluation order is not a serialization contract.
    int c=int(get_u32(f)),h=int(get_u32(f)),w=int(get_u32(f)),k=int(get_u32(f));
    Shape s(1,c,h,w,k);
    if(!s.same_model(expected))throw std::runtime_error("Model shape does not match infer C/H/W/K");
    for(uint32_t value:{3u,5u,2u,2u,2u,1u})if(get_u32(f)!=value)throw std::runtime_error("Unsupported model architecture/preprocessing");
    Model m(s);m.mean=get_float(f);m.inv_std=get_float(f);
    if(get_u64(f)!=m.weights.size())throw std::runtime_error("Wrong model weight count");
    uint64_t hash=get_u64(f);
    for(float& v:m.weights)v=get_float(f);
    if(f.peek()!=std::char_traits<char>::eof()||f.bad())throw std::runtime_error("Trailing model bytes");
    validate_model(m);if(model_hash(m)!=hash)throw std::runtime_error("Model checksum mismatch");return m;
}
} // namespace course

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__CUDA__)
#define COURSE_HD __host__ __device__
#else
#define COURSE_HD
#endif
namespace course {
inline size_t checked_mul(size_t a,size_t b) {
    if(b && a>std::numeric_limits<size_t>::max()/b) throw std::runtime_error("Tensor size overflow");
    return a*b;
}
inline int parse_positive(const char* raw,const char* name) {
    if(!raw || !*raw) throw std::runtime_error(std::string("Missing ")+name);
    uint64_t value=0;
    for(const char* p=raw;*p;++p) {
        if(*p<'0'||*p>'9') throw std::runtime_error(std::string("Invalid integer: ")+name);
        value=value*10+unsigned(*p-'0');
        if(value>uint64_t(INT32_MAX)) throw std::runtime_error(std::string("Integer too large: ")+name);
    }
    if(!value) throw std::runtime_error(std::string("Must be positive: ")+name);
    return int(value);
}
struct Shape {
    int n,c,h,w,k,oh,ow,ph,pw,features;
    Shape(int nn,int cc,int hh,int ww,int kk):n(nn),c(cc),h(hh),w(ww),k(kk) {
        if(n<1||c<1||h<7||w<7||k<2) throw std::runtime_error("Require N,C>=1; H,W>=7; K>=2");
        oh=(h-5)/2+1;ow=(w-5)/2+1;ph=oh/2;pw=ow/2;
        size_t f=checked_mul(checked_mul(size_t(ph),size_t(pw)),3);
        size_t pixels=checked_mul(checked_mul(size_t(c),size_t(h)),size_t(w));
        size_t wc=checked_mul(size_t(c),75)+3+checked_mul(size_t(k),f)+size_t(k);
        if(f>INT32_MAX||pixels>INT32_MAX||wc>INT32_MAX) throw std::runtime_error("Per-image/model dimensions exceed supported index range");
        features=int(f);
        checked_mul(checked_mul(size_t(n),pixels),sizeof(float));
    }
    COURSE_HD size_t image_size() const {return size_t(c)*h*w;}
    COURSE_HD size_t conv_count() const {return size_t(c)*75;}
    COURSE_HD size_t fc_base() const {return conv_count()+3;}
    COURSE_HD size_t fc_bias() const {return fc_base()+size_t(k)*features;}
    COURSE_HD size_t weight_count() const {return fc_bias()+k;}
    bool same_model(const Shape& o) const {return c==o.c&&h==o.h&&w==o.w&&k==o.k;}
};
inline Shape parse_shape(char** argv,int first) {
    return Shape(parse_positive(argv[first],"N"),parse_positive(argv[first+1],"C"),
                 parse_positive(argv[first+2],"H"),parse_positive(argv[first+3],"W"),parse_positive(argv[first+4],"K"));
}
template<class T> inline std::vector<T> read_tensor(const std::filesystem::path& path,size_t count) {
    static_assert(sizeof(T)==4,"Only 32-bit tensors");
    uint32_t endian=1;
    if(*reinterpret_cast<unsigned char*>(&endian)!=1) throw std::runtime_error("Little-endian host required");
    size_t bytes=checked_mul(count,sizeof(T));
    if(bytes>size_t(std::numeric_limits<std::streamsize>::max())) throw std::runtime_error("Input exceeds stream size limit");
    if(std::filesystem::file_size(path)!=bytes) throw std::runtime_error("Wrong input byte count: "+path.filename().string());
    std::ifstream file(path,std::ios::binary);
    if(!file) throw std::runtime_error("Cannot open input");
    std::vector<T> result(count);
    if(!file.read(reinterpret_cast<char*>(result.data()),std::streamsize(bytes))) throw std::runtime_error("Input read failed");
    if(file.peek()!=std::char_traits<char>::eof()||file.bad()) throw std::runtime_error("Input changed during read");
    return result;
}
inline std::vector<float> read_floats(const std::filesystem::path& path,size_t count) {
    auto v=read_tensor<float>(path,count);
    for(float x:v) if(!std::isfinite(x)) throw std::runtime_error("Image has NaN/Inf");
    return v;
}
inline std::vector<int32_t> read_labels(const std::filesystem::path& path,size_t count,int k) {
    auto v=read_tensor<int32_t>(path,count);
    for(auto x:v) if(x<0||x>=k) throw std::runtime_error("Label outside [0,K)");
    return v;
}
} // namespace course

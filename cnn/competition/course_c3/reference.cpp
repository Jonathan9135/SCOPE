// Independent oracle: execute the exact basic submission's host math functions.
#include "basic_source/model_io.hpp"
#include "basic_source/network_math.hpp"
#include <iostream>
int main(int argc,char** argv) {
    try {
        if(argc!=4)throw std::runtime_error("Usage: reference MODEL_DIR MNIST_IDX OUTPUT_LOGITS");
        course::Shape s(1,1,28,28,10);
        auto model=course::load_model(argv[1],s);
        std::ifstream input(argv[2],std::ios::binary);
        unsigned char header[16];
        if(!input.read(reinterpret_cast<char*>(header),16))throw std::runtime_error("Missing IDX");
        auto be=[&](int at){return (uint32_t(header[at])<<24)|(uint32_t(header[at+1])<<16)|(uint32_t(header[at+2])<<8)|header[at+3];};
        if(be(0)!=2051||be(4)!=10000||be(8)!=28||be(12)!=28)throw std::runtime_error("Expected official MNIST dimensions");
        std::ofstream output(argv[3],std::ios::binary);
        std::vector<float> image(784),features(108);
        unsigned char raw[784];
        for(int n=0;n<10000;++n) {
            if(!input.read(reinterpret_cast<char*>(raw),784))throw std::runtime_error("Truncated IDX");
            for(int j=0;j<784;++j)image[j]=float(raw[j])/255.0f;
            for(int j=0;j<108;++j)features[j]=course::feature_value(image.data(),model.weights.data(),s,j,model.mean,model.inv_std,nullptr);
            for(int k=0;k<10;++k){float value=course::logit_value(features.data(),model.weights.data(),s,k);output.write(reinterpret_cast<const char*>(&value),4);}
        }
        if(input.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Trailing IDX bytes");
        output.close();if(!output)throw std::runtime_error("Output failed");
        std::cout<<"PASS original basic-model reference: 10000 images\n";
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}

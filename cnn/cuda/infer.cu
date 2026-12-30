#include "inference_engine.cuh"
namespace course {
int infer_main(int argc,char** argv) {
    if(argc!=7)throw std::runtime_error("Usage: infer images.f32 N C H W K");
    Shape shape=parse_shape(argv,2);
    const char* directory=std::getenv("COURSE_MODEL_DIR");
    if(!directory||!*directory)throw std::runtime_error("COURSE_MODEL_DIR is required");
    Model model=load_model(directory,shape);
    InferenceEngine engine(shape,model);
    engine.read_f32(argv[1]);engine.run_loaded();engine.wait();
    for(int32_t value:engine.predictions)std::cout<<value<<'\n';
    std::cout.flush();if(!std::cout)throw std::runtime_error("Prediction output failed");return 0;
}
} // namespace course
